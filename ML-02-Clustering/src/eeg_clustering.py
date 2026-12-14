"""Unsupervised EEG epoch clustering using relative band-power features."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def load_kaggle_csv(path: Path, sfreq: float = 128.0, window_seconds: float = 4.0,
                    baseline_seconds: float = 3.0) -> tuple[np.ndarray, float, list[str], int, int]:
    """Read Kaggle features_raw.csv (rows=samples, columns=EEG electrodes).

    The Kaggle file has a trailing empty CSV column; it is ignored. The published
    file contains no trial, participant, or emotion labels.
    """
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV: {path}")
        channel_names = [name.strip() for name in header if name.strip()]
        rows = []
        for line_number, row in enumerate(reader, start=2):
            values = row[:len(channel_names)]
            if len(values) != len(channel_names):
                raise ValueError(f"Expected {len(channel_names)} columns at CSV line {line_number}")
            try:
                rows.append([float(value) for value in values])
            except ValueError as exc:
                raise ValueError(f"Non-numeric EEG value at CSV line {line_number}") from exc
    signal = np.asarray(rows, dtype=np.float64)
    baseline_samples = int(round(sfreq * baseline_seconds))
    if baseline_samples >= len(signal):
        raise ValueError("baseline is longer than the signal")
    signal = signal[baseline_samples:]
    samples_per_epoch = int(round(sfreq * window_seconds))
    n_epochs = len(signal) // samples_per_epoch
    if n_epochs < 3:
        raise ValueError("CSV is too short: at least 3 complete epochs are required")
    used_samples = n_epochs * samples_per_epoch
    eeg = signal[:used_samples].T.reshape(len(channel_names), n_epochs, samples_per_epoch).transpose(1, 0, 2)
    return eeg, float(sfreq), channel_names, baseline_samples, len(signal) - used_samples


def make_demo(seed: int = 7, epochs_per_state: int = 60, sfreq: int = 128) -> tuple[np.ndarray, float]:
    """Create two simulated states with different alpha/beta activity; not real EEG."""
    rng = np.random.default_rng(seed)
    n_samples = sfreq * 4
    t = np.arange(n_samples) / sfreq
    epochs = []
    for alpha_amp, beta_amp in ((2.2, 0.45), (0.45, 2.0)):
        for _ in range(epochs_per_state):
            channels = []
            for _ch in range(4):
                alpha_phase, beta_phase = rng.uniform(0, 2 * np.pi, 2)
                signal = (alpha_amp * np.sin(2 * np.pi * 10 * t + alpha_phase)
                          + beta_amp * np.sin(2 * np.pi * 20 * t + beta_phase)
                          + 0.35 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 2 * np.pi))
                          + rng.normal(0, 0.8, n_samples))
                channels.append(signal)
            epochs.append(channels)
    return np.asarray(epochs, dtype=np.float64), float(sfreq)


def bandpower_features(eeg: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Filter, reject gross-amplitude epochs and extract log relative band power.

    Input shape: (epochs, channels, samples). Returns feature matrix and kept indices.
    """
    if eeg.ndim != 3:
        raise ValueError("eeg must have shape (epochs, channels, samples)")
    if not np.isfinite(eeg).all():
        raise ValueError("eeg contains NaN or infinite values")
    if sfreq <= 90:
        raise ValueError("sfreq must exceed 90 Hz to cover the 30–45 Hz band")
    # A conservative 1–45 Hz band-pass; epochs with extreme peak-to-peak voltage
    # are removed using a robust, data-derived threshold (in input units).
    sos = butter(4, (1, 45), btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, eeg, axis=-1)
    peak_to_peak = np.ptp(filtered, axis=-1).max(axis=1)
    median = np.median(peak_to_peak)
    mad = np.median(np.abs(peak_to_peak - median))
    threshold = median + 8 * max(1.4826 * mad, np.finfo(float).eps)
    keep = np.flatnonzero(peak_to_peak <= threshold)
    if len(keep) < 3:
        raise ValueError("Fewer than three usable epochs remain after artifact screening")
    f, psd = welch(filtered[keep], fs=sfreq, nperseg=min(eeg.shape[-1], int(sfreq * 2)), axis=-1)
    total_mask = (f >= 1) & (f <= 45)
    total = np.trapezoid(psd[..., total_mask], f[total_mask], axis=-1)
    rows = []
    for epoch_psd, epoch_total in zip(psd, total):
        channel_features = []
        for ch_psd, ch_total in zip(epoch_psd, epoch_total):
            channel_features.extend([
                np.log((np.trapezoid(ch_psd[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]) / max(ch_total, 1e-15)) + 1e-12)
                for lo, hi in BANDS.values()
            ])
        rows.append(channel_features)
    return np.asarray(rows), keep


def run(eeg: np.ndarray, sfreq: float, out_dir: Path, clusters: int = 2, seed: int = 7,
        channel_names: list[str] | None = None) -> dict:
    if clusters < 2:
        raise ValueError("clusters must be at least 2")
    features, keep = bandpower_features(eeg, sfreq)
    scaled = StandardScaler().fit_transform(features)
    if clusters >= len(scaled):
        raise ValueError("clusters must be smaller than the number of usable epochs")
    model = KMeans(n_clusters=clusters, random_state=seed, n_init=20)
    labels = model.fit_predict(scaled)
    sil = float(silhouette_score(scaled, labels)) if len(np.unique(labels)) > 1 else float("nan")
    db = float(davies_bouldin_score(scaled, labels)) if len(np.unique(labels)) > 1 else float("nan")
    embedding = PCA(n_components=2, random_state=seed).fit_transform(scaled)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "cluster_assignments.csv", np.column_stack((keep, labels)), delimiter=",", header="epoch_index,cluster", comments="", fmt="%d")
    np.savetxt(out_dir / "pca_embedding.csv", np.column_stack((keep, labels, embedding)), delimiter=",", header="epoch_index,cluster,pc1,pc2", comments="")
    names = channel_names or [f"ch{i + 1}" for i in range(eeg.shape[1])]
    feature_names = [f"{channel}_{band}" for channel in names for band in BANDS]
    np.savetxt(out_dir / "bandpower_features.csv", np.column_stack((keep, labels, features)), delimiter=",",
               header=",".join(["epoch_index", "cluster", *feature_names]), comments="")
    counts = np.bincount(labels, minlength=clusters).tolist()
    return {"epochs_input": int(len(eeg)), "epochs_kept": int(len(keep)), "channels": int(eeg.shape[1]),
            "features_per_epoch": int(features.shape[1]), "clusters": int(clusters), "cluster_sizes": counts,
            "silhouette": sil, "davies_bouldin": db}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/features_raw.csv"), help="Kaggle features_raw.csv (samples x channels)")
    parser.add_argument("--demo", action="store_true", help="run the reproducible simulated demonstration")
    parser.add_argument("--sfreq", type=float, default=128.0, help="sampling frequency in Hz (Kaggle DEAP-derived file: 128)")
    parser.add_argument("--window-seconds", type=float, default=4.0, help="non-overlapping epoch length")
    parser.add_argument("--baseline-seconds", type=float, default=3.0, help="initial baseline to remove (DEAP trial: 3 s)")
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.demo:
        eeg, sfreq = make_demo()
        channel_names = [f"ch{i + 1}" for i in range(eeg.shape[1])]
        baseline_samples = trailing_samples = 0
    else:
        eeg, sfreq, channel_names, baseline_samples, trailing_samples = load_kaggle_csv(
            args.input, args.sfreq, args.window_seconds, args.baseline_seconds)
    result = run(eeg, sfreq, args.output, args.clusters, channel_names=channel_names)
    result.update({"source": "simulated demonstration" if args.demo else str(args.input),
                   "sampling_rate_hz": sfreq, "epoch_seconds": (eeg.shape[-1] / sfreq),
                   "baseline_samples_removed": baseline_samples, "trailing_samples_dropped": trailing_samples,
                   "channel_names": channel_names})
    if args.demo:
        result["interpretation"] = "Simulated alpha-dominant and beta-dominant patterns; clusters have no clinical or behavioral meaning."
    else:
        result["interpretation"] = "Unlabeled EEG clusters only; this CSV contains no emotion/behavior labels, participant IDs, or trial IDs."
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

