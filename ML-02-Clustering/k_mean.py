"""Run K-Means clustering on the Kaggle EEG data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from load_data import load_kaggle_csv
from preprocess import BANDS, bandpower_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("EEG-dataset/features_raw.csv"))
    parser.add_argument("--sfreq", type=float, default=128.0)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--baseline-seconds", type=float, default=3.0)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Missing EEG CSV: {args.input}. Download features_raw.csv from Kaggle and put it in EEG-dataset/")
    eeg, sfreq, channels, baseline, trailing = load_kaggle_csv(args.input, args.sfreq, args.window_seconds, args.baseline_seconds)
    features, keep = bandpower_features(eeg, sfreq)
    if not 2 <= args.clusters < len(features):
        raise ValueError("clusters must be between 2 and the number of usable epochs minus one")
    scaled = StandardScaler().fit_transform(features)
    labels = KMeans(n_clusters=args.clusters, random_state=7, n_init=20).fit_predict(scaled)
    embedding = PCA(n_components=2, random_state=7).fit_transform(scaled)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output / "cluster_assignments.csv", np.column_stack((keep, labels)), delimiter=",", header="epoch_index,cluster", comments="", fmt="%d")
    np.savetxt(args.output / "pca_embedding.csv", np.column_stack((keep, labels, embedding)), delimiter=",", header="epoch_index,cluster,pc1,pc2", comments="")
    names = [f"{channel}_{band}" for channel in channels for band in BANDS]
    np.savetxt(args.output / "bandpower_features.csv", np.column_stack((keep, labels, features)), delimiter=",", header=",".join(["epoch_index", "cluster", *names]), comments="")
    result = {"source": str(args.input), "epochs_input": len(eeg), "epochs_kept": len(keep), "channels": len(channels),
              "features_per_epoch": features.shape[1], "clusters": args.clusters,
              "cluster_sizes": np.bincount(labels, minlength=args.clusters).tolist(),
              "silhouette": float(silhouette_score(scaled, labels)), "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
              "sampling_rate_hz": sfreq, "baseline_samples_removed": baseline, "trailing_samples_dropped": trailing,
              "interpretation": "Unlabeled EEG clusters only; the CSV contains no emotion or behavior labels."}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
