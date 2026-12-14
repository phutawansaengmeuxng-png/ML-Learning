"""Filter EEG epochs and extract relative band-power features."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def bandpower_features(eeg: np.ndarray, sfreq: float):
    if eeg.ndim != 3 or not np.isfinite(eeg).all():
        raise ValueError("EEG must be a finite array (epochs, channels, samples)")
    if sfreq <= 90:
        raise ValueError("Sampling rate must exceed 90 Hz for the 30–45 Hz band")
    filtered = sosfiltfilt(butter(4, (1, 45), btype="bandpass", fs=sfreq, output="sos"), eeg, axis=-1)
    ptp = np.ptp(filtered, axis=-1).max(axis=1)
    median = np.median(ptp)
    mad = np.median(np.abs(ptp - median))
    keep = np.flatnonzero(ptp <= median + 8 * max(1.4826 * mad, np.finfo(float).eps))
    if len(keep) < 3:
        raise ValueError("Fewer than 3 epochs remain after artifact screening")
    f, psd = welch(filtered[keep], fs=sfreq, nperseg=min(eeg.shape[-1], int(sfreq * 2)), axis=-1)
    total_mask = (f >= 1) & (f <= 45)
    total = np.trapezoid(psd[..., total_mask], f[total_mask], axis=-1)
    features = []
    for e_psd, e_total in zip(psd, total):
        row = []
        for c_psd, c_total in zip(e_psd, e_total):
            for low, high in BANDS.values():
                mask = (f >= low) & (f < high)
                power = np.trapezoid(c_psd[mask], f[mask])
                row.append(np.log(power / max(c_total, 1e-15) + 1e-12))
        features.append(row)
    return np.asarray(features), keep
