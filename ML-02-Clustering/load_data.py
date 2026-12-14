"""Load and segment the Kaggle EEG CSV."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_kaggle_csv(path: Path, sfreq: float = 128.0, window_seconds: float = 4.0,
                    baseline_seconds: float = 3.0):
    """Read rows=samples, columns=channels; remove baseline and create epochs."""
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV: {path}")
        channels = [name.strip() for name in header if name.strip()]
        rows = []
        for line_number, row in enumerate(reader, start=2):
            values = row[:len(channels)]
            if len(values) != len(channels):
                raise ValueError(f"Expected {len(channels)} columns at CSV line {line_number}")
            try:
                rows.append([float(value) for value in values])
            except ValueError as exc:
                raise ValueError(f"Non-numeric EEG value at CSV line {line_number}") from exc
    signal = np.asarray(rows, dtype=np.float64)
    if signal.ndim != 2 or not np.isfinite(signal).all():
        raise ValueError("CSV must contain finite numeric EEG values")
    baseline = int(round(sfreq * baseline_seconds))
    if baseline >= len(signal):
        raise ValueError("Baseline is longer than the signal")
    signal = signal[baseline:]
    per_epoch = int(round(sfreq * window_seconds))
    n_epochs = len(signal) // per_epoch
    if n_epochs < 3:
        raise ValueError("CSV is too short: at least 3 complete epochs are required")
    used = n_epochs * per_epoch
    eeg = signal[:used].T.reshape(len(channels), n_epochs, per_epoch).transpose(1, 0, 2)
    return eeg, float(sfreq), channels, baseline, len(signal) - used
