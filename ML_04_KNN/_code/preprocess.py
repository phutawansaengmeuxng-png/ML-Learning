"""Prepare daily smart-meter readings for a simple KNN classification lab."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _code.load_data import ROOT

FEATURES = [
    "previous_day_kwh",
    "previous_7day_mean_kwh",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
]
CLASS_NAMES = ["Low", "Medium", "High"]


def prepare_data(daily_kwh):
    """Create calendar features and time-ordered splits; thresholds use train only."""
    daily_kwh = daily_kwh.dropna().sort_index()
    source_rows = int(len(daily_kwh))
    calendar = pd.date_range(daily_kwh.index.min(), daily_kwh.index.max(), freq="D")
    daily_kwh = daily_kwh.reindex(calendar).rename("daily_kwh")
    missing_calendar_days = int(daily_kwh.isna().sum())
    frame = daily_kwh.to_frame()
    frame["previous_day_kwh"] = daily_kwh.shift(1)
    frame["previous_7day_mean_kwh"] = daily_kwh.shift(1).rolling(7, min_periods=7).mean()
    weekday = frame.index.dayofweek.to_numpy()
    month = frame.index.month.to_numpy() - 1
    frame["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    frame["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    frame["month_sin"] = np.sin(2 * np.pi * month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * month / 12)
    frame["is_weekend"] = (weekday >= 5).astype(int)
    frame.index.name = "date"
    frame = frame.dropna(subset=FEATURES + ["daily_kwh"]).copy()
    if len(frame) < 100:
        raise ValueError("At least 100 complete daily examples are required")

    train_end = frame.index[int(len(frame) * 0.60)]
    validation_end = frame.index[int(len(frame) * 0.80)]
    train_mask = frame.index < train_end
    q_low, q_high = frame.loc[train_mask, "daily_kwh"].quantile([1 / 3, 2 / 3]).to_numpy()
    frame["label"] = np.select(
        [frame["daily_kwh"] <= q_low, frame["daily_kwh"] <= q_high], [0, 1], default=2
    ).astype(int)
    splits = {
        "train": frame[frame.index < train_end].copy(),
        "validation": frame[(frame.index >= train_end) & (frame.index < validation_end)].copy(),
        "test": frame[frame.index >= validation_end].copy(),
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("A chronological split is empty")
    summary = {
        "source_rows": source_rows,
        "missing_calendar_days": missing_calendar_days,
        "usable_examples": int(len(frame)),
        "first_date": str(daily_kwh.index.min().date()),
        "last_date": str(daily_kwh.index.max().date()),
        "examples": {name: int(len(part)) for name, part in splits.items()},
        "train_end_exclusive": str(train_end.date()),
        "validation_end_exclusive": str(validation_end.date()),
        "test_start": str(splits["test"].index.min().date()),
        "class_cutoffs_kwh": {"low_max": float(q_low), "medium_max": float(q_high)},
    }
    return splits, summary, daily_kwh


def write_summary(summary):
    output = ROOT / "_result"
    output.mkdir(exist_ok=True)
    (output / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
