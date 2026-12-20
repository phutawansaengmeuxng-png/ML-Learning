# ML-03-Classification
"""Load the UCI household electricity readings."""
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data_" / "household_power_consumption.txt"
CSV_DIR = BASE_DIR / "result_csv"
NUMERIC_COLUMNS = [
    "Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
]


def load_data(file_path=DATA_FILE):
    if not Path(file_path).is_file():
        raise FileNotFoundError(f"Place household_power_consumption.txt at {file_path}")
    raw = pd.read_csv(file_path, sep=";", na_values=["?"], low_memory=False)
    required = {"Date", "Time", *NUMERIC_COLUMNS}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(raw.columns))}")
    times = pd.to_datetime(raw["Date"] + " " + raw["Time"],
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
    values = raw[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    values.index = pd.DatetimeIndex(times, name="Datetime")
    return values.loc[values.index.notna()].sort_index()


def load_hourly():
    raw = load_data()
    counts = raw["Global_active_power"].resample("h").count()
    hourly = raw.resample("h").mean()
    hourly.loc[counts < 45, :] = float("nan")
    return hourly


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_data()
    summary = pd.DataFrame({
        "count": raw.count(), "missing": raw.isna().sum(),
        "mean": raw.mean(), "std": raw.std(), "min": raw.min(), "max": raw.max(),
    })
    summary.to_csv(CSV_DIR / "01_data_summary.csv")
    print("Rows:", len(raw), "Period:", raw.index.min(), "to", raw.index.max())
    print(summary.round(3))


if __name__ == "__main__":
    main()
