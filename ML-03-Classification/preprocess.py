# ML-03-Classification
"""Prepare past-only features and next-hour usage classes."""
import pandas as pd

from load_data import CSV_DIR, load_hourly

RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]
FEATURES = [
    "Power_now", "Power_lag_1", "Power_lag_2", "Power_lag_3",
    "Reactive_now", "Voltage_now", "Sub_1_now", "Sub_2_now", "Sub_3_now",
    "Next_hour", "Next_day_of_week", "Next_month", "Next_weekend",
]
TARGET = "Power_Level"
TRAIN_FILE = CSV_DIR / "train_data.csv"
TEST_FILE = CSV_DIR / "test_data.csv"


def preprocess(hourly):
    df = pd.DataFrame(index=hourly.index)
    power = hourly["Global_active_power"]
    df["Power_now"] = power
    for lag in (1, 2, 3):
        df[f"Power_lag_{lag}"] = power.shift(lag)
    for source, dest in [
        ("Global_reactive_power", "Reactive_now"), ("Voltage", "Voltage_now"),
        ("Sub_metering_1", "Sub_1_now"), ("Sub_metering_2", "Sub_2_now"),
        ("Sub_metering_3", "Sub_3_now"),
    ]:
        df[dest] = hourly[source]
    next_time = df.index + pd.Timedelta(hours=1)
    df["Next_hour"] = next_time.hour
    df["Next_day_of_week"] = next_time.dayofweek
    df["Next_month"] = next_time.month
    df["Next_weekend"] = (next_time.dayofweek >= 5).astype(int)
    df["target_next_kw"] = power.shift(-1)
    df = df.dropna()
    if len(df) < 100:
        raise ValueError("Not enough complete hourly records")
    cutoff = df.index[int(len(df) * 0.8)]
    # Exclude the training row whose target falls at the first test timestamp.
    train = df[df.index + pd.Timedelta(hours=1) < cutoff].copy()
    test = df[df.index >= cutoff].copy()
    q1, q2 = train["target_next_kw"].quantile([1 / 3, 2 / 3])
    if q1 >= q2:
        raise ValueError("Training data cannot form three distinct classes")
    for part in (train, test):
        target = part.pop("target_next_kw")
        part[TARGET] = 0
        part.loc[target > q1, TARGET] = 1
        part.loc[target > q2, TARGET] = 2
    thresholds = pd.DataFrame({"class": CLASS_NAMES, "upper_kW": [q1, q2, float("inf")]})
    return train, test, thresholds


def load_train_test():
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0, parse_dates=True)
    test = pd.read_csv(TEST_FILE, index_col=0, parse_dates=True)
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    train, test, thresholds = preprocess(load_hourly())
    train.to_csv(TRAIN_FILE)
    test.to_csv(TEST_FILE)
    thresholds.to_csv(CSV_DIR / "03_class_thresholds.csv", index=False)
    pd.DataFrame({
        "class": CLASS_NAMES,
        "train": train[TARGET].value_counts().reindex(range(3), fill_value=0).values,
        "test": test[TARGET].value_counts().reindex(range(3), fill_value=0).values,
    }).to_csv(CSV_DIR / "03_class_count.csv", index=False)
    print("Train:", len(train), "Test:", len(test))
    print(thresholds)


if __name__ == "__main__":
    main()
