"""Download and read the recent daily smart-meter CSV."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "_data" / "single_home_electricity.csv"
DATA_URL = (
    "https://huggingface.co/datasets/francisrafal/single-home-electricity/"
    "resolve/main/train.csv"
)


def download_data(path=DEFAULT_FILE):
    """Download the 434-day CSV from its dataset source."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(DATA_URL, path)
    return path


def load_data(path=DEFAULT_FILE, download=False):
    """Read daily meter readings and return a date-indexed kWh series."""
    path = Path(path)
    if not path.is_file() and download:
        download_data(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download it or pass --download.")
    data = pd.read_csv(path)
    required = {"Datum", "Consumption_kWh"}
    if not required.issubset(data.columns):
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
    data["date"] = pd.to_datetime(data["Datum"], format="%d/%m/%Y", errors="coerce")
    data["daily_kwh"] = pd.to_numeric(data["Consumption_kWh"], errors="coerce")
    data = data.dropna(subset=["date", "daily_kwh"]).sort_values("date")
    if data["date"].duplicated().any():
        raise ValueError("The input contains duplicate dates")
    return data.set_index("date")["daily_kwh"].rename("daily_kwh")
