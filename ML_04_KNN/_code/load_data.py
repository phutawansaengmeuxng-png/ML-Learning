"""Download and read the UCI household electricity dataset hosted on Kaggle."""
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "_data" / "household_power_consumption.txt"
KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/uciml/"
    "electric-power-consumption-data-set/household_power_consumption.txt"
)


def download_data(path=DEFAULT_FILE):
    """Download the Kaggle archive in byte ranges and save its text data file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ML-04-KNN/1.0", "Accept-Encoding": "identity"}
    request = Request(KAGGLE_URL, headers={**headers, "Range": "bytes=0-0"})
    with urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range", "")
        archive_size = int(content_range.rsplit("/", 1)[1])
        first_byte = response.read()
    chunk_size = 2 * 1024 * 1024
    archive = bytearray(first_byte)
    for start in range(1, archive_size, chunk_size):
        end = min(archive_size - 1, start + chunk_size - 1)
        request = Request(KAGGLE_URL, headers={**headers, "Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise RuntimeError(f"Kaggle did not return requested data range {start}-{end}")
            archive.extend(response.read())
    if len(archive) != archive_size:
        raise RuntimeError(f"Incomplete Kaggle download: {len(archive)} of {archive_size} bytes")
    with ZipFile(BytesIO(archive)) as zipped:
        matching = [name for name in zipped.namelist() if name.endswith("household_power_consumption.txt")]
        if len(matching) != 1:
            raise RuntimeError("Kaggle archive did not contain the expected household power file")
        with zipped.open(matching[0]) as source, path.open("wb") as destination:
            import shutil
            shutil.copyfileobj(source, destination)
    return path


def load_data(path=DEFAULT_FILE, download=False):
    """Load raw minute observations, retaining missing readings as NaN."""
    path = Path(path)
    if not path.is_file() and download:
        download_data(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Download it or pass --download.")
    data = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    data["timestamp"] = pd.to_datetime(
        data["Date"].astype(str) + " " + data["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    data["Global_active_power"] = pd.to_numeric(data["Global_active_power"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return data[["Global_active_power"]]
