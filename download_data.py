from io import BytesIO
from pathlib import Path
import zipfile

import requests

DATASET_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
DATA_DIR = Path(__file__).resolve().parent / "data"


def download_dataset(data_dir: Path = DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    hour_csv = data_dir / "hour.csv"
    if hour_csv.exists():
        print(f"Dataset already exists at {hour_csv}")
        return hour_csv

    print(f"Downloading bike sharing dataset from {DATASET_URL}...")
    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        zf.extractall(data_dir)

    print(f"Extracted dataset files to {data_dir}")
    return hour_csv


if __name__ == "__main__":
    download_dataset()
