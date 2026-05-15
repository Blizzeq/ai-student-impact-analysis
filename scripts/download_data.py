"""Download the Kaggle AI student impact dataset."""

from __future__ import annotations

import zipfile
from io import BytesIO

import requests

from ai_student_impact.paths import RAW_DATA_DIR, RAW_DATA_FILE

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "laveshjadon/ai-impact-on-students?datasetVersionNumber=1"
)


def main() -> None:
    """Download and extract the raw CSV file."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()

    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        csv_files = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(csv_files) != 1:
            raise RuntimeError(f"Expected exactly one CSV file, found {csv_files}.")

        with archive.open(csv_files[0]) as source, RAW_DATA_FILE.open("wb") as target:
            target.write(source.read())

    print(f"Downloaded raw data to {RAW_DATA_FILE}")


if __name__ == "__main__":
    main()
