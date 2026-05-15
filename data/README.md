# Data

Raw data comes from the Kaggle dataset:

<https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students>

The source dataset is licensed as CC0: Public Domain.

The repository includes the raw CSV because the source license allows reuse and
the file is small enough for GitHub. Keep derived or experimental files in
`data/processed/`; that directory is ignored except for `.gitkeep`.

Run the downloader from the project root:

```bash
uv run python scripts/download_data.py
```

Expected raw file:

```text
data/raw/ai_student_impact_dataset.csv
```

Current raw data audit:

- rows: 50,000
- source columns: 16
- missing values: 0
- duplicate `Student_ID` values: 0

See `DATA_LICENSE.md` for attribution and data-specific license notes.
