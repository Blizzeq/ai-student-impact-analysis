from pathlib import Path

import pandas as pd

from ai_student_impact.data import EXPECTED_COLUMNS, load_raw_data


def test_load_raw_data_accepts_expected_schema(tmp_path: Path) -> None:
    raw_file = tmp_path / "sample.csv"
    sample = pd.DataFrame([{column: None for column in EXPECTED_COLUMNS}])
    sample.to_csv(raw_file, index=False)

    result = load_raw_data(raw_file)

    assert list(result.columns) == EXPECTED_COLUMNS
