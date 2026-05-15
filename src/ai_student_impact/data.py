"""Data loading utilities."""

from pathlib import Path

import pandas as pd

from ai_student_impact.paths import RAW_DATA_FILE

EXPECTED_COLUMNS = [
    "Student_ID",
    "Major_Category",
    "Year_of_Study",
    "Pre_Semester_GPA",
    "Weekly_GenAI_Hours",
    "Primary_Use_Case",
    "Prompt_Engineering_Skill",
    "Tool_Diversity",
    "Paid_Subscription",
    "Traditional_Study_Hours",
    "Perceived_AI_Dependency",
    "Institutional_Policy",
    "Anxiety_Level_During_Exams",
    "Post_Semester_GPA",
    "Skill_Retention_Score",
    "Burnout_Risk_Level",
]


def load_raw_data(path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw Kaggle dataset and validate its schema."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}. Run scripts/download_data.py first."
        )

    data = pd.read_csv(path)
    missing_columns = set(EXPECTED_COLUMNS) - set(data.columns)
    extra_columns = set(data.columns) - set(EXPECTED_COLUMNS)
    if missing_columns or extra_columns:
        raise ValueError(
            "Unexpected raw data schema. "
            f"Missing columns: {sorted(missing_columns)}. "
            f"Extra columns: {sorted(extra_columns)}."
        )
    return data
