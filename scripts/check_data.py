"""Run a lightweight data sanity check."""

from __future__ import annotations

from ai_student_impact.data import load_raw_data


def main() -> None:
    """Print core checks that confirm the project can read the data."""
    data = load_raw_data()

    print(f"Rows: {len(data):,}")
    print(f"Columns: {len(data.columns):,}")
    print(f"Missing values: {int(data.isna().sum().sum()):,}")
    print(
        f"Duplicate Student_ID values: {int(data['Student_ID'].duplicated().sum()):,}"
    )
    print()
    print("Burnout risk distribution:")
    print(data["Burnout_Risk_Level"].value_counts().to_string())
    print()
    print("Key numeric summary:")
    print(
        data[
            [
                "Pre_Semester_GPA",
                "Post_Semester_GPA",
                "Weekly_GenAI_Hours",
                "Traditional_Study_Hours",
                "Skill_Retention_Score",
            ]
        ]
        .describe()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
