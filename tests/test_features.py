import pandas as pd
import pytest

from ai_student_impact.features import AI_INTENSITY_ORDER, add_analysis_features


def test_add_analysis_features_creates_story_fields() -> None:
    raw = pd.DataFrame(
        {
            "Pre_Semester_GPA": [3.0, 3.4],
            "Post_Semester_GPA": [3.2, 3.3],
            "Weekly_GenAI_Hours": [1.0, 20.0],
            "Traditional_Study_Hours": [9.0, 5.0],
            "Burnout_Risk_Level": ["Low", "High"],
        }
    )

    result = add_analysis_features(raw)

    assert result.loc[0, "GPA_Delta"] == pytest.approx(0.2)
    assert result.loc[1, "Total_Learning_Hours"] == 25.0
    assert result.loc[0, "AI_Share"] == 0.1
    assert result.loc[1, "AI_to_Study_Ratio"] == 4.0
    assert str(result.loc[0, "AI_Intensity"]) == AI_INTENSITY_ORDER[0]
    assert bool(result.loc[1, "Very_High_AI"]) is True
    assert bool(result.loc[1, "High_Burnout"]) is True
