"""Feature engineering for the portfolio analysis."""

from typing import Final

import numpy as np
import pandas as pd

AI_INTENSITY_ORDER: Final = ["minimal", "moderate", "high", "very_high"]
BURNOUT_ORDER: Final = ["Low", "Medium", "High"]
PROMPT_SKILL_ORDER: Final = ["Beginner", "Intermediate", "Advanced"]
AI_INTENSITY_BINS: Final = [-0.01, 2.0, 8.0, 15.0, 40.0]


def add_analysis_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add the derived fields used by the story notebook and figures."""
    features = data.copy()

    features["GPA_Delta"] = features["Post_Semester_GPA"] - features["Pre_Semester_GPA"]
    features["Total_Learning_Hours"] = (
        features["Weekly_GenAI_Hours"] + features["Traditional_Study_Hours"]
    )

    total_hours = features["Total_Learning_Hours"].replace(0, np.nan)
    study_hours = features["Traditional_Study_Hours"].replace(0, np.nan)
    features["AI_Share"] = features["Weekly_GenAI_Hours"] / total_hours
    features["AI_to_Study_Ratio"] = features["Weekly_GenAI_Hours"] / study_hours
    features["AI_Intensity"] = pd.cut(
        features["Weekly_GenAI_Hours"],
        bins=AI_INTENSITY_BINS,
        labels=AI_INTENSITY_ORDER,
        include_lowest=True,
    )
    features["Very_High_AI"] = features["Weekly_GenAI_Hours"] >= 15
    features["High_Burnout"] = features["Burnout_Risk_Level"] == "High"
    return features
