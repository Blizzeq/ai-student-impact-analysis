"""Small, interpretable modeling helpers for the portfolio analysis."""

from typing import Any, Final

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS: Final = [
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
    "Total_Learning_Hours",
    "AI_Share",
    "AI_to_Study_Ratio",
    "Very_High_AI",
]

CATEGORICAL_FEATURES: Final = [
    "Major_Category",
    "Year_of_Study",
    "Primary_Use_Case",
    "Prompt_Engineering_Skill",
    "Paid_Subscription",
    "Institutional_Policy",
    "Very_High_AI",
]

NUMERIC_FEATURES: Final = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES
]


def build_preprocessor() -> ColumnTransformer:
    """Create the preprocessing pipeline shared by all baseline models."""
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def regression_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Run compact regression baselines for the three numeric outcomes."""
    rows: list[dict[str, str | float]] = []
    targets = ["Post_Semester_GPA", "GPA_Delta", "Skill_Retention_Score"]

    for target in targets:
        x_train, x_test, y_train, y_test = train_test_split(
            data[FEATURE_COLUMNS],
            data[target],
            test_size=0.2,
            random_state=42,
        )
        models: dict[str, Any] = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=80,
                min_samples_leaf=40,
                random_state=42,
                n_jobs=-1,
            ),
        }
        for model_name, estimator in models.items():
            model = Pipeline(
                [("preprocess", build_preprocessor()), ("model", estimator)]
            )
            model.fit(x_train, y_train)
            predictions = model.predict(x_test)
            rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "mae": mean_absolute_error(y_test, predictions),
                    "rmse": root_mean_squared_error(y_test, predictions),
                    "r2": r2_score(y_test, predictions),
                }
            )

    return pd.DataFrame(rows)


def burnout_classifier_baselines(data: pd.DataFrame) -> pd.DataFrame:
    """Run compact classification baselines for burnout risk."""
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURE_COLUMNS],
        data["Burnout_Risk_Level"],
        test_size=0.2,
        random_state=42,
        stratify=data["Burnout_Risk_Level"],
    )
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=40,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    rows: list[dict[str, str | float]] = []
    for model_name, estimator in models.items():
        model = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        rows.append(
            {
                "target": "Burnout_Risk_Level",
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
                "macro_f1": f1_score(y_test, predictions, average="macro"),
            }
        )
    return pd.DataFrame(rows)


def feature_importance(data: pd.DataFrame, target: str, scoring: str) -> pd.DataFrame:
    """Estimate feature importance using permutation importance on a holdout sample."""
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURE_COLUMNS],
        data[target],
        test_size=0.2,
        random_state=42,
        stratify=data[target] if target == "Burnout_Risk_Level" else None,
    )

    estimator: Any
    if target == "Burnout_Risk_Level":
        estimator = RandomForestClassifier(
            n_estimators=120,
            min_samples_leaf=40,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=80,
            min_samples_leaf=40,
            random_state=42,
            n_jobs=-1,
        )

    model = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
    model.fit(x_train, y_train)

    sample = x_test.sample(min(2_500, len(x_test)), random_state=42)
    importance = permutation_importance(
        model,
        sample,
        y_test.loc[sample.index],
        n_repeats=4,
        random_state=42,
        n_jobs=-1,
        scoring=scoring,
    )

    return (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "importance": importance.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
