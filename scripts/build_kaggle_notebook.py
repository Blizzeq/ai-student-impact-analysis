"""Build a standalone Kaggle-ready story notebook."""

# ruff: noqa: E501
# mypy: disable-error-code=no-untyped-call

from __future__ import annotations

from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from ai_student_impact.paths import PROJECT_ROOT

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "kaggle_ai_student_impact_story.ipynb"


def main() -> None:
    """Create the self-contained Kaggle notebook."""
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)

    cells: list[Any] = [
        new_markdown_cell("""# AI Tutor or Cheat Code?

## GenAI usage, student outcomes, and burnout risk

This Kaggle-ready notebook explores how GenAI usage patterns relate to academic outcomes, skill retention, and burnout risk.

The main story is balanced: AI is not simply "good" or "bad". In this dataset, the outcome depends on usage intensity, use case, prompt skill, and signs of dependency.

**Interpretation note:** the dataset is useful for exploratory analysis and portfolio storytelling, but the original data collection methodology is not fully documented. Treat findings as associations, not causal claims.
"""),
        new_code_cell("""from pathlib import Path
from textwrap import fill
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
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

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 140)

AI_INTENSITY_ORDER = ["minimal", "moderate", "high", "very_high"]
BURNOUT_ORDER = ["Low", "Medium", "High"]
PROMPT_SKILL_ORDER = ["Beginner", "Intermediate", "Advanced"]

PALETTE = {
    "ink": "#1F2937",
    "muted": "#64748B",
    "grid": "#E5E7EB",
    "teal": "#119C8D",
    "blue": "#3A7DBA",
    "amber": "#E2A72E",
    "coral": "#D95550",
    "lavender": "#7B6FD6",
    "green": "#4E9B62",
}
BURNOUT_COLORS = {"Low": "#4E9B62", "Medium": "#E2A72E", "High": "#D95550"}
AI_INTENSITY_LABELS = {
    "minimal": "Minimal",
    "moderate": "Moderate",
    "high": "High",
    "very_high": "Very high",
}
USE_CASE_LABELS = {
    "Copywriting/Drafting": "Copywriting / drafting",
    "Debugging/Troubleshooting": "Debugging / troubleshooting",
    "Direct_Answer_Generation": "Direct answer generation",
    "Ideation": "Ideation",
    "Summarizing_Reading": "Summarizing reading",
}
FEATURE_LABELS = {
    "AI_Share": "AI share of learning hours",
    "AI_to_Study_Ratio": "AI-to-study ratio",
    "Anxiety_Level_During_Exams": "Exam anxiety",
    "Institutional_Policy": "Institutional policy",
    "Perceived_AI_Dependency": "Perceived AI dependency",
    "Pre_Semester_GPA": "Pre-semester GPA",
    "Primary_Use_Case": "Primary use case",
    "Prompt_Engineering_Skill": "Prompt engineering skill",
    "Tool_Diversity": "Tool diversity",
    "Total_Learning_Hours": "Total learning hours",
    "Traditional_Study_Hours": "Traditional study hours",
    "Very_High_AI": "Very high AI use",
    "Weekly_GenAI_Hours": "Weekly GenAI hours",
    "Year_of_Study": "Year of study",
}
"""),
        new_code_cell("""def find_dataset() -> Path:
    candidates = [
        Path("/kaggle/input/ai-impact-on-students/ai_student_impact_dataset (1).csv"),
        Path("/kaggle/input/ai-impact-on-students/ai_student_impact_dataset.csv"),
        Path("data/raw/ai_student_impact_dataset.csv"),
        Path("../data/raw/ai_student_impact_dataset.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = sorted(kaggle_input.rglob("ai_student_impact_dataset*.csv"))
        if matches:
            return matches[0]
    raise FileNotFoundError("Could not find ai_student_impact_dataset CSV.")


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["GPA_Delta"] = data["Post_Semester_GPA"] - data["Pre_Semester_GPA"]
    data["Total_Learning_Hours"] = (
        data["Weekly_GenAI_Hours"] + data["Traditional_Study_Hours"]
    )
    data["AI_Share"] = data["Weekly_GenAI_Hours"] / data[
        "Total_Learning_Hours"
    ].replace(0, np.nan)
    data["AI_to_Study_Ratio"] = data["Weekly_GenAI_Hours"] / data[
        "Traditional_Study_Hours"
    ].replace(0, np.nan)
    data["AI_Intensity"] = pd.cut(
        data["Weekly_GenAI_Hours"],
        bins=[-0.01, 2.0, 8.0, 15.0, 40.0],
        labels=AI_INTENSITY_ORDER,
        include_lowest=True,
    )
    data["Very_High_AI"] = data["Weekly_GenAI_Hours"] >= 15
    data["High_Burnout"] = data["Burnout_Risk_Level"] == "High"
    return data


dataset_path = find_dataset()
raw = pd.read_csv(dataset_path)
data = add_features(raw)

dataset_path
"""),
        new_markdown_cell("""## 1. Data audit

The dataset is structurally clean: 50k rows, a compact schema, no missing values, and no duplicate student identifiers. That makes it easy to focus on interpretation, while still being honest about provenance limitations.
"""),
        new_code_cell("""audit = pd.DataFrame(
    [
        {"check": "Rows", "value": f"{len(raw):,}"},
        {"check": "Columns", "value": f"{len(raw.columns):,}"},
        {"check": "Missing values", "value": f"{int(raw.isna().sum().sum()):,}"},
        {
            "check": "Duplicate Student_ID values",
            "value": f"{int(raw['Student_ID'].duplicated().sum()):,}",
        },
    ]
)
display(audit)
display(raw.head())
"""),
        new_markdown_cell("""## 2. AI usage landscape

The data lets us separate several behaviors that are often collapsed into one vague idea of "using AI": how much students use it, what they use it for, whether they have prompt skill, and whether they report dependency.
"""),
        new_code_cell("""usage_summary = pd.DataFrame(
    {
        "metric": [
            "Mean weekly GenAI hours",
            "Median weekly GenAI hours",
            "Mean traditional study hours",
            "Paid subscription share",
            "High burnout share",
        ],
        "value": [
            f"{data['Weekly_GenAI_Hours'].mean():.1f}",
            f"{data['Weekly_GenAI_Hours'].median():.1f}",
            f"{data['Traditional_Study_Hours'].mean():.1f}",
            f"{data['Paid_Subscription'].mean():.0%}",
            f"{data['High_Burnout'].mean():.0%}",
        ],
    }
)
display(usage_summary)
display(data["Primary_Use_Case"].value_counts().rename_axis("use_case").reset_index(name="students"))
"""),
        new_code_cell("""def set_theme() -> None:
    sns.set_theme(
        context="notebook",
        style="white",
        font="DejaVu Sans",
        rc={
            "axes.edgecolor": "white",
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": False,
        },
    )


def subtitle(fig: Figure, text: str, y: float) -> None:
    fig.text(0.09, y, text, ha="left", va="top", color=PALETTE["muted"], fontsize=11)


def wrapped(value: str, width: int = 24) -> str:
    return fill(value, width=width)
"""),
        new_markdown_cell("""## 3. More AI is not always better

The key pattern is nonlinear. Moderate and high AI use are not the problem by themselves. The risk changes sharply at very high use, where high-burnout risk becomes the dominant outcome.
"""),
        new_code_cell("""set_theme()
shares = (
    pd.crosstab(data["AI_Intensity"], data["Burnout_Risk_Level"], normalize="index")
    .reindex(index=AI_INTENSITY_ORDER, columns=BURNOUT_ORDER)
    .fillna(0)
)

fig, ax = plt.subplots(figsize=(10.8, 6.0))
y_positions = range(len(shares.index))
left = pd.Series(0.0, index=shares.index)
for burnout_level in BURNOUT_ORDER:
    values = shares[burnout_level]
    ax.barh(
        y_positions,
        values,
        left=left,
        label=burnout_level,
        color=BURNOUT_COLORS[burnout_level],
        height=0.58,
    )
    for position, value, start in zip(y_positions, values, left, strict=True):
        if value >= 0.08:
            text_color = "white" if burnout_level == "High" else PALETTE["ink"]
            ax.text(
                start + value / 2,
                position,
                f"{value:.0%}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )
    left += values

for position, value in zip(y_positions, shares["High"], strict=True):
    ax.text(
        1.025,
        position,
        f"{value:.0%} high risk",
        va="center",
        color=PALETTE["coral"],
        fontsize=10,
        fontweight="bold",
    )

ax.set_title("Burnout risk rises sharply at very high AI use", loc="left", pad=26)
subtitle(
    fig,
    (
        "Students using GenAI more than 15 hours/week show a much higher "
        "high-burnout share."
    ),
    y=0.91,
)
ax.set_xlabel("Share of students")
ax.set_ylabel("")
ax.set_yticks(list(y_positions))
ax.set_yticklabels([AI_INTENSITY_LABELS[label] for label in AI_INTENSITY_ORDER])
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.legend(title="", frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.01))
ax.set_xlim(0, 1.16)
ax.invert_yaxis()
ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.9)
sns.despine(ax=ax, left=True, bottom=True)
plt.show()
"""),
        new_code_cell("""summary = (
    data.groupby("AI_Intensity", observed=True)
    .agg(
        retention=("Skill_Retention_Score", "mean"),
        gpa_delta=("GPA_Delta", "mean"),
        high_burnout=("High_Burnout", "mean"),
    )
    .reindex(AI_INTENSITY_ORDER)
)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.0))
metrics = [
    ("retention", "Skill retention", "score", PALETTE["teal"], "{:.1f}"),
    ("gpa_delta", "GPA delta", "GPA points", PALETTE["blue"], "{:.2f}"),
    ("high_burnout", "High burnout risk", "share", PALETTE["coral"], "{:.0%}"),
]
for ax, (column, title, ylabel, color, value_format) in zip(axes, metrics, strict=True):
    summary[column].plot(kind="bar", ax=ax, color=color, width=0.72)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(AI_INTENSITY_ORDER)))
    ax.set_xticklabels(
        [AI_INTENSITY_LABELS[label] for label in AI_INTENSITY_ORDER],
        rotation=25,
    )
    if column == "high_burnout":
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    for patch in ax.patches:
        bar = cast(Rectangle, patch)
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            value_format.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
            color=PALETTE["ink"],
            fontweight="bold",
        )
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.9)
    sns.despine(ax=ax)

fig.suptitle("More AI is not always better", x=0.07, y=1.02, ha="left")
subtitle(
    fig,
    "High use performs well on outcomes, but very high use comes with a burnout cliff.",
    y=0.96,
)
fig.tight_layout()
plt.show()
"""),
        new_markdown_cell("""## 4. Prompt skill premium

Prompt skill is the clearest differentiator for skill retention. The strongest segment is not generic AI usage, but advanced prompt skill applied to debugging and troubleshooting.
"""),
        new_code_cell("""pivot = (
    data.pivot_table(
        index="Primary_Use_Case",
        columns="Prompt_Engineering_Skill",
        values="Skill_Retention_Score",
        aggfunc="mean",
        observed=True,
    )
    .reindex(columns=PROMPT_SKILL_ORDER)
    .sort_values("Advanced", ascending=False)
)
pivot.index = [USE_CASE_LABELS.get(str(label), str(label)) for label in pivot.index]

fig, ax = plt.subplots(figsize=(10.2, 6.0))
sns.heatmap(
    pivot,
    annot=True,
    fmt=".1f",
    cmap=sns.blend_palette(["#EEF6F6", "#7ECBC2", "#0F766E"], as_cmap=True),
    linewidths=1.0,
    linecolor="white",
    cbar=False,
    ax=ax,
)
ax.set_title("Prompt skill changes the value of AI use cases", loc="left", pad=22)
subtitle(
    fig,
    "Mean skill retention score by primary use case and self-assessed prompt skill.",
    y=0.91,
)
ax.set_xlabel("Prompt engineering skill")
ax.set_ylabel("Primary AI use case")
ax.set_yticklabels([wrapped(label, 22) for label in pivot.index], rotation=0)
plt.show()
"""),
        new_markdown_cell("""## 5. Tool vs dependency

The strongest observed segments are not simply the heaviest AI users. The most compelling profile combines advanced prompt skill, a task-oriented use case, and controlled burnout risk.
"""),
        new_code_cell("""segments = (
    data.groupby(
        ["Primary_Use_Case", "Prompt_Engineering_Skill", "AI_Intensity"],
        observed=True,
    )
    .agg(
        n=("Student_ID", "size"),
        retention=("Skill_Retention_Score", "mean"),
        high_burnout=("High_Burnout", "mean"),
    )
    .reset_index()
)
segments = segments[segments["n"] >= 500].copy()
segments["segment"] = (
    segments["Prompt_Engineering_Skill"].astype(str)
    + " prompts · "
    + segments["Primary_Use_Case"]
    .map(USE_CASE_LABELS)
    .fillna(segments["Primary_Use_Case"].astype(str))
    + " · "
    + segments["AI_Intensity"].astype(str).map(AI_INTENSITY_LABELS)
)
top = segments.sort_values("retention", ascending=False).head(8).iloc[::-1]

fig, ax = plt.subplots(figsize=(10.8, 6.8))
colors = top["high_burnout"].map(
    lambda value: PALETTE["coral"] if value >= 0.5 else PALETTE["teal"]
)
y_positions = range(len(top))
ax.barh(list(y_positions), top["retention"], color=colors, height=0.58)
ax.set_title(
    "The best observed segments are not simply the heaviest AI users",
    loc="left",
    pad=26,
)
subtitle(
    fig,
    "Top segments by skill retention, filtered to groups with at least 500 students.",
    y=0.91,
)
ax.set_xlabel("Mean skill retention score")
ax.set_ylabel("")
ax.set_xlim(74, 91.5)
ax.set_yticks(list(y_positions))
ax.set_yticklabels([wrapped(label, 44) for label in top["segment"]])
for patch, burnout in zip(ax.patches, top["high_burnout"], strict=True):
    bar = cast(Rectangle, patch)
    ax.text(
        bar.get_width() + 0.25,
        bar.get_y() + bar.get_height() / 2,
        f"{bar.get_width():.1f}  |  {burnout:.0%} high burnout",
        va="center",
        fontsize=9,
        color=PALETTE["ink"],
    )
ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.9)
sns.despine(ax=ax, left=True)
plt.show()
"""),
        new_markdown_cell("""## 6. Lightweight modeling

The model section is intentionally modest. `Post_Semester_GPA` is mostly anchored by `Pre_Semester_GPA`, so the better portfolio questions are GPA change, skill retention, and burnout risk.
"""),
        new_code_cell("""FEATURE_COLUMNS = [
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
CATEGORICAL_FEATURES = [
    "Major_Category",
    "Year_of_Study",
    "Primary_Use_Case",
    "Prompt_Engineering_Skill",
    "Paid_Subscription",
    "Institutional_Policy",
    "Very_High_AI",
]
NUMERIC_FEATURES = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES
]


def preprocessor() -> ColumnTransformer:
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


def regression_baselines(target: str) -> pd.DataFrame:
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURE_COLUMNS],
        data[target],
        test_size=0.2,
        random_state=42,
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=80,
            min_samples_leaf=40,
            random_state=42,
            n_jobs=-1,
        ),
    }
    rows = []
    for model_name, estimator in models.items():
        model = Pipeline([("preprocess", preprocessor()), ("model", estimator)])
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


regression_results = pd.concat(
    [
        regression_baselines("Post_Semester_GPA"),
        regression_baselines("GPA_Delta"),
        regression_baselines("Skill_Retention_Score"),
    ],
    ignore_index=True,
)
display(regression_results.round(3))
"""),
        new_code_cell("""x_train, x_test, y_train, y_test = train_test_split(
    data[FEATURE_COLUMNS],
    data["Burnout_Risk_Level"],
    test_size=0.2,
    random_state=42,
    stratify=data["Burnout_Risk_Level"],
)
classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=120,
        min_samples_leaf=40,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}
classification_rows = []
for model_name, estimator in classifiers.items():
    model = Pipeline([("preprocess", preprocessor()), ("model", estimator)])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    classification_rows.append(
        {
            "target": "Burnout_Risk_Level",
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "macro_f1": f1_score(y_test, predictions, average="macro"),
        }
    )

display(pd.DataFrame(classification_rows).round(3))
"""),
        new_code_cell(
            """def permutation_frame(target: str, scoring: str) -> pd.DataFrame:
    stratify = data[target] if target == "Burnout_Risk_Level" else None
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURE_COLUMNS],
        data[target],
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )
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
    model = Pipeline([("preprocess", preprocessor()), ("model", estimator)])
    model.fit(x_train, y_train)
    sample = x_test.sample(min(2500, len(x_test)), random_state=42)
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


def plot_importance(importance: pd.DataFrame, title: str, color: str) -> None:
    top = importance.head(10).iloc[::-1].copy()
    top["feature_label"] = top["feature"].map(FEATURE_LABELS).fillna(top["feature"])
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.barh(top["feature_label"], top["importance"], color=color)
    ax.set_title(title, loc="left", pad=22)
    ax.set_xlabel("Mean permutation importance")
    ax.set_ylabel("")
    for patch in ax.patches:
        bar = cast(Rectangle, patch)
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {bar.get_width():.3f}",
            va="center",
            fontsize=9,
            color=PALETTE["ink"],
        )
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.9)
    sns.despine(ax=ax, left=True)
    plt.show()


retention_importance = permutation_frame("Skill_Retention_Score", scoring="r2")
plot_importance(
    retention_importance,
    "Prompt skill is the strongest signal for skill retention",
    PALETTE["lavender"],
)

burnout_importance = permutation_frame("Burnout_Risk_Level", scoring="f1_macro")
plot_importance(
    burnout_importance,
    "Burnout risk is driven most by AI intensity",
    PALETTE["coral"],
)
"""
        ),
        new_markdown_cell("""## Practical recommendations

1. **Teach prompt skill, not just AI access.** Advanced prompt skill is associated with much higher skill retention.
2. **Encourage task-oriented AI use.** Debugging/troubleshooting with advanced prompts is the strongest observed segment.
3. **Monitor very high usage.** Very high GenAI hours are associated with a sharp increase in high-burnout risk.
4. **Avoid causal overclaiming.** The dataset is useful for portfolio storytelling and modeling practice, but not for proving that AI causes the observed outcomes.
"""),
    ]

    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(f"Built notebook at {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
