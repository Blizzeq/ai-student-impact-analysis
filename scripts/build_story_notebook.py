"""Build the portfolio story notebook from reproducible source cells."""

# ruff: noqa: E501
# mypy: disable-error-code=no-untyped-call

from __future__ import annotations

from typing import Any

import nbformat
from nbformat.v4 import (
    new_code_cell,
    new_markdown_cell,
    new_notebook,
)

from ai_student_impact.paths import PROJECT_ROOT

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_ai_student_impact_story.ipynb"


def main() -> None:
    """Create the main story notebook."""
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)

    cells: list[Any] = [
        new_markdown_cell("""# AI Tutor or Cheat Code?

## GenAI usage, student outcomes, and burnout risk

This notebook explores a portfolio dataset about student GenAI usage, academic outcomes, skill retention, and burnout risk.

The main story is deliberately balanced: in this dataset, AI is not simply "good" or "bad". The outcome depends on intensity, use case, prompt skill, and signs of dependency.

**Important note:** the data collection methodology is not fully documented, so all findings are treated as exploratory associations rather than causal claims.
"""),
        new_code_cell("""import pandas as pd
from IPython.display import Image, display

from ai_student_impact.data import EXPECTED_COLUMNS, load_raw_data
from ai_student_impact.features import add_analysis_features
from ai_student_impact.modeling import (
    burnout_classifier_baselines,
    feature_importance,
    regression_baselines,
)
from ai_student_impact.paths import FIGURES_DIR
from ai_student_impact.plots import (
    plot_ai_intensity_outcomes,
    plot_burnout_by_ai_intensity,
    plot_feature_importance,
    plot_prompt_use_case_heatmap,
    plot_top_segments,
)

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 140)

raw = load_raw_data()
data = add_analysis_features(raw)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
"""),
        new_markdown_cell("""## 1. Data audit

Before interpreting anything, we check whether the dataset is structurally ready for analysis: row count, schema, missing values, and duplicate student IDs.
"""),
        new_code_cell("""audit = pd.DataFrame(
    [
        {"check": "Rows", "value": f"{len(raw):,}"},
        {"check": "Columns", "value": f"{len(raw.columns):,}"},
        {
            "check": "Expected columns present",
            "value": set(raw.columns) == set(EXPECTED_COLUMNS),
        },
        {"check": "Missing values", "value": f"{int(raw.isna().sum().sum()):,}"},
        {
            "check": "Duplicate Student_ID values",
            "value": f"{int(raw['Student_ID'].duplicated().sum()):,}",
        },
    ]
)
display(audit)
display(raw.head(5))
"""),
        new_markdown_cell("""## 2. AI usage landscape

The dataset covers several distinct dimensions of GenAI behavior: time spent with AI, primary use case, prompt skill, tool diversity, and perceived dependency.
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
display(data["Primary_Use_Case"].value_counts().rename_axis("primary_use_case").reset_index(name="students"))
"""),
        new_markdown_cell("""## 3. More AI is not always better

The most useful pattern is not linear. Moderate and high AI usage are not the problem in isolation. The risk changes sharply at very high usage, where high-burnout risk becomes the dominant outcome.
"""),
        new_code_cell("""burnout_path = plot_burnout_by_ai_intensity(
    data,
    FIGURES_DIR / "burnout_by_ai_intensity.png",
)
display(Image(filename=str(burnout_path)))

ai_outcomes_path = plot_ai_intensity_outcomes(
    data,
    FIGURES_DIR / "ai_intensity_outcomes.png",
)
display(Image(filename=str(ai_outcomes_path)))
"""),
        new_markdown_cell("""## 4. Prompt skill premium

Prompt skill is the clearest differentiator for skill retention. The strongest segment is not generic AI usage, but advanced prompt skill applied to debugging and troubleshooting.
"""),
        new_code_cell("""heatmap_path = plot_prompt_use_case_heatmap(
    data,
    FIGURES_DIR / "prompt_skill_use_case_heatmap.png",
)
display(Image(filename=str(heatmap_path)))

prompt_summary = (
    data.groupby("Prompt_Engineering_Skill")
    .agg(
        students=("Student_ID", "size"),
        retention=("Skill_Retention_Score", "mean"),
        gpa_delta=("GPA_Delta", "mean"),
        high_burnout=("High_Burnout", "mean"),
    )
    .round(3)
    .reset_index()
)
display(prompt_summary)
"""),
        new_markdown_cell("""## 5. Tool vs dependency

The portfolio takeaway is practical: AI appears most useful when it behaves like a tool for work and learning, and riskier when usage intensity becomes very high. This scorecard shows the strongest observed segments by skill retention while keeping burnout visible.
"""),
        new_code_cell("""segment_path = plot_top_segments(
    data,
    FIGURES_DIR / "segment_retention_burnout_map.png",
)
display(Image(filename=str(segment_path)))
"""),
        new_markdown_cell("""## 6. Lightweight modeling: useful, not theatrical

The model section is intentionally modest. `Post_Semester_GPA` is mostly explained by `Pre_Semester_GPA`, so the better portfolio questions are:

- Can we model GPA change rather than final GPA?
- Which features matter for skill retention?
- Can we classify burnout risk well enough to understand signals?
"""),
        new_code_cell("""regression_results = regression_baselines(data)
classification_results = burnout_classifier_baselines(data)

display(regression_results.round(3))
display(classification_results.round(3))
"""),
        new_code_cell("""retention_importance = feature_importance(
    data,
    target="Skill_Retention_Score",
    scoring="r2",
)
retention_importance_path = plot_feature_importance(
    retention_importance,
    FIGURES_DIR / "skill_retention_feature_importance.png",
    title="Prompt skill is the strongest signal for skill retention",
)
display(Image(filename=str(retention_importance_path)))

burnout_importance = feature_importance(
    data,
    target="Burnout_Risk_Level",
    scoring="f1_macro",
)
burnout_importance_path = plot_feature_importance(
    burnout_importance,
    FIGURES_DIR / "burnout_feature_importance.png",
    title="Burnout risk is driven most by AI intensity",
    color="#D95550",
)
display(Image(filename=str(burnout_importance_path)))
"""),
        new_markdown_cell("""## Practical recommendations

1. **Teach prompt skill, not just AI access.** Advanced prompt skill is associated with much higher skill retention.
2. **Encourage task-oriented AI use.** Debugging/troubleshooting with advanced prompts is the strongest observed segment.
3. **Monitor very high usage.** Very high GenAI hours are associated with a sharp increase in high-burnout risk.
4. **Avoid causal overclaiming.** The dataset is useful for portfolio storytelling and modeling practice, but not for proving that AI causes the observed outcomes.

## Kaggle adaptation

For Kaggle, this notebook can be published as a cleaner story version: keep the narrative, figures, and final recommendations, while hiding or simplifying project-specific helper modules if needed.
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
