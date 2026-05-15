"""Generate portfolio figures used by README and the story notebook."""

from __future__ import annotations

from ai_student_impact.data import load_raw_data
from ai_student_impact.features import add_analysis_features
from ai_student_impact.modeling import feature_importance
from ai_student_impact.paths import FIGURES_DIR
from ai_student_impact.plots import (
    plot_ai_intensity_outcomes,
    plot_burnout_by_ai_intensity,
    plot_feature_importance,
    plot_prompt_use_case_heatmap,
    plot_top_segments,
)


def main() -> None:
    """Build all static portfolio figures."""
    data = add_analysis_features(load_raw_data())
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_burnout_by_ai_intensity(
        data,
        FIGURES_DIR / "burnout_by_ai_intensity.png",
    )
    plot_prompt_use_case_heatmap(
        data,
        FIGURES_DIR / "prompt_skill_use_case_heatmap.png",
    )
    plot_ai_intensity_outcomes(
        data,
        FIGURES_DIR / "ai_intensity_outcomes.png",
    )
    plot_top_segments(
        data,
        FIGURES_DIR / "segment_retention_burnout_map.png",
    )

    retention_importance = feature_importance(
        data,
        target="Skill_Retention_Score",
        scoring="r2",
    )
    plot_feature_importance(
        retention_importance,
        FIGURES_DIR / "skill_retention_feature_importance.png",
        title="Prompt skill is the strongest signal for skill retention",
    )

    burnout_importance = feature_importance(
        data,
        target="Burnout_Risk_Level",
        scoring="f1_macro",
    )
    plot_feature_importance(
        burnout_importance,
        FIGURES_DIR / "burnout_feature_importance.png",
        title="Burnout risk is driven most by AI intensity",
        color="#D95F59",
    )

    print(f"Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
