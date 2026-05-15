"""Portfolio-ready plots for the AI student impact analysis."""

from pathlib import Path
from textwrap import fill
from typing import cast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from ai_student_impact.features import (
    AI_INTENSITY_ORDER,
    BURNOUT_ORDER,
    PROMPT_SKILL_ORDER,
)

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
    "panel": "#F8FAFC",
}

BURNOUT_COLORS = {
    "Low": "#4E9B62",
    "Medium": "#E2A72E",
    "High": "#D95550",
}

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


def set_theme() -> None:
    """Apply a restrained visual theme for all project figures."""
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


def _subtitle(fig: Figure, text: str, *, y: float) -> None:
    fig.text(0.09, y, text, ha="left", va="top", color=PALETTE["muted"], fontsize=11)


def _wrapped(value: str, width: int = 24) -> str:
    return fill(value, width=width)


def save_figure(fig: Figure, output_path: Path) -> Path:
    """Save a figure with consistent export settings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def plot_burnout_by_ai_intensity(data: pd.DataFrame, output_path: Path) -> Path:
    """Create a stacked bar chart of burnout risk by AI intensity."""
    set_theme()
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

    high_values = shares["High"]
    for position, value in zip(y_positions, high_values, strict=True):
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
    _subtitle(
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
    ax.legend(
        title="",
        frameon=False,
        ncols=3,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
    )
    ax.set_xlim(0, 1.16)
    ax.invert_yaxis()
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.9)
    sns.despine(ax=ax, left=True, bottom=True)
    return save_figure(fig, output_path)


def plot_prompt_use_case_heatmap(data: pd.DataFrame, output_path: Path) -> Path:
    """Create a heatmap of retention by use case and prompt skill."""
    set_theme()
    pivot = (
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
    _subtitle(
        fig,
        (
            "Mean skill retention score by primary use case and self-assessed "
            "prompt skill."
        ),
        y=0.91,
    )
    ax.set_xlabel("Prompt engineering skill")
    ax.set_ylabel("Primary AI use case")
    ax.set_yticklabels([_wrapped(label, 22) for label in pivot.index], rotation=0)
    return save_figure(fig, output_path)


def plot_ai_intensity_outcomes(data: pd.DataFrame, output_path: Path) -> Path:
    """Create a compact outcome profile by AI intensity."""
    set_theme()
    summary = (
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
    for ax, (column, title, ylabel, color, value_format) in zip(
        axes,
        metrics,
        strict=True,
    ):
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
    _subtitle(
        fig,
        (
            "High use performs well on outcomes, but very high use comes with "
            "a burnout cliff."
        ),
        y=0.96,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_top_segments(data: pd.DataFrame, output_path: Path) -> Path:
    """Create a scorecard of the strongest observed student segments."""
    set_theme()
    segments = (
        data.groupby(
            ["Primary_Use_Case", "Prompt_Engineering_Skill", "AI_Intensity"],
            observed=True,
        )
        .agg(
            n=("Student_ID", "size"),
            retention=("Skill_Retention_Score", "mean"),
            high_burnout=("High_Burnout", "mean"),
            gpa_delta=("GPA_Delta", "mean"),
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
    _subtitle(
        fig,
        (
            "Top segments by skill retention, filtered to groups with at least "
            "500 students."
        ),
        y=0.91,
    )
    ax.set_xlabel("Mean skill retention score")
    ax.set_ylabel("")
    ax.set_xlim(74, 91.5)
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels([_wrapped(label, 44) for label in top["segment"]])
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
    return save_figure(fig, output_path)


def plot_feature_importance(
    importance: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    color: str = PALETTE["lavender"],
    top_n: int = 10,
) -> Path:
    """Create a horizontal bar chart for permutation importance."""
    set_theme()
    top = importance.head(top_n).iloc[::-1].copy()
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
    return save_figure(fig, output_path)
