# AI Tutor or Cheat Code?

[![CI](https://github.com/Blizzeq/ai-student-impact-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Blizzeq/ai-student-impact-analysis/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB.svg)](https://www.python.org/)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-4B32C3.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Portfolio analysis of how GenAI usage relates to student outcomes, skill
retention, and burnout risk.

The central story is deliberately balanced: in this dataset, AI is not simply
"good" or "bad". Outcomes are more strongly shaped by usage intensity, use
case, prompt skill, and signs of dependency.

> This is an exploratory analytics project. The source methodology is not fully
> documented, so results should be read as associations, not causal claims.

## What This Project Shows

This repository is built as a public portfolio project, not just a notebook dump.
It combines:

- exploratory data analysis and visual storytelling;
- interpretable feature engineering;
- lightweight modeling for outcome and risk signals;
- publication-ready figures for GitHub and Kaggle;
- reproducible local commands and CI checks.

## Key Results

| Finding | Evidence |
|---|---:|
| Very high AI usage is the clearest burnout warning sign. | High-burnout share rises from **9%** for minimal users to **65%** for very high users. |
| Prompt skill is the strongest retention signal. | Mean retention is **82.1** for advanced prompt skill vs **71.1** for beginners. |
| The strongest observed segment is task-oriented, not generic AI use. | Advanced prompts for debugging/troubleshooting reach **88.4** mean retention. |
| Final GPA is not the best modeling target. | `Post_Semester_GPA` is heavily anchored by `Pre_Semester_GPA`; `GPA_Delta` is more informative. |
| ML helps interpret the story, but it is not the headline. | Burnout classification reaches about **0.52 macro F1**, so model claims stay modest. |

## Story Figures

![Burnout by AI intensity](reports/figures/burnout_by_ai_intensity.png)

![Prompt skill and use case heatmap](reports/figures/prompt_skill_use_case_heatmap.png)

![AI intensity outcomes](reports/figures/ai_intensity_outcomes.png)

![Segment scorecard](reports/figures/segment_retention_burnout_map.png)

## Notebooks

| Notebook | Purpose |
|---|---|
| [`notebooks/01_ai_student_impact_story.ipynb`](notebooks/01_ai_student_impact_story.ipynb) | Main GitHub notebook using the project package in `src/`. |
| [`notebooks/kaggle_ai_student_impact_story.ipynb`](notebooks/kaggle_ai_student_impact_story.ipynb) | Standalone Kaggle-ready notebook with inline helpers and `/kaggle/input` data discovery. |

## Data Source

This project uses the Kaggle dataset
[Impact of Ai on Students](https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students)
by Nagi sisiro.

- Source license: **CC0: Public Domain**
- Raw file in this repo: `data/raw/ai_student_impact_dataset.csv`
- Dataset size in this repo: about 5.6 MB

The dataset is included because it is small and published as CC0. See
[`data/README.md`](data/README.md) and [`DATA_LICENSE.md`](DATA_LICENSE.md) for
the data-specific notes.

## Reproduce Locally

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
```

Run the core project checks:

```bash
make verify
```

GitHub Actions runs a lighter public CI check on push. `make verify` is the
full local validation path and also executes both notebooks.

Or run the steps manually:

```bash
uv run python scripts/check_data.py
uv run python scripts/build_figures.py
uv run python scripts/build_story_notebook.py
uv run python scripts/build_kaggle_notebook.py
uv run jupyter nbconvert --to notebook --execute notebooks/01_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300
uv run jupyter nbconvert --to notebook --execute notebooks/kaggle_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300
uv run black --check .
uv run ruff check .
uv run mypy src scripts tests
uv run pytest
```

To refresh the raw dataset from Kaggle's public download endpoint:

```bash
uv run python scripts/download_data.py
```

## Methodology

The analysis focuses on three outcomes:

- `GPA_Delta`: post-semester GPA minus pre-semester GPA;
- `Skill_Retention_Score`: the clearest learning-retention target;
- `Burnout_Risk_Level`: an ordinal risk label modeled as a compact classifier.

`Post_Semester_GPA` is reported carefully because it is dominated by
`Pre_Semester_GPA`. This makes it less interesting as a standalone headline
target and more useful as a baseline check.

The modeling layer is intentionally modest: linear/logistic baselines and
random forests with permutation importance. The goal is interpretability and
story support, not leaderboard optimization.

More detail is available in [`docs/methodology.md`](docs/methodology.md).

## Limitations

- The data source does not provide enough methodological detail to support
  causal claims.
- The analysis treats the dataset as an educational/portfolio dataset.
- Observed relationships may reflect how the dataset was generated or sampled.
- Burnout labels are analyzed as risk signals, not clinical or diagnostic
  measures.

## Repository Structure

```text
ai-student-impact-analysis/
├── .github/workflows/        # CI checks for public GitHub usage
├── data/
│   ├── raw/                  # Original Kaggle CSV
│   └── processed/            # Placeholder for derived data
├── docs/                     # Methodology and project notes
├── notebooks/                # GitHub and Kaggle notebooks
├── reports/figures/          # Exported portfolio figures
├── scripts/                  # Reproducible project commands
├── src/ai_student_impact/    # Data, feature, plotting, and modeling helpers
└── tests/                    # Lightweight project tests
```

## Kaggle Publication

For Kaggle, upload or create a notebook from:

```text
notebooks/kaggle_ai_student_impact_story.ipynb
```

That notebook is self-contained and does not import local project modules from
`src/`. It searches `/kaggle/input` for `ai_student_impact_dataset*.csv`, then
falls back to the repository-local raw data path for local execution.

## License

Code, documentation, and project structure are released under the
[MIT License](LICENSE). The source dataset is published separately under CC0:
Public Domain by the Kaggle dataset author.
