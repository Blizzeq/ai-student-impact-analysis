# Methodology

This project is a portfolio-grade exploratory analysis of the Kaggle dataset
"Impact of Ai on Students". The goal is to produce a clear, reproducible story
about student AI usage, learning outcomes, and burnout risk without overstating
what the data can prove.

## Analysis Positioning

The analysis is intentionally hybrid:

- EDA explains the dataset and surfaces the main relationships.
- Feature engineering creates interpretable variables such as AI intensity,
  AI share of learning hours, and GPA delta.
- Modeling is used as supporting evidence, not as the core product.
- Visual design is optimized for portfolio communication and public review.

## Data Audit

The raw data contains:

- 50,000 student records;
- 16 source columns;
- no missing values in the downloaded version used here;
- unique `Student_ID` values.

The source dataset is small enough to keep in the repository and is published
as CC0: Public Domain by the dataset author.

## Derived Features

The project adds the following analysis fields:

| Feature | Definition | Why it matters |
|---|---|---|
| `GPA_Delta` | `Post_Semester_GPA - Pre_Semester_GPA` | More informative than raw post-semester GPA because it controls for starting academic level. |
| `Total_Learning_Hours` | `Weekly_GenAI_Hours + Traditional_Study_Hours` | Captures total declared study effort. |
| `AI_Share` | `Weekly_GenAI_Hours / Total_Learning_Hours` | Measures how much learning time is AI-mediated. |
| `AI_to_Study_Ratio` | `Weekly_GenAI_Hours / Traditional_Study_Hours` | Captures AI reliance relative to traditional study. |
| `AI_Intensity` | Binned weekly GenAI hours | Enables readable portfolio charts and segment comparisons. |
| `Very_High_AI` | `Weekly_GenAI_Hours >= 15` | Flags the segment with the clearest burnout pattern. |
| `High_Burnout` | `Burnout_Risk_Level == "High"` | Simplifies burnout shares in visuals. |

## AI Intensity Bins

The notebook uses the following weekly GenAI hour bins:

| Label | Weekly GenAI hours |
|---|---:|
| `minimal` | 0 to 2 |
| `moderate` | more than 2 to 8 |
| `high` | more than 8 to 15 |
| `very_high` | more than 15 to 40 |

These are analytical bins chosen for interpretability. They are not official
educational thresholds.

## Modeling Choices

The project reports compact baseline models for:

- `Post_Semester_GPA`;
- `GPA_Delta`;
- `Skill_Retention_Score`;
- `Burnout_Risk_Level`.

`Post_Semester_GPA` is treated carefully because it is strongly anchored by
`Pre_Semester_GPA`. A high score on this target is therefore not especially
interesting by itself. `GPA_Delta`, retention, and burnout are more useful for
the portfolio story.

Models are intentionally simple:

- linear regression for numeric targets;
- random forest regression for nonlinear numeric baselines;
- logistic regression for burnout classification;
- random forest classification for nonlinear burnout baselines;
- permutation importance for model interpretation.

The aim is interpretability and evidence discipline, not maximizing predictive
performance.

## Evaluation

Regression models are evaluated with:

- MAE;
- RMSE;
- R-squared.

Burnout classification is evaluated with:

- accuracy;
- macro F1.

Macro F1 is important because it prevents the majority burnout class from
dominating the interpretation.

## Interpretation Rules

This project follows a conservative interpretation standard:

- Associations are described as observed relationships, not causes.
- Model importances are treated as predictive signals, not causal drivers.
- Burnout labels are treated as dataset risk categories, not clinical outcomes.
- Recommendations are framed as practical hypotheses for education design, not
  universal policy claims.

## Reproducibility

The primary reproducibility command is:

```bash
make verify
```

It validates data access, rebuilds figures, rebuilds and executes both
notebooks, runs code quality checks, and executes tests.
