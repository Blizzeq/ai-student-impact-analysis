# Notebooks

This project has two notebooks with different publication targets.

| Notebook | Target | Notes |
|---|---|---|
| `01_ai_student_impact_story.ipynb` | GitHub portfolio repository | Uses the reusable package code from `src/ai_student_impact`. |
| `kaggle_ai_student_impact_story.ipynb` | Kaggle notebook publication | Standalone notebook with inline helpers and Kaggle input path discovery. |

Rebuild both notebooks from scripts:

```bash
uv run python scripts/build_story_notebook.py
uv run python scripts/build_kaggle_notebook.py
```

Execute them locally:

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/01_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300
uv run jupyter nbconvert --to notebook --execute notebooks/kaggle_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300
```

The Kaggle notebook should be the file uploaded to Kaggle. It does not require
the local `src` package.
