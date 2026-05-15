.PHONY: setup data figures notebooks quality test verify clean

setup:
	uv sync

data:
	uv run python scripts/check_data.py

figures:
	uv run python scripts/build_figures.py

notebooks:
	uv run python scripts/build_story_notebook.py
	uv run python scripts/build_kaggle_notebook.py
	uv run jupyter nbconvert --to notebook --execute notebooks/01_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300
	uv run jupyter nbconvert --to notebook --execute notebooks/kaggle_ai_student_impact_story.ipynb --inplace --ExecutePreprocessor.timeout=300

quality:
	uv run black --check .
	uv run ruff check .
	uv run mypy src scripts tests

test:
	uv run pytest

verify: data figures notebooks quality test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -path ./.venv -prune -o -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -path ./.venv -prune -o -name ".DS_Store" -exec rm -f {} +
