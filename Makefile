# Local development targets (Linux/macOS; on Windows run the same commands directly).
# Reported runs happen on Kaggle: see kaggle/KAGGLE.md and the kaggle-* targets.
PY ?= python

.PHONY: setup lint test check smoke figures kaggle-stage clean

setup:
	$(PY) -m pip install -e ".[dev,geo,figures]"
	pre-commit install

lint:
	ruff check . && ruff format --check .

test:
	pytest -q

# The same steps as .github/workflows/ci.yml, run locally (offline) before a push
check: lint test

smoke:
	$(PY) scripts/smoke_demo.py

# Figures, README results table and banner from the committed results/kaggle outputs
figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_banner.py

# Stage Kaggle uploads (does not contact Kaggle; pushing is a separate, approved step)
kaggle-stage:
	$(PY) scripts/kaggle_run.py stage-code
	$(PY) scripts/kaggle_run.py stage data_tiles
	$(PY) scripts/kaggle_run.py stage train --config configs/train/segformer_b2.yaml

clean:
	rm -rf .pytest_cache .ruff_cache build dist
