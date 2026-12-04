# Local development targets (Linux/macOS; on Windows run the same commands directly).
# Reported runs happen on Kaggle: see kaggle/KAGGLE.md and the kaggle-* targets.
PY ?= python

.PHONY: setup lint test smoke figures pilot-data pilot-routing kaggle-stage clean

setup:
	$(PY) -m pip install -e ".[dev,geo,figures]"
	pre-commit install

lint:
	ruff check . && ruff format --check .

test:
	pytest -q

smoke:
	$(PY) scripts/smoke_demo.py

# Figures, README results table and banner from the committed results/kaggle outputs
figures:
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_banner.py

# Local debug on the Old Dhaka pilot area (not reported in the paper)
pilot-data:
	$(PY) scripts/build_area.py --config configs/data/pilot_old_dhaka.yaml

pilot-routing:
	$(PY) scripts/route_pilot.py --config configs/routing/pilot_old_dhaka.yaml

# Stage Kaggle uploads (does not contact Kaggle; pushing is a separate, approved step)
kaggle-stage:
	$(PY) scripts/kaggle_run.py stage-code
	$(PY) scripts/kaggle_run.py stage data_tiles
	$(PY) scripts/kaggle_run.py stage train --config configs/train/segformer_b2_pilot.yaml

clean:
	rm -rf .pytest_cache .ruff_cache build dist
