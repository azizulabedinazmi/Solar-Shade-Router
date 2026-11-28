# Targets run on Linux/macOS/Kaggle. On Windows use the commands in README "Without make".
PY ?= python

.PHONY: setup lint test smoke data labels train eval figures paper all clean

setup:
	$(PY) -m pip install -e ".[dev,geo,figures]"
	pre-commit install

lint:
	ruff check . && ruff format --check .

test:
	pytest -q

smoke:
	$(PY) scripts/smoke_demo.py

# Phase 4 targets (scripts are added when implemented)
data:
	$(PY) scripts/download_data.py --config configs/data_dhaka.yaml

train:
	torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/segformer_b2.yaml

eval:
	$(PY) scripts/evaluate.py --config configs/eval.yaml

figures:
	$(PY) scripts/make_figures.py

paper:
	$(MAKE) -C ../thermowalk-paper

all: data train eval figures paper

clean:
	rm -rf .pytest_cache .ruff_cache build dist
