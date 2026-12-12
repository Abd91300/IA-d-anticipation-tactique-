PY := .venv/bin/python

.PHONY: setup data baselines sequentiel demo test all

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev]"

data:
	$(PY) -m anticipation.data

baselines:
	$(PY) -m anticipation.run_baselines

sequentiel:
	$(PY) -m anticipation.run_sequentiel

demo:
	$(PY) -m streamlit run app/demo.py

test:
	$(PY) -m pytest -q

all: data baselines sequentiel
