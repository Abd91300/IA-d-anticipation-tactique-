PY := .venv/bin/python

.PHONY: setup data baselines test all

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev]"

data:
	$(PY) -m anticipation.data

baselines:
	$(PY) -m anticipation.run_baselines

test:
	$(PY) -m pytest -q

all: data baselines
