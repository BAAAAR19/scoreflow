# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0

PY ?= python

.PHONY: install check lint typecheck test test-fast license reproduce figures

install:            ## editable install with all extras
	$(PY) -m pip install -e ".[dev,experiments]"

check: lint typecheck license test   ## everything CI runs

lint:
	ruff check . && ruff format --check .

typecheck:
	mypy

test:
	pytest --cov --cov-report=term-missing

test-fast:
	pytest -m "not slow" -x -q

license:            ## REUSE 3.3 compliance (every file has a license)
	reuse lint

reproduce:          ## re-run all four experiments (~30 min on a laptop CPU)
	cd experiments && $(PY) exp1_discretization.py && $(PY) exp2_likelihood.py \
	  && $(PY) exp3_learned_2d.py && $(PY) exp4_digits.py

figures:            ## re-draw figures from results/*.json without re-running
	cd experiments && for e in exp1_discretization exp2_likelihood exp3_learned_2d exp4_digits; do \
	  $(PY) $$e.py --plot-only || exit 1; done
