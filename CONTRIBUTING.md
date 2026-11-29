# Contributing

Thanks for your interest in improving scoreflow.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments]"
make check        # ruff, mypy --strict, reuse lint, pytest
```

## Ground rules

* **Every numerical claim needs a test against a reference.** The Gaussian-mixture
  oracle (`scoreflow.gmm.DiffusedGMM`) supplies exact scores, densities and moments, so
  prefer exact comparisons. Use statistical tests only when there is no closed form, and
  state the tolerance in standard errors.
* **Statistical tests must be seeded** and calibrated so they fail for real bugs, not by
  chance. Put heavy ones under `@pytest.mark.slow`.
* Code is typed (`mypy --strict`) and formatted with `ruff format`.
* Document the mathematics in [`docs/theory.md`](docs/theory.md) when you add an
  algorithm.

## Licensing of contributions

This project follows the [REUSE Specification](https://reuse.software). Start every new
source file with:

```python
# SPDX-FileCopyrightText: <year> <your name>
# SPDX-License-Identifier: Apache-2.0
```

Prose and figures are covered by `REUSE.toml` (CC-BY-4.0). Run `reuse lint` before
opening a pull request.

Under Section 5 of the Apache License 2.0, any contribution you intentionally submit for
inclusion is licensed under the Apache License 2.0, unless you explicitly state otherwise.
By submitting a contribution you certify the
[Developer Certificate of Origin 1.1](https://developercertificate.org/); please sign
off your commits with `git commit -s`.
