<div align="center">

# scoreflow

### Test diffusion against the exact answer.

**Score-based diffusion models via SDEs, built from first principles and verified against an analytic oracle.**

[![CI](https://github.com/BAAAAR19/scoreflow/actions/workflows/ci.yml/badge.svg)](https://github.com/BAAAAR19/scoreflow/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from_scratch-EE4C2C?logo=pytorch&logoColor=white)
![Types](https://img.shields.io/badge/mypy-strict-2a6db0)
[![REUSE](https://img.shields.io/badge/REUSE-3.3_compliant-23a67a)](https://reuse.software)
[![License](https://img.shields.io/badge/code-Apache--2.0-23a67a)](LICENSE)
[![Docs license](https://img.shields.io/badge/docs-CC_BY_4.0-6e7681)](LICENSES/CC-BY-4.0.txt)

[Quick start](#quick-start) · [Headline results](#headline-results) · [Report](docs/report.md) · [Theory](docs/theory.md)

</div>

Most diffusion-model code is judged by looking at samples. This repository judges it
against closed-form ground truth instead. Gaussian mixtures stay Gaussian mixtures
under every linear SDE, so the diffused density, its score and its moments are known
exactly at all times. That turns a diffusion model into something you can unit-test,
and it lets the experiments separate the three error sources that usually blur
together:

| error source | how it is isolated |
|---|---|
| **time discretisation** | run the samplers with the *exact* score |
| **score estimation** | compare the learned score with the exact one at every $t$ |
| **prior mismatch** | substitute the exact $\log p_T$ for the Gaussian prior |

Everything here is written from scratch in PyTorch: the SDEs, the score network, the
DSM objectives, an adaptive Runge-Kutta solver with PI step control, the reverse-SDE and
probability-flow samplers, exact and Hutchinson likelihoods, and the kernel two-sample
tests.

<p align="center"><img src="docs/figures/exp1_discretization.png" width="90%" alt="Convergence of ODE and SDE samplers with the exact score. On smooth modes RK4 and Dormand-Prince are most efficient; on sharp, stiff modes explicit Runge-Kutta is unstable at low cost and DPM-Solver++(2M) is most efficient. Euler-Maruyama has weak order 1."></p>

## How it works

```mermaid
flowchart LR
    A[Gaussian mixture data] --> B[Linear SDE]
    B --> C[Exact density and score]
    B --> D[Learned score network]
    C --> E[ODE and SDE samplers]
    D --> E
    C --> F[Error against ground truth]
    E --> F
```

## Headline results

| claim | measured | where |
|---|---|---|
| PF-ODE likelihood equals the analytic density, given the exact score | max error **6.7 × 10⁻¹¹ nats** at tol 10⁻¹⁰ | Exp. 2 |
| Integrators converge at their theoretical orders *on the diffusion ODE* | Euler **1.00**, Heun **1.97**, RK4 **3.76** (still rising), DDIM **1.00**, DPM-Solver++(2M) **1.98**; EM weak order **1.09** | Exp. 1 |
| On smooth data, classical high order wins | Dormand-Prince and RK4 ~45 NFE for 10⁻³ error; DDIM ~2.8× worse than Euler | Exp. 1 |
| On sharp-mode (stiff) data, the exponential integrator wins | DPM-Solver++(2M) ~**32 NFE** for 10⁻³ (Dormand-Prince ~90, RK4 ~220); RK4 and Heun unstable at 16 NFE | Exp. 1 |
| Rademacher probes beat Gaussian probes for trace estimation | lower variance at every $d\in\{2,\dots,64\}$; bias within noise | Exp. 2 |
| Likelihood weighting + importance sampling fixes the small-$t$ score | **~17× lower** score error at $t=10^{-3}$ | Exp. 3 |
| ...but does not lower the PF-ODE KL at a fixed budget | an honest negative result, explained in the report | Exp. 3 |
| With learned scores, the SDE sampler is more robust than the ODE | 1.5-2.5× fewer tail outliers | Exp. 3 |
| A 64-d diffusion model beats classical density estimators on held-out digits | **2.33** bits/dim vs GMM 2.69, Gaussian 2.94 | Exp. 4 |
| ...but only after validation-based early stopping; the first run memorised | train 1.01 / test 2.86 bits/dim, caught by a nearest-neighbour test | Exp. 4 |

Full write-up: **[docs/report.md](docs/report.md)**. Every derivation: **[docs/theory.md](docs/theory.md)**.

## Skills this project exercises

| area | what is implemented and verified |
|---|---|
| **Applied mathematics** | Itô SDEs and their transition kernels, Anderson's time reversal, the Fokker-Planck equation (checked numerically), the instantaneous change of variables |
| **Numerical analysis** | Euler/Heun/RK4, embedded Dormand-Prince 5(4) with FSAL, Hairer's initial step and a PI controller; order conditions checked in exact rational arithmetic; exponential integrators (DDIM, DPM-Solver++(2M)) on log-SNR grids, and a stiffness analysis showing where explicit RK fails |
| **Statistics** | unbiased MMD² U-statistic and a finite-sample-valid permutation test (type-I error and power tested), Hutchinson estimator variance theory, unbiased KL estimation, χ² goodness of fit, stratified and importance sampling |
| **Machine learning** | train/validation/test protocol with early stopping and a memorisation test, denoising score matching (Vincent's equivalence verified to 3%), maximum-likelihood weighting, noise parameterisation, input preconditioning, FiLM residual MLPs, Fourier time features, EMA, warm-up and cosine schedule |
| **Engineering** | typed (`mypy --strict`), 145 tests including property-based tests (Hypothesis) at 97% branch coverage (CI floor 95%), deterministic training, CPU/CUDA/MPS device-agnostic, CI matrix with wheel build and clean-install check, pre-commit, REUSE-compliant licensing |

## Install

```bash
git clone https://github.com/BAAAAR19/scoreflow && cd scoreflow
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments]"
make check            # ruff + mypy --strict + reuse lint + pytest
```

## Quick start

```python
import torch
from scoreflow import (
    VPSDE,
    GaussianMixture,
    DiffusedGMM,
    ResidualMLP,
    ScoreModel,
    TrainConfig,
    train,
    probability_flow,
    dpm_solver,
    log_likelihood,
    mmd_permutation_test,
)

sde = VPSDE()
data = GaussianMixture.ring()  # 8 modes on a circle
oracle = DiffusedGMM(data, sde)  # exact score / density at any t

# 1) train a score model by denoising score matching
model = ScoreModel(ResidualMLP(2, width=128, depth=3), sde, sigma_data=2.9)
cfg = TrainConfig(steps=8000, weighting="likelihood", importance_sampling=True)
data32 = data.to(torch.float32)
ema = train(model, lambda n, g: data32.sample(n, generator=g), cfg).ema_model

# 2) sample with the adaptive probability-flow ODE...
x, stats = probability_flow(sde, ema, sde.prior_sample((2000, 2)))
print("score evaluations:", stats.nfe)
# ...or with a 20-step exponential integrator (DPM-Solver++(2M), 20 score evaluations)
x_fast, _ = dpm_solver(sde, ema, sde.prior_sample((2000, 2)), 20)

# 3) evaluate: exact model likelihood and a two-sample test against the truth
eps = 1e-3
ref = oracle.at(eps).sample(2000).float()
print(
    "KL(p || p_theta) ≈",
    (oracle.at(eps).log_prob(ref.double()) - log_likelihood(sde, ema, ref).log_prob.double()).mean().item(),
)
print("MMD p-value:", mmd_permutation_test(x, ref).p_value)
```

## What is in the library

| module | contents |
|---|---|
| [`sde.py`](src/scoreflow/sde.py) | `VPSDE`, `SubVPSDE`, `VESDE`: closed-form $m(t)$, $s(t)$, reverse and probability-flow drifts |
| [`gmm.py`](src/scoreflow/gmm.py) | `GaussianMixture`, `DiffusedGMM`: the analytic oracle (Cholesky-stable, batched over per-sample $t$) |
| [`ode.py`](src/scoreflow/ode.py) | `fixed_step` (Euler/Heun/RK4), `dopri5` (adaptive 5(4), PI control) |
| [`samplers.py`](src/scoreflow/samplers.py) | Euler-Maruyama, predictor-corrector (Langevin), probability flow, DDIM / DPM-Solver++(2M) exponential integrators, Tweedie denoising |
| [`likelihood.py`](src/scoreflow/likelihood.py) | PF-ODE log-likelihood with exact or Hutchinson divergence; bits/dim |
| [`losses.py`](src/scoreflow/losses.py) | DSM with `sigma2`/`likelihood` weighting, stratified and importance-sampled $t$ |
| [`nets.py`](src/scoreflow/nets.py) | Fourier time embedding, FiLM residual MLP, noise-prediction `ScoreModel` |
| [`metrics.py`](src/scoreflow/metrics.py) | unbiased MMD², permutation test, energy distance, sliced $W_2$ |
| [`train.py`](src/scoreflow/train.py) | AdamW, warm-up + cosine schedule, gradient clipping, EMA, seeding |

## How correctness is established

The test suite ([`tests/`](tests)) checks mathematics, not just shapes:

* closed-form marginals against the **moment ODEs**, solved by the library's own integrator;
* the oracle against the **Fokker-Planck equation** (finite differences in $t$, autograd in $x$);
* the Dormand-Prince tableau against the **Runge-Kutta order conditions** (exact fractions);
* empirical **convergence orders** of every integrator, and the $\text{tol}^{-1/5}$ cost law;
* the log-SNR identity $\lambda'=-g^2/2s^2$, and the **one-step exactness** of DDIM/DPM-Solver for point-mass data;
* the **DSM = ESM + const** identity by Monte Carlo with common random numbers;
* **exact likelihoods** for VP, sub-VP and VE SDEs to $10^{-5}$ nats, and unbiasedness of Hutchinson;
* the closed-form **Hutchinson variances** $2\|J\|_F^2$ and $2(\|J\|_F^2-\sum J_{ii}^2)$;
* MMD permutation-test **type-I error control** over 300 null trials, and its power;
* samplers reproducing $p_\varepsilon$ (MMD test), **PF-ODE bijectivity**, and Tweedie's formula against the conjugate posterior;
* end-to-end: a trained network reaches **<5% relative Fisher divergence** from the true score.

## Reproducing the experiments

```bash
make reproduce   # all four experiments, ~35 min on a laptop CPU
make figures     # re-draw figures from results/*.json only
```

| script | what it measures | runtime (M1 CPU) |
|---|---|---|
| [`exp1_discretization.py`](experiments/exp1_discretization.py) | strong/weak error vs. compute with the exact score; smooth and stiff regimes; six integrators | ~7 min |
| [`exp2_likelihood.py`](experiments/exp2_likelihood.py) | likelihood exactness; Hutchinson bias and variance vs. $d$ | ~1 min |
| [`exp3_learned_2d.py`](experiments/exp3_learned_2d.py) | learned vs. exact score; KL, MMD, outliers, mode χ² (3 seeds) | ~10 min |
| [`exp4_digits.py`](experiments/exp4_digits.py) | 64-d digits: fit/val/test protocol, early stopping, bits/dim against Gaussian and GMM baselines, memorisation check | ~15 min |

Raw results, with environment metadata, are in [`results/`](results).

## Citing

If this code helps your work, please cite it with the metadata in [`CITATION.cff`](CITATION.cff)
(GitHub's "Cite this repository" button generates BibTeX).

## License

* **Code** (`src/`, `tests/`, `experiments/`, build files): [Apache License 2.0](LICENSE).
  This is a permissive license with an explicit patent grant. See also [`NOTICE`](NOTICE).
* **Documentation, figures and results** (`README.md`, `docs/`, `results/`):
  [Creative Commons Attribution 4.0](LICENSES/CC-BY-4.0.txt).
* **Trivial configuration files**: [CC0 1.0](LICENSES/CC0-1.0.txt).

The repository follows the [REUSE Specification 3.3](https://reuse.software). Every file's
copyright and license is machine-readable, through an SPDX header or [`REUSE.toml`](REUSE.toml),
and `reuse lint` runs in CI. The UCI digits dataset used in Experiment 4 ships with
scikit-learn and is not redistributed here. See [`NOTICE`](NOTICE).

Copyright © 2026 Aymen Abderrahim Benamour.
