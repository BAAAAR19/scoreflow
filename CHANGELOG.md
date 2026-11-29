# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-29

### Added
- Linear SDEs (VP, sub-VP, VE) with closed-form transition kernels.
- Analytic Gaussian-mixture oracle: exact diffused densities, scores and moments.
- Fixed-step Euler/Heun/RK4 and adaptive Dormand-Prince 5(4) with PI step control.
- Euler-Maruyama, predictor-corrector and probability-flow samplers; Tweedie denoising.
- Exponential integrators for the probability-flow ODE (`dpm_solver`: DDIM at order 1,
  DPM-Solver++(2M) at order 2) on log-SNR-uniform grids, with `LinearSDE.half_log_snr` and
  its bisection inverse. Experiment 1 adds a stiff regime where they beat explicit RK.
- Exact and Hutchinson (Rademacher/Gaussian) probability-flow likelihoods; bits/dim.
- Denoising score matching with σ²- and likelihood-weighting, stratified and importance-sampled time.
- Unbiased MMD² with a finite-sample-valid permutation test, energy distance, sliced W₂.
- Four reproducible experiments and a full theory write-up.
- Validation-based early stopping (`train(..., evaluate=...)`) and dropout in `ResidualMLP`.
- Device-agnostic random draws: every function runs on CPU, CUDA and Apple MPS tensors.
- CI builds the sdist and wheel (`twine check --strict`), installs the wheel in a clean
  environment, and re-draws every figure from `results/`; pre-commit and Dependabot configs.

### Fixed (found in code review, before release)
- MMD median-heuristic bandwidth was computed from a prefix of the pooled sample (all `x`
  for n ≥ 2000), which made the permutation test's kernel depend on group labels.
- Permutation statistics are now accumulated in float64; the bandwidth is floored for collapsed samples.
