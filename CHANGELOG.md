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
- Exact and Hutchinson (Rademacher/Gaussian) probability-flow likelihoods; bits/dim.
- Denoising score matching with σ²- and likelihood-weighting, stratified and importance-sampled time.
- Unbiased MMD² with a finite-sample-valid permutation test, energy distance, sliced W₂.
- Four reproducible experiments and a full theory write-up.
