# Experimental report

All numbers below are produced by the scripts in [`experiments/`](../experiments) and
stored as JSON in [`results/`](../results), with library versions and dates recorded.
Figures are re-drawn from those files with `make figures` (CI does this on every push).
Runs used one Apple M1 CPU (8 GB). No GPU is needed, and the whole suite takes about 35
minutes.

Derivations for every quantity are in [`theory.md`](theory.md).

---

## Experiment 1: discretisation error, isolated

**Question.** How does sampler error scale with compute when score error is exactly zero,
and which integrator should be used when?

**Setup.** 8-mode ring mixture, VP-SDE, $\varepsilon=10^{-3}$, exact score from the oracle.
Starting points are drawn from the *exact* $p_T$, so prior mismatch is also zero.
(a, b) Probability-flow ODE: mean pathwise error against a reference solved at tolerance
$10^{-11}$ (2,048 trajectories), at equal budgets of score evaluations (NFE). The ring is run
twice: with smooth modes (std 0.35) and with sharp modes (std 0.02). Sharp modes make the
ODE **stiff** near $t=0$: the largest decay rate inside a component,
$\kappa=\max_t f+g^2/(2(m^2c^2+s^2))$, rises from **3.9** to **118** (derivation in
[theory §6](theory.md#6-numerical-integration)). (c) Euler-Maruyama: weak error in
$\mathbb E\|x\|^2$ against the closed-form moment, with 400,000 paths.

![Experiment 1](figures/exp1_discretization.png)

| integrator | NFE / step | fitted order, smooth | fitted order, stiff | theory | NFE for $10^{-3}$, smooth | NFE for $10^{-3}$, stiff |
|---|---|---|---|---|---|---|
| Euler | 1 | **1.00** | 1.07 | 1 | ≈ 1,000 | ≈ 400 |
| Heun | 2 | **1.97** | 2.08 | 2 | ≈ 180 | ≈ 340 |
| RK4 | 4 | **3.76** | 3.27 | 4 | ≈ 45 | ≈ 220 |
| Dormand-Prince 5(4), adaptive | 6 | - | - | 5 | ≈ 45 | ≈ 90 |
| DDIM (exponential, order 1) | 1 | **1.00** | 1.01 | 1 | > 1,024 | ≈ 200 |
| DPM-Solver++(2M), log-SNR grid | 1 | **1.98** | 1.94 | 2 | ≈ 130 | **≈ 32** |

Orders are least-squares slopes over the four finest budgets (128-1,024 NFE). RK4's
local rate is still rising there (error ratios 11.6, 13.9, 15.3 per halving, tending to 16).
The stiff RK fits are pre-asymptotic for the same reason. NFE-to-accuracy values are
log-log interpolated between measured budgets.

**Findings.**
* Every integrator converges at its theoretical rate on the actual diffusion ODE. This
  validates the integrators and shows the PF-ODE is smooth enough for high-order methods.
* **Smooth problem:** classical high order wins. RK4 and adaptive Dormand-Prince dominate
  below $10^{-3}$, and the exponential integrators buy nothing: DDIM is about 2.8× *less*
  accurate than Euler at equal NFE, and DPM-Solver++(2M) beats Heun by only about 2×.
* **Stiff problem:** the ranking flips. At 16 NFE, Heun and RK4 are outside their stability
  regions (errors 2.0 and 3.2, i.e. useless samples) while DPM-Solver++(2M) is already at
  $4.5\times10^{-3}$. It reaches $10^{-3}$ with about **3× fewer** score evaluations than
  adaptive Dormand-Prince and **7× fewer** than RK4. In the data-prediction form the stiff
  linear part is integrated exactly, so stability no longer limits the step size.
  Dormand-Prince stays robust because its controller detects the instability and shrinks
  the step, at the price of cost.
* This is consistent with exponential integrators being the default in practical diffusion
  sampling: image distributions concentrate near low-dimensional sets, which resembles the
  sharp-mode regime of panel (b) far more than the smooth regime of panel (a).
* Euler-Maruyama needs about 500 steps to bring the second-moment bias down to the
  Monte Carlo noise floor of 400k samples (dashed line); its weak order is **1.09**. The
  deterministic samplers are far more compute-efficient *when the score is exact*.
  Experiment 3 shows this is not the whole story once the score is learned.

## Experiment 2: exact likelihoods and trace estimation

**(a) Exactness.** Given the oracle score and the exact $\log p_T$, the PF-ODE
log-likelihood of 256 points matches the analytic $\log p_\varepsilon$ with
**max error $6.7\times10^{-11}$ nats** (VP), $1.0\times10^{-10}$ (sub-VP) and
$2.2\times10^{-10}$ (VE) at tolerance $10^{-10}$. The error falls in step with the
tolerance over eight decades.

**(b) Hutchinson.** Random 4-component mixtures in $d=2\dots64$ (64 points × 16 probes each):

![Experiment 2](figures/exp2_likelihood.png)

| d | bias, Rademacher (± s.e.) | bias, Gaussian (± s.e.) | std/point, Rademacher | std/point, Gaussian |
|---|---|---|---|---|
| 2 | 0.03 ± 0.03 | -0.01 ± 0.06 | 1.01 nats | 1.56 nats |
| 8 | 0.09 ± 0.07 | -0.03 ± 0.09 | 2.22 | 2.70 |
| 32 | -0.11 ± 0.14 | 0.36 ± 0.15 | 4.33 | 4.75 |
| 64 | -0.04 ± 0.20 | -0.10 ± 0.21 | 6.30 (0.14 bits/dim) | 6.68 (0.15 bits/dim) |

**Findings.** Bias is consistent with zero: 11 of 12 cells lie within 2 s.e. and the
remaining one at 2.4 s.e., which is expected across 12 comparisons. Rademacher probes
have lower variance in every dimension, as the variance formula predicts, and the gap is
largest in low $d$ where the diagonal of the Jacobian dominates. The per-point standard
deviation grows only like $\sqrt d$, so the *per-dimension* noise shrinks with $d$. A
single probe is therefore enough for dataset-level bits/dim in Experiment 4.

## Experiment 3: learned scores against the oracle

**Setup.** Residual MLP (3 FiLM blocks, width 128, 8,000 steps, batch 512, EMA 0.999)
trained by DSM on the ring and anisotropic mixtures with two objectives:
`sigma2` ($\lambda=s^2$) and `likelihood+IS` ($\lambda=g^2$ with importance-sampled $t$).
Three seeds each. Evaluation uses 2,000 points; the KL estimate uses exact densities.

![Score error](figures/exp3_score_error.png)
![Samples](figures/exp3_samples.png)

| dataset | objective | KL($p_\varepsilon\|p_\theta$) nats | rel. Fisher @ $t=10^{-3}$ | rel. Fisher @ $t=0.1$ | outlier rate PF-ODE | outlier rate EM-1000 |
|---|---|---|---|---|---|---|
| ring | sigma2 | **0.013 ± 0.002** | 3.27 ± 0.31 | 0.005 | 0.73% | 0.47% |
| ring | likelihood+IS | 0.025 ± 0.007 | **0.20 ± 0.02** | 0.006 | 0.85% | **0.35%** |
| anisotropic | sigma2 | **0.007 ± 0.002** | 2.95 ± 0.80 | 0.002 | 0.45% | 0.22% |
| anisotropic | likelihood+IS | 0.012 ± 0.003 | **0.17 ± 0.06** | 0.003 | 0.43% | **0.20%** |

(mean ± std over 3 seeds; a perfect model has outlier rate 0.10%)

**Findings.**
1. **Likelihood weighting with importance sampling cuts the score error near $t=0$ by
   about 17×.** This is where the $\sigma^2$-weighted loss spends almost no effort,
   because its $\epsilon$-space weight is 1 while the likelihood weight grows like $1/t$.
2. **That does *not* translate into a lower PF-ODE KL at this budget.** The `sigma2`
   models reach about half the KL. The likelihood bound controls the KL of the *SDE*
   model, not of the ODE model whose density we evaluate (Song et al., 2021, discuss
   this gap). Importance sampling also moves training mass away from intermediate $t$,
   where most of the transport happens. This is an honest negative result that the
   oracle makes measurable.
3. **Sampler choice matters once the score is learned.** With exact scores the PF-ODE
   was far more efficient (Experiment 1). With learned scores it produces 1.5-2.5× more
   tail outliers than Euler-Maruyama, and its sliced-$W_2$ occasionally jumps (in 3 of
   the 4 configurations one seed has $SW_2>2$; EM never exceeds 0.22). A deterministic flow carries score errors straight
   into the sample, while the SDE's noise injection and contraction partly correct them.
4. **MMD alone would have missed this.** No EM configuration and only 1 of 12 PF-ODE
   runs was rejected by the MMD permutation test at $\alpha=0.05$, even when $SW_2$
   exposed far outliers. Bounded kernels saturate, which is why the outlier rate and
   $SW_2$ are reported alongside MMD. Mode weights pass the $\chi^2$ test in 21 of 24
   cases.

## Experiment 4: a 64-dimensional density model of digits

**Data and protocol.** UCI optical digits (8×8, 17 grey levels), split once into
`fit` (1,222) / `val` (216) / `test` (359). **Every** model is fitted on `fit`, selected on
`val`, and scored once on `test`. That includes the classical baselines: the GMM's $K$ is
chosen on `val` like any other hyper-parameter. Likelihoods are uniformly dequantised,
so bits/dim are upper bounds on the discrete code length. Diffusion likelihoods use the
PF-ODE with one Rademacher probe per image. Experiment 2 shows its noise is about
0.14 bits/dim per image in 64-d, and it averages out over the test set.

![Digits](figures/exp4_digits.png)

| model | test bits/dim (± s.e.) |
|---|---|
| uniform over 17 levels | 4.087 |
| Gaussian, full covariance | 2.939 ± 0.014 |
| GMM, full covariance, $K=5$ (selected on `val`; K ∈ {1,2,5,10,20,40}) | 2.687 ± 0.019 |
| **diffusion, `sigma2`** (selected on `val`, step 9,000) | **2.329 ± 0.019** |
| diffusion, `likelihood+IS` (step 8,000) | 2.352 ± 0.019 |

**A failure, kept on record.** The first version of this experiment trained a larger
network (width 512, 4 blocks, no dropout) for a fixed 20,000 steps and evaluated only the
final weights. It reached **1.01 bits/dim on training data but 2.86 on test**, *worse*
than the GMM. The memorisation check flagged it: 46% of generated samples were closer to
a training image than 95% of real test images are (Mann-Whitney $p\approx10^{-61}$). With
1,222 training images an over-parameterised score network simply memorises the
empirical distribution; recall that the optimal score of an empirical distribution
reproduces the training points exactly. The raw numbers are kept in
[`results/exp4_digits_unregularised.json`](../results/exp4_digits_unregularised.json).

**The fix** is ordinary statistical hygiene, now built into the library:
`train(..., evaluate=...)` scores the EMA model on validation data every 1,000 steps,
using fixed dequantisation noise and probes so checkpoints are compared on identical
inputs, and returns the best checkpoint. Together with a smaller network
(width 256, 3 blocks), dropout 0.1 and weight decay, the validation curve becomes the
textbook U-shape in panel (b). Training bits/dim keep falling to 1.43 while validation
turns upward after about 9k steps, and early stopping picks the minimum.

**Findings.**
1. The selected diffusion model beats the best classical density estimator by
   **0.36 bits/dim** (13%), far outside the confidence intervals.
2. **Memorisation check, after the fix:** the median distance from a generated sample to
   its nearest training image is 18.3, versus 16.8 for real test images. Only **2.3%** of
   samples fall below the 5% quantile of test-to-train distances (5% would be expected
   under equality). Samples are, if anything, *further* from the training set than real
   held-out digits. That is consistent with mild over-smoothing, not copying. The
   distributions do differ (Mann-Whitney $p=4\times10^{-7}$), and the direction is the
   reassuring one.
3. `likelihood+IS` is not better than `sigma2` here either (2.35 vs 2.33, within about 1
   s.e.). It overfits earlier and needs 46% more score evaluations for the same
   likelihood computation (458 vs 314 NFE), because its sharper small-$t$ score makes the
   ODE stiffer.

## Reproducibility notes

* Seeds are fixed for data splits, initialisation, mini-batches, dequantisation,
  Hutchinson probes and permutations. `test_training_is_deterministic` checks bitwise
  reproducibility of training on CPU.
* The MMD statistics in Experiment 3 were recomputed after a code review found that the
  median-heuristic bandwidth was taken from a prefix of the pooled sample. For
  $n\ge2000$ that prefix contained only model samples. The fix (a random subsample of the
  pooled data) left all conclusions unchanged: the rejection counts are identical.
* Hardware: Apple M1 (8 GB), CPU only. Every library function also runs on CUDA and MPS
  tensors.
