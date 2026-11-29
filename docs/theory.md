# Theory

This document derives every formula the library implements and states the claim each
test or experiment verifies. Notation: $x\in\mathbb R^d$, $t\in[0,T]$ with $T=1$,
$W_t$ a standard Brownian motion, $p_t$ the marginal density of $x_t$, and
$\nabla\log p_t$ its *score*.

---

## 1. Linear forward SDEs and their transition kernels

All forward processes in [`sde.py`](../src/scoreflow/sde.py) have the form

```math
dx_t = f(t)\,x_t\,dt + g(t)\,dW_t .
```

**Closed form.** With the integrating factor $m(t)=\exp\int_0^t f(\tau)d\tau$, Itô's formula
applied to $x_t/m(t)$ gives $d(x_t/m(t)) = (g(t)/m(t))\,dW_t$, hence

```math
x_t = m(t)\,x_0 + m(t)\int_0^t \frac{g(\tau)}{m(\tau)}\,dW_\tau
\quad\Longrightarrow\quad
x_t\mid x_0 \sim \mathcal N\!\big(m(t)x_0,\; s(t)^2 I\big),\qquad
s(t)^2 = m(t)^2\!\int_0^t \frac{g(\tau)^2}{m(\tau)^2}d\tau .
```

Equivalently, $(m, s^2)$ solve the moment ODEs $m'=fm$ and $(s^2)'=2fs^2+g^2$ with
$m(0)=1$, $s(0)=0$. *Test:* `test_closed_form_marginals_solve_moment_odes` integrates these
ODEs with the library's own Dormand-Prince solver at tolerance $10^{-11}$ and compares.

| SDE | $f(t)$ | $g(t)^2$ | $m(t)$ | $s(t)^2$ |
|---|---|---|---|---|
| VP | $-\tfrac12\beta(t)$ | $\beta(t)$ | $e^{-B(t)/2}$ | $1-e^{-B(t)}$ |
| sub-VP | $-\tfrac12\beta(t)$ | $\beta(t)\,(1-e^{-2B(t)})$ | $e^{-B(t)/2}$ | $(1-e^{-B(t)})^2$ |
| VE | $0$ | $\tfrac{d}{dt}\sigma(t)^2$ | $1$ | $\sigma(t)^2-\sigma_{\min}^2$ |

with $\beta(t)=\beta_{\min}+t(\beta_{\max}-\beta_{\min})$, $B(t)=\int_0^t\beta$, and
$\sigma(t)=\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^t$. For sub-VP the variance integral is
$e^{-B}\int_0^t\beta(e^{B}-e^{-B})d\tau = e^{-B}\big[e^{B}+e^{-B}-2\big]=(1-e^{-B})^2$, which is
never larger than the VP variance. To stay accurate as $t\to0$, the code evaluates
$1-e^{-B}$ with `expm1`.

## 2. Time reversal and the probability-flow ODE

The marginals obey the Fokker-Planck equation

```math
\partial_t p_t = -\nabla\!\cdot\!\big(f x\,p_t\big) + \tfrac12 g^2\Delta p_t
             = -\nabla\!\cdot\!\Big(\big[f x - \tfrac12 g^2\nabla\log p_t\big]\,p_t\Big),
```

where the second form uses $\Delta p = \nabla\cdot(p\nabla\log p)$. Two processes share these marginals:

* the **reverse-time SDE** (Anderson, 1982), run from $t=T$ down to $0$:
  $dx = [f x - g^2\nabla\log p_t]\,dt + g\,d\bar W_t$;
* the deterministic **probability-flow ODE** (Song et al., 2021):
  $\dot x = F(x,t) := f x - \tfrac12 g^2 \nabla\log p_t(x)$. This is read straight off the continuity
  form above.

`LinearSDE.reverse_drift(..., prob_flow=...)` implements both. *Test:*
`test_fokker_planck_equation` checks that the oracle of Section 4 satisfies the log form

```math
\partial_t\log p_t = -d f - f\,x\cdot\nabla\log p_t + \tfrac12 g^2\big(\Delta\log p_t + \|\nabla\log p_t\|^2\big)
```

to $10^{-6}$. The time derivative uses a 4th-order finite difference and the spatial
terms use autograd. This single test ties the SDE coefficients, the oracle and the
divergence code together.

## 3. Denoising score matching

The explicit objective $\mathbb E_{p_t}\|s_\theta(x,t)-\nabla\log p_t(x)\|^2$ is intractable.
Expanding the square, its only $\theta$-dependent cross term is

```math
\mathbb E_{p_t}\!\big[s_\theta^\top\nabla\log p_t\big]
= \int s_\theta^\top\nabla p_t\,dx
= \iint s_\theta^\top \nabla_x p_{t|0}(x\mid x_0)\,p_0(x_0)\,dx_0\,dx
= \mathbb E_{p_0\,p_{t|0}}\!\big[s_\theta^\top\nabla\log p_{t|0}\big],
```

so explicit and denoising score matching differ by a constant (Vincent, 2011):

```math
J_{\rm DSM}(\theta)=\mathbb E_{t,x_0,z}\Big[\lambda(t)\,\big\|s_\theta(m x_0+s z,t)+z/s\big\|^2\Big]
= J_{\rm ESM}(\theta) + C .
```

**Noise parameterisation.** With $s_\theta = -\epsilon_\theta/s(t)$ this becomes
$\mathbb E[\lambda/s^2\,\|\epsilon_\theta - z\|^2]$, a unit-scale regression target for all $t$
(`ScoreModel`). Inputs are also preconditioned by $1/\sqrt{m^2\sigma_{\rm data}^2+s^2}$.

*Test:* `test_dsm_equals_explicit_score_matching_up_to_a_constant`. Write
$\epsilon_\theta=\epsilon^\star+\delta$, where $\epsilon^\star=-s\nabla\log p_t$ is exact. Then
$J_{\rm DSM}(\epsilon^\star+\delta)-J_{\rm DSM}(\epsilon^\star)=\mathbb E\|\delta\|^2$, confirmed by
Monte Carlo with common random numbers on 400k samples.

**Likelihood weighting.** For $\lambda(t)=g(t)^2$ (Song, Durkan, Murray & Ermon, 2021, Thm. 1),

```math
\mathrm{KL}\big(p_0\,\|\,p_\theta^{\rm SDE}\big)\;\le\;\tfrac12\int_0^T g(t)^2\,
\mathbb E_{p_t}\|s_\theta-\nabla\log p_t\|^2\,dt + \mathrm{KL}\big(p_T\,\|\,\pi\big),
```

so DSM with this weighting is a maximum-likelihood objective (up to $C$). In
$\epsilon$-space the weight is $g^2/s^2\sim 1/t$ as $t\to0$, which makes uniform-$t$ Monte
Carlo high-variance. **Importance sampling** draws $t\sim q(t)\propto g^2/s^2$ by inverse CDF on a
geometric grid and weights each term by $(g^2/s^2)/q = Z$, a constant. The estimator stays
unbiased (`test_importance_sampling_is_unbiased`) and the per-sample weights no longer vary.
Uniform times are drawn **stratified**, one per sub-interval, which is also unbiased and
has lower variance.

## 4. The Gaussian-mixture oracle

If $p_0=\sum_k\pi_k\mathcal N(\mu_k,\Sigma_k)$, then $x_t = m x_0 + s z$ is a sum of independent
Gaussians within each component, so

```math
p_t=\sum_k\pi_k\,\mathcal N\big(m\mu_k,\;C_k\big),\qquad C_k=m^2\Sigma_k+s^2I,
\qquad
\nabla\log p_t(x) = -\sum_k r_k(x)\,C_k^{-1}(x-m\mu_k),
```

where $r_k(x)\propto\pi_k\mathcal N(x;m\mu_k,C_k)$ are the posterior responsibilities.
[`gmm.py`](../src/scoreflow/gmm.py) evaluates this stably: Cholesky factors $C_k=L_kL_k^\top$,
triangular solves, `logsumexp`/`softmax` over components, all batched over per-sample times.
The oracle gives exact scores, densities and moments at every $t$, which lets the
experiments **separate the three error sources** of a diffusion model:

| error source | isolated by |
|---|---|
| time discretisation | sampling with the *exact* score (Exp. 1) |
| score estimation | comparing $s_\theta$ with $\nabla\log p_t$ (Exp. 3) |
| prior mismatch $p_T\ne\pi$ | substituting the exact $\log p_T$ (Exp. 2, tests) |

## 5. Exact likelihood and trace estimation

Along a trajectory of $\dot x=F(x,t)$ the instantaneous change of variables (Chen et al., 2018)
gives $\tfrac{d}{dt}\log p_t(x_t)=-\nabla\!\cdot F(x_t,t)$. Integrating from $\varepsilon$ to $T$:

```math
\log p_\varepsilon(x_\varepsilon)=\log p_T(x_T)+\int_\varepsilon^T\nabla\!\cdot F(x_t,t)\,dt .
```

[`likelihood.py`](../src/scoreflow/likelihood.py) solves the augmented ODE $[x,\ \int\nabla\cdot F]$
adaptively. Given the exact score and $\log p_T$, the result is exact up to solver tolerance.
Experiment 2 measures a $7\times10^{-11}$-nat error at tolerance $10^{-10}$.

**Hutchinson's estimator.** For a probe $v$ with $\mathbb E[vv^\top]=I$, the quantity
$v^\top Jv$ is unbiased for $\operatorname{tr}J$ and costs one vector-Jacobian product instead of
$d$. For symmetric $J$:

```math
\operatorname{Var}(v^\top J v)=
\begin{cases}
2\|J\|_F^2 & v\sim\mathcal N(0,I)\\[2pt]
2\big(\|J\|_F^2-\sum_i J_{ii}^2\big) & v\sim\text{Rademacher}
\end{cases}
```

*Derivation.* By symmetry, $v^\top Jv=\sum_i J_{ii}v_i^2+\sum_{i<j}2J_{ij}v_iv_j$. The
products $v_iv_j$ ($i<j$) are mean-zero, unit-variance and mutually uncorrelated for both
probe types, and uncorrelated with the $v_i^2$. Their total variance is
$\sum_{i<j}4J_{ij}^2=2\sum_{i\ne j}J_{ij}^2$. For Rademacher probes $v_i^2\equiv1$, so the
diagonal part is deterministic. For Gaussian probes $\operatorname{Var}(v_i^2)=2$, which adds
$2\sum_iJ_{ii}^2$. Rademacher probes are therefore
never worse. *Test:* `test_hutchinson_mean_and_variance` checks both variances to 3%.
Experiment 2(b) shows the ordering holds for the full likelihood in every dimension tested.
The probe is drawn once per trajectory, as in FFJORD, so the ODE right-hand side stays
smooth for the adaptive solver.

**Discrete data.** For integer pixels $k$ and $u\sim U[0,1)^D$, Jensen's inequality gives
$\log P(k)\ge\mathbb E_u\log p(k+u)$. The affine map to $[-1,1]$ contributes
$D\log(2/17)$, so reported bits/dim are **upper bounds** on the discrete code length
(Theis et al., 2016).

## 6. Numerical integration

**Fixed step.** Euler, Heun and RK4 have global orders 1, 2, 4.
`test_fixed_step_convergence_order` fits the slope of log-error against log-step on a
linear system with a `matrix_exp` reference. Experiment 1 recovers 1.00, 1.97 and 3.76 (the local rate still rising towards 4) on
the probability-flow ODE itself.

**Dormand-Prince 5(4).** This 7-stage embedded pair is FSAL: the last stage is the first
stage of the next step, so it costs 6 evaluations per step. The error estimate is
$h\sum_i(b_i-\hat b_i)k_i$. `test_dopri_tableau_order_conditions` verifies the row-sum
condition, the quadrature conditions up to order 5 (order 4 for the embedded weights) and a
non-quadrature order-4 condition in exact rational arithmetic. Step control:

* error norm: per-sample RMS of $e_i/(\text{atol}+\text{rtol}\max(|y_0|,|y_1|))$, then the
  **maximum over the batch**, so tolerance is a per-trajectory guarantee;
* initial step: Hairer-Nørsett-Wanner's heuristic (Sec. II.4);
* PI controller (Gustafsson, 1991): $h\leftarrow h\cdot0.9\,\mathrm{err}^{-(0.2-0.75\beta)}
  \,\mathrm{err}_{\rm prev}^{\beta}$ with $\beta=0.04$, limited to $[0.2,10]$, and no growth
  directly after a rejection.

Since $\text{steps}\propto\text{tol}^{-1/5}$ for a 5th-order method,
`test_dopri5_cost_scales_like_fifth_root_of_tolerance` checks that five decades of tolerance
cost roughly 10x more steps.

**Euler-Maruyama** has strong order $\tfrac12$ and weak order 1 for smooth coefficients.
Experiment 1(b) measures weak order 1.09 on $\mathbb E\|x\|^2$ against the closed-form moment,
with an explicit Monte Carlo noise floor.

**Exponential integrators (DDIM, DPM-Solver++).** Write $\alpha_t=m(t)$, $\sigma_t=s(t)$ and
$\lambda_t=\log(\alpha_t/\sigma_t)$, half the log-SNR. From the moment ODEs,
$\lambda'(t)=f-(s^2)'/(2s^2)=-g^2/(2s^2)<0$, so $\lambda$ is a valid (reversed) time variable.
With the data prediction $D(x,t)=(x+\sigma_t^2\nabla\log p_t(x))/\alpha_t$ (Tweedie's
posterior mean), the PF-ODE becomes

$$\frac{dx}{d\lambda}=\frac{\sigma'_\lambda}{\sigma_\lambda}\,x+\sigma_\lambda e^{\lambda}D(x,\lambda)
\quad\Longrightarrow\quad
x_t=\frac{\sigma_t}{\sigma_s}x_s+\sigma_t\int_{\lambda_s}^{\lambda_t}e^{\lambda}D(x_\lambda,\lambda)\,d\lambda$$

by variation of constants (Lu et al., 2022). The linear part is integrated **exactly**; only
$D$ is approximated. Freezing $D$ over the step gives, with $h=\lambda_t-\lambda_s$,

$$x_t=\frac{\sigma_t}{\sigma_s}x_s+\alpha_t\big(1-e^{-h}\big)D(x_s,s),$$

which is algebraically identical to deterministic DDIM (Song, Meng & Ermon, 2021). The
second-order multistep variant (DPM-Solver++(2M)) replaces $D(x_s,s)$ by the linear
extrapolation $(1+\tfrac{1}{2r})D_s-\tfrac{1}{2r}D_{\rm prev}$ with $r=h_{\rm prev}/h$. Both use
**one** score evaluation per step. The step sizes are chosen uniform in $\lambda$, which
`time_from_half_log_snr` inverts by bisection (monotonicity makes this globally convergent).

*Why this matters: stiffness.* Inside one mixture component of standard deviation $c$, the
PF-ODE field is linear with slope $\kappa(t)=f(t)+g(t)^2/\big(2(m^2c^2+s^2)\big)$. For sharp
modes $\kappa$ is large near $t=\varepsilon$ (Experiment 1: $\kappa_{\max}\approx 3.9$ for
$c=0.35$, but $\approx 118$ for $c=0.02$), and explicit Runge-Kutta methods are unstable
unless $h\kappa$ stays inside their stability region (about 2 for Heun, 2.8 for RK4). In
the $D$-parameterisation that stiff component sits in the exactly integrated linear term,
and $D\approx$ the component mean varies slowly, so the exponential integrator stays
accurate at step sizes where RK4 diverges.

*Tests:* $\lambda'=-g^2/(2s^2)$ by autograd; bisection inverts $\lambda$ to $10^{-12}$; for
point-mass data $D$ is constant, so **one step** of either order reproduces the exact flow
map; empirical orders 1 and 2 for all three SDEs; and stability where RK4 fails.

## 7. Statistical evaluation

**MMD.** For a characteristic kernel $k$, $\mathrm{MMD}^2(P,Q)=\mathbb E k(X,X')+\mathbb E k(Y,Y')
-2\mathbb E k(X,Y)$ is zero iff $P=Q$ (Gretton et al., 2012). The library uses the
unbiased U-statistic, which drops the $i=j$ terms, with an RBF kernel at the median-heuristic
bandwidth.

**Permutation test.** Under $H_0:P=Q$ the pooled sample is exchangeable, so the statistic
is equidistributed over relabelings. With $B$ random permutations the p-value
$\hat p=(1+\#\{T_\pi\ge T\})/(1+B)$ satisfies $\Pr(\hat p\le\alpha)\le\alpha$ **exactly**, for
any $n$. The implementation builds the pooled kernel matrix once. For indicator matrices
$A\in\{0,1\}^{B\times N}$, all within-group sums are $\operatorname{diag}(AKA^\top)$, so every
permutation is evaluated with two matrix products. *Tests:* type-I error at
$\alpha=0.05$ over 300 null trials, power against a covariance change, and the minimum
attainable p-value $1/(B+1)$.

**Limitation found in Experiment 3.** A bounded kernel saturates, so a handful of far
outliers barely moves MMD. We therefore also report an **outlier rate**: the fraction of
samples whose exact density lies below the 0.1% quantile of exact samples. A perfect
model scores 0.001.

**Other statistics.** Energy distance, which is MMD with the distance-induced kernel
(Székely & Rizzo, 2013). Sliced $W_2$: the 1-D optimal coupling is monotone, so each
projection's $W_2^2$ is the mean squared gap between sorted samples. *Test:* for a
translation $y=x+c$ the result must equal $\|c\|/\sqrt d$. A Pearson $\chi^2$ test compares
the mode counts of generated samples with the true mixture weights.
$\mathrm{KL}(p_\varepsilon\|p_\theta)$ is estimated without bias as
$\mathbb E_{x\sim p_\varepsilon}[\log p_\varepsilon(x)-\log p_\theta(x)]$, using the exact
density and the PF-ODE model likelihood.

## References

* Anderson, B. D. O. (1982). Reverse-time diffusion equation models. *Stochastic Processes and their Applications*, 12(3).
* Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). Neural ordinary differential equations. *NeurIPS*.
* Grathwohl, W., Chen, R. T. Q., Bettencourt, J., Sutskever, I., & Duvenaud, D. (2019). FFJORD. *ICLR*.
* Gretton, A., Borgwardt, K., Rasch, M., Schölkopf, B., & Smola, A. (2012). A kernel two-sample test. *JMLR*, 13.
* Gustafsson, K. (1991). Control theoretic techniques for stepsize selection in explicit Runge-Kutta methods. *ACM TOMS*, 17(4).
* Hairer, E., Nørsett, S. P., & Wanner, G. (1993). *Solving Ordinary Differential Equations I* (2nd ed.). Springer.
* Hochbruck, M., & Ostermann, A. (2010). Exponential integrators. *Acta Numerica*, 19.
* Hutchinson, M. F. (1990). A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines. *Comm. Statist. Simulation Comput.*, 19(2).
* Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. *NeurIPS*.
* Kloeden, P. E., & Platen, E. (1992). *Numerical Solution of Stochastic Differential Equations*. Springer.
* Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). DPM-Solver: A fast ODE solver for diffusion probabilistic model sampling in around 10 steps. *NeurIPS*.
* Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). DPM-Solver++: Fast solver for guided sampling of diffusion probabilistic models. arXiv:2211.01095.
* Song, J., Meng, C., & Ermon, S. (2021). Denoising diffusion implicit models. *ICLR*.
* Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). Score-based generative modeling through stochastic differential equations. *ICLR*.
* Song, Y., Durkan, C., Murray, I., & Ermon, S. (2021). Maximum likelihood training of score-based diffusion models. *NeurIPS*.
* Székely, G. J., & Rizzo, M. L. (2013). Energy statistics: A class of statistics based on distances. *J. Stat. Plann. Inference*, 143(8).
* Tancik, M., et al. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. *NeurIPS*.
* Theis, L., van den Oord, A., & Bethge, M. (2016). A note on the evaluation of generative models. *ICLR*.
* Vincent, P. (2011). A connection between score matching and denoising autoencoders. *Neural Computation*, 23(7).
