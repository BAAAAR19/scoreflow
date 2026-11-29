# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Experiment 3 - learned scores measured against the oracle on 2-D mixtures.

For two benchmark mixtures (8-mode ring, ill-conditioned anisotropic mixture) we train
score networks with DSM under two weightings and several seeds, then report:

* **Score error vs. time:** relative Fisher divergence
  ``E_{p_t}||s_theta - grad log p_t||^2 / E_{p_t}||grad log p_t||^2`` on a log-spaced grid.
* **KL(p_eps || p_theta):** ``E_{x ~ p_eps}[log p_eps(x) - log p_theta(x)]`` with the exact
  density and the PF-ODE model likelihood (exact divergence, d = 2). Unbiased, with s.e.
* **Sample quality:** MMD permutation test p-value and sliced-W2 for PF-ODE and EM samples.
* **Outlier rate:** fraction of samples in the exact density's lowest 0.1% tail. MMD with
  a bounded kernel is nearly blind to a handful of far-away samples; this metric is not.
* **Mode weights:** Pearson chi-square goodness-of-fit of the mode assignment of model
  samples against the true mixture weights.

Run:  python experiments/exp3_learned_2d.py   (about 10 minutes on a laptop CPU)
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import matplotlib.pyplot as plt
import torch
from _common import INK_2, MARKERS, RESULTS, SERIES, label_end, save_fig, save_json, setup_style
from scipy import stats as sps

from scoreflow import (
    VPSDE,
    DiffusedGMM,
    GaussianMixture,
    ResidualMLP,
    ScoreModel,
    TrainConfig,
    euler_maruyama,
    log_likelihood,
    mmd_permutation_test,
    probability_flow,
    sliced_wasserstein,
    train,
)

EPS = 1e-3
T_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 0.6, 1.0]
DATASETS = {"ring": GaussianMixture.ring, "anisotropic": GaussianMixture.anisotropic}
RUNS = {  # label -> (weighting, importance sampling)
    "sigma2": ("sigma2", False),
    "likelihood+IS": ("likelihood", True),
}


def fisher_curve(model: ScoreModel, oracle: DiffusedGMM, n: int, g: torch.Generator) -> list[float]:
    out = []
    for t in T_GRID:
        x = oracle.at(t).sample(n, generator=g).float()
        tt = torch.full((n,), t)
        with torch.no_grad():
            s_true = oracle(x.double(), tt.double()).float()
            num = (model(x, tt) - s_true).pow(2).sum(1).mean()
        out.append(float(num / s_true.pow(2).sum(1).mean()))
    return out


def mode_chi2(samples: torch.Tensor, gmm: GaussianMixture) -> dict[str, float]:
    """Assign each sample to its most responsible component and test the counts."""
    x = samples.double()
    lp = torch.stack(
        [
            torch.distributions.MultivariateNormal(gmm.means[k], gmm.covs[k]).log_prob(x) + gmm.weights[k].log()
            for k in range(gmm.n_modes)
        ],
        dim=1,
    )
    counts = torch.bincount(lp.argmax(1), minlength=gmm.n_modes).double()
    expected = gmm.weights * len(x)
    chi2, p = sps.chisquare(counts.numpy(), expected.numpy())
    return {"chi2": float(chi2), "p_value": float(p)}


def evaluate(model: ScoreModel, gmm: GaussianMixture, sde: VPSDE, n: int, seed: int) -> dict[str, Any]:
    g = torch.Generator().manual_seed(10_000 + seed)
    oracle = DiffusedGMM(gmm, sde)
    p_eps = oracle.at(EPS)
    res: dict[str, Any] = {"fisher": fisher_curve(model, oracle, 4000, g)}

    x_test = p_eps.sample(n, generator=g)
    ll = log_likelihood(sde, model, x_test.float(), eps=EPS, rtol=1e-5, atol=1e-5).log_prob.double()
    gap = p_eps.log_prob(x_test) - ll
    res["kl"] = float(gap.mean())
    res["kl_se"] = float(gap.std() / math.sqrt(n))
    res["model_nll"] = float(-ll.mean())
    res["true_nll"] = float(-p_eps.log_prob(x_test).mean())

    x_T = sde.prior_sample((n, 2), generator=g)
    ref = p_eps.sample(n, generator=g).float()
    # density threshold below which only 0.1% of exact samples fall (a perfect model scores 0.001)
    lp_threshold = p_eps.log_prob(p_eps.sample(200_000, generator=g)).quantile(0.001)
    for name, sample in (
        ("pf_ode", probability_flow(sde, model, x_T, rtol=1e-5, atol=1e-5, eps=EPS)[0]),
        ("em_1000", euler_maruyama(sde, model, x_T, 1000, eps=EPS, generator=g)),
    ):
        mmd = mmd_permutation_test(sample, ref, n_permutations=500, generator=g)
        res[name] = {
            "mmd2": mmd.statistic,
            "mmd_p_value": mmd.p_value,
            "sliced_w2": sliced_wasserstein(sample, ref, generator=g),
            "modes": mode_chi2(sample, gmm),
            "outlier_rate": float((p_eps.log_prob(sample.double()) < lp_threshold).double().mean()),
        }
        if seed == 0:
            res[name]["samples"] = sample[:2000].tolist()
    # finite-sample floor: two independent exact samples
    ref2 = p_eps.sample(n, generator=g).float()
    res["sliced_w2_floor"] = sliced_wasserstein(ref2, ref, generator=g)
    return res


def run(steps: int, seeds: int, n_eval: int) -> dict[str, Any]:
    sde = VPSDE()
    out: dict[str, Any] = {"steps": steps, "seeds": seeds, "t_grid": T_GRID, "results": {}}
    for ds_name, make in DATASETS.items():
        gmm = make().to(torch.float32)
        sigma_data = float(gmm.second_moment().trace().div(2).sqrt())
        out["results"][ds_name] = {}
        for label, (weighting, is_) in RUNS.items():
            runs = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                model = ScoreModel(ResidualMLP(2, width=128, depth=3, t_dim=64), sde, sigma_data=sigma_data)
                cfg = TrainConfig(
                    steps=steps,
                    batch_size=512,
                    lr=2e-3,
                    weighting=weighting,  # type: ignore[arg-type]
                    importance_sampling=is_,
                    seed=seed,
                    log_every=max(1, steps // 4),
                )
                tr = train(model, lambda n, g, gmm=gmm: gmm.sample(n, generator=g), cfg, log=None)
                ev = evaluate(tr.ema_model, gmm.to(torch.float64), sde, n_eval, seed)
                ev["train_seconds"] = tr.seconds
                ev["loss_curve"] = tr.losses
                runs.append(ev)
                print(
                    f"{ds_name:12s} {label:14s} seed {seed}: KL {ev['kl']:.4f}±{ev['kl_se']:.4f}  "
                    f"MMD p {ev['pf_ode']['mmd_p_value']:.3f}  SW2 {ev['pf_ode']['sliced_w2']:.3f}  "
                    f"({tr.seconds:.0f}s)",
                    flush=True,
                )
            out["results"][ds_name][label] = runs
    return out


def plot(res: dict[str, Any]) -> None:
    setup_style()
    t_grid = res["t_grid"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, (ds_name, by_run) in zip(axes, res["results"].items(), strict=True):
        for i, (label, runs) in enumerate(by_run.items()):
            curves = torch.tensor([r["fisher"] for r in runs])
            mean = curves.mean(0)
            ax.loglog(t_grid, mean, color=SERIES[i], marker=MARKERS[i], label=label)
            if len(runs) > 1:
                ax.fill_between(t_grid, curves.min(0).values, curves.max(0).values, color=SERIES[i], alpha=0.15, lw=0)
            label_end(ax, t_grid[-1], float(mean[-1]), label)
        ax.set_title(f"Score error over diffusion time - {ds_name}")
        ax.set_xlabel("diffusion time t")
    axes[0].set_ylabel("relative Fisher divergence")
    axes[0].legend(loc="lower left")
    save_fig(fig, "exp3_score_error")

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.8))
    for row, ds_name in enumerate(res["results"]):
        gmm = DATASETS[ds_name]()
        p_eps = DiffusedGMM(gmm, VPSDE()).at(EPS)
        lim = 6.0
        grid = torch.linspace(-lim, lim, 300, dtype=torch.float64)
        xx, yy = torch.meshgrid(grid, grid, indexing="xy")
        dens = p_eps.log_prob(torch.stack([xx.flatten(), yy.flatten()], 1)).exp().reshape(300, 300)
        panels = [
            ("Exact density", None),
            ("PF-ODE  ·  likelihood+IS", res["results"][ds_name]["likelihood+IS"][0]["pf_ode"]["samples"]),
            ("Euler-Maruyama  ·  sigma2", res["results"][ds_name]["sigma2"][0]["em_1000"]["samples"]),
        ]
        for col, (title, samples) in enumerate(panels):
            ax = axes[row, col]
            ax.contourf(xx, yy, dens, levels=12, cmap=plt.matplotlib.colors.ListedColormap(["#fcfcfb", *SEQ]))
            if samples is not None:
                s = torch.tensor(samples)
                ax.scatter(s[:, 0], s[:, 1], s=2.5, color=SERIES[1], alpha=0.55, lw=0)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=10)
            if col == 0:
                ax.set_ylabel(ds_name, fontsize=10, color=INK_2)
    fig.text(
        0.5, 0.02, "Orange: 2,000 model samples (seed 0).  Blue: exact density.", color=INK_2, fontsize=8.5, ha="center"
    )
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    save_fig(fig, "exp3_samples")


SEQ = [
    "#e8f1fd",
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n-eval", type=int, default=2000)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        plot(json.loads((RESULTS / "exp3_learned_2d.json").read_text()))
        return
    res = run(args.steps, args.seeds, args.n_eval)
    print("wrote", save_json("exp3_learned_2d", res))
    plot(res)


if __name__ == "__main__":
    main()
