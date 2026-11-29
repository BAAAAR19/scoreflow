# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Experiment 4 - a 64-dimensional density model of handwritten digits, with model selection.

Data: the UCI optical digits bundled with scikit-learn (1,797 8x8 images, 17 grey levels).
Protocol (identical for every model):

* fixed split into ``fit`` (68%) / ``val`` (12%) / ``test`` (20%);
* every model is fitted on ``fit`` only, hyper-parameters / checkpoints are selected on
  ``val`` only, and the numbers reported are on ``test``, which is touched exactly once.

Pixels are uniformly dequantised and mapped to ``[-1, 1]``; bits/dim are therefore upper
bounds on the discrete code length (Theis et al., 2016).

Models: uniform (``log2 17``), full-covariance Gaussian, full-covariance GMM (K selected on
``val``), and scoreflow VP-SDE score models trained with the ``sigma2`` and
``likelihood+IS`` objectives, with dropout and early stopping on validation bits/dim.

A first run without regularisation or early stopping (width 512, 20k steps) reached
1.01 bits/dim on training data but 2.86 on test - worse than the GMM - and produced
near-copies of training images. That failure is reported in docs/report.md; this script is
the corrected protocol.

Memorisation check: the distance from each generated sample to its nearest ``fit`` image,
compared with the same distance for held-out ``test`` images.

Run:  python experiments/exp4_digits.py   (about 15 minutes on a laptop CPU)
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from _common import INK, INK_2, MARKERS, RESULTS, SERIES, label_end, save_fig, save_json, setup_style
from scipy import stats as sps
from sklearn.mixture import GaussianMixture as SkGMM

from scoreflow import VPSDE, ResidualMLP, ScoreModel, TrainConfig, bits_per_dim, log_likelihood, probability_flow, train
from scoreflow.datasets import DIGIT_LEVELS, dequantize, digits_log_jacobian, load_digits, to_levels

D = 64
LIK_EPS = 1e-5
LOG_JAC = digits_log_jacobian(D)


def bpd_summary(lp: torch.Tensor) -> dict[str, float]:
    b = bits_per_dim(lp.double(), D, log_jacobian=LOG_JAC)
    return {"bpd": float(b.mean()), "se": float(b.std() / math.sqrt(len(b)))}


def splits(seed: int) -> dict[str, torch.Tensor]:
    data = load_digits(test_fraction=0.2, seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    perm = torch.randperm(len(data.train), generator=g)
    n_val = round(0.15 * len(data.train))
    return {"fit": data.train[perm[n_val:]], "val": data.train[perm[:n_val]], "test": data.test}


def baselines(sp: dict[str, torch.Tensor], seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {"uniform": {"bpd": math.log2(DIGIT_LEVELS), "se": 0.0}}
    g = torch.Generator().manual_seed(seed)
    fit, val, test = (dequantize(sp[k], generator=g).double().numpy() for k in ("fit", "val", "test"))

    mu, cov = fit.mean(0), np.cov(fit, rowvar=False) + 1e-6 * np.eye(D)
    out["gaussian"] = bpd_summary(torch.as_tensor(sps.multivariate_normal(mu, cov).logpdf(test)))

    val_bpd, models = {}, {}
    for k in (1, 2, 5, 10, 20, 40):
        m = SkGMM(k, covariance_type="full", reg_covar=1e-3, random_state=seed, n_init=2).fit(fit)
        val_bpd[k] = bpd_summary(torch.as_tensor(m.score_samples(val)))["bpd"]
        models[k] = m
    best_k = min(val_bpd, key=lambda k: val_bpd[k])
    out["gmm"] = {**bpd_summary(torch.as_tensor(models[best_k].score_samples(test))), "k": best_k, "val_bpd": val_bpd}
    return out


def nearest_distance(queries: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return torch.cdist(queries, reference).min(dim=1).values


def run(steps: int, eval_every: int, n_samples: int, seed: int) -> dict[str, Any]:
    sp = splits(seed)
    sde = VPSDE()
    sigma_data = float(dequantize(sp["fit"], generator=torch.Generator().manual_seed(seed)).std())
    out: dict[str, Any] = {"steps": steps, "sizes": {k: len(v) for k, v in sp.items()}}
    out["baselines"] = baselines(sp, seed)
    print("baselines", {k: round(v["bpd"], 3) for k, v in out["baselines"].items()}, flush=True)

    # Fixed dequantisation noise and probes: every checkpoint is scored on identical inputs,
    # so differences between checkpoints are not Monte-Carlo noise (common random numbers).
    g_eval = torch.Generator().manual_seed(seed + 7)
    x_val = dequantize(sp["val"], generator=g_eval)
    x_fit_sub = dequantize(sp["fit"][: len(sp["val"])], generator=g_eval)

    def val_bpd(m: ScoreModel, x: torch.Tensor = x_val) -> float:
        ll = log_likelihood(
            sde, m, x, eps=LIK_EPS, estimator="rademacher", rtol=1e-4, atol=1e-4,
            generator=torch.Generator().manual_seed(seed + 8),
        )  # fmt: skip
        return bpd_summary(ll.log_prob)["bpd"]

    def batch(n: int, g: torch.Generator) -> torch.Tensor:
        idx = torch.randint(0, len(sp["fit"]), (n,), generator=g)
        return dequantize(sp["fit"][idx], generator=g)

    out["models"] = {}
    best: tuple[float, ScoreModel, str] | None = None
    for label, weighting, is_ in (("sigma2", "sigma2", False), ("likelihood+IS", "likelihood", True)):
        torch.manual_seed(seed)
        model = ScoreModel(ResidualMLP(D, width=256, depth=3, t_dim=128, dropout=0.1), sde, sigma_data=sigma_data)
        cfg = TrainConfig(
            steps=steps,
            batch_size=256,
            lr=1e-3,
            weight_decay=1e-4,
            warmup=500,
            ema_decay=0.999,
            weighting=weighting,  # type: ignore[arg-type]
            importance_sampling=is_,
            seed=seed,
            log_every=eval_every,
            eval_every=eval_every,
        )
        train_curve: list[tuple[int, float]] = []

        def evaluate(m: ScoreModel, curve: list[tuple[int, float]] = train_curve) -> float:
            curve.append((len(curve) + 1, val_bpd(m, x_fit_sub)))  # generalisation gap, for the figure
            return val_bpd(m)

        tr = train(model, batch, cfg, log=lambda s, label=label: print(label, s, flush=True), evaluate=evaluate)
        ema = tr.ema_model
        g = torch.Generator().manual_seed(seed + 1)
        x_test = dequantize(sp["test"], generator=g)
        ll = log_likelihood(sde, ema, x_test, eps=LIK_EPS, estimator="rademacher", rtol=1e-5, atol=1e-5, generator=g)
        res: dict[str, Any] = {
            "train_seconds": tr.seconds,
            "best_step": tr.best_step,
            "val_curve": tr.eval_history,
            "fit_curve": [(s, v) for (s, _), (_, v) in zip(tr.eval_history, train_curve, strict=True)],
            "test": {**bpd_summary(ll.log_prob), "nfe": ll.stats.nfe},
            "val_best": min(v for _, v in tr.eval_history),
        }
        print(label, "best step", tr.best_step, "val", res["val_best"], "test", res["test"], flush=True)
        out["models"][label] = res
        if best is None or res["val_best"] < best[0]:  # selection on validation, never on test
            best = (res["val_best"], ema, label)

    assert best is not None
    _, model, label = best
    out["selected_model"] = label
    g = torch.Generator().manual_seed(seed + 2)
    x_T = sde.prior_sample((n_samples, D), generator=g)
    with torch.no_grad():
        x, st = probability_flow(sde, model, x_T, rtol=1e-5, atol=1e-5, eps=1e-3)
    samples = to_levels(x)
    d_gen = nearest_distance(samples, sp["fit"])
    d_test = nearest_distance(sp["test"], sp["fit"])
    q05 = float(d_test.quantile(0.05))
    out["samples"] = {
        "nfe": st.nfe,
        "levels": samples[:64].tolist(),
        "nn_fit_dist_generated_median": float(d_gen.median()),
        "nn_fit_dist_test_median": float(d_test.median()),
        "fraction_generated_below_test_q05": float((d_gen < q05).double().mean()),
        "mannwhitney_p_two_sided": float(sps.mannwhitneyu(d_gen.numpy(), d_test.numpy()).pvalue),
        "nn_fit_dist_generated": d_gen.tolist(),
        "nn_fit_dist_test": d_test.tolist(),
    }
    return out


def plot(res: dict[str, Any]) -> None:
    setup_style()
    fig = plt.figure(figsize=(11.5, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.1, 1.25], wspace=0.42)

    ax = fig.add_subplot(gs[0])
    lv = np.array(res["samples"]["levels"]).reshape(8, 8, 8, 8)
    canvas = np.full((8 * 9 - 1, 8 * 9 - 1), np.nan)
    for i in range(8):
        for j in range(8):
            canvas[i * 9 : i * 9 + 8, j * 9 : j * 9 + 8] = lv[i, j]
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("#fcfcfb")
    ax.imshow(canvas, cmap=cmap, vmin=0, vmax=DIGIT_LEVELS - 1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"(a) 64 samples ({res['selected_model']})")

    ax = fig.add_subplot(gs[1])
    for i, label in enumerate(res["models"]):
        m = res["models"][label]
        st_, va = zip(*m["val_curve"], strict=True)
        _, fi = zip(*m["fit_curve"], strict=True)
        ax.plot(st_, va, color=SERIES[i], marker=MARKERS[i], markersize=4, label=f"{label}: validation")
        ax.plot(st_, fi, color=SERIES[i], ls="--", lw=1.4, label=f"{label}: training")
        ax.axvline(m["best_step"], color=SERIES[i], lw=0.8, alpha=0.5)
        label_end(ax, st_[-1], va[-1], label)
    ax.set_xlabel("training step")
    ax.set_ylabel("bits / dim")
    ax.set_title("(b) Early stopping on validation")
    ax.legend(loc="upper right", fontsize=7.5)

    ax = fig.add_subplot(gs[2])
    entries = [
        ("Uniform", res["baselines"]["uniform"]),
        ("Gaussian (full cov.)", res["baselines"]["gaussian"]),
        (f"GMM, K={res['baselines']['gmm']['k']}", res["baselines"]["gmm"]),
        ("Diffusion · sigma2", res["models"]["sigma2"]["test"]),
        ("Diffusion · likelihood+IS", res["models"]["likelihood+IS"]["test"]),
    ]
    vals = [e[1]["bpd"] for e in entries]
    errs = [1.96 * e[1]["se"] for e in entries]
    y = np.arange(len(entries))[::-1]
    colors = [INK_2] * 3 + [SERIES[0]] * 2
    ax.barh(y, vals, xerr=errs, color=colors, height=0.6, error_kw={"ecolor": INK, "lw": 1, "capsize": 2})
    for yi, v, e in zip(y, vals, errs, strict=True):
        ax.text(v + e + 0.05, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [e[0] for e in entries])
    ax.set_xlabel("test bits / dim (lower is better, 95% CI)")
    ax.set_xlim(0, max(vals) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("(c) Held-out likelihood")
    save_fig(fig, "exp4_digits")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        plot(json.loads((RESULTS / "exp4_digits.json").read_text()))
        return
    res = run(args.steps, args.eval_every, args.samples, args.seed)
    print("wrote", save_json("exp4_digits", res))
    plot(res)


if __name__ == "__main__":
    main()
