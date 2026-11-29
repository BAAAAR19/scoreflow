# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Experiment 2 - exactness of probability-flow likelihoods and the cost of trace estimation.

(a) With the exact score and exact ``log p_T``, ``log_likelihood`` must reproduce the
    analytic ``log p_eps``. We report the worst-case error over 256 points against the
    solver tolerance for the VP, sub-VP and VE SDEs.
(b) Hutchinson trace estimation makes the likelihood scale to high dimension at the price
    of variance. For random Gaussian mixtures in ``d = 2 ... 64`` we measure the bias and
    the per-point standard deviation of the stochastic log-likelihood for Rademacher and
    Gaussian probes.

Run:  python experiments/exp2_likelihood.py
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch
from _common import MARKERS, RESULTS, SERIES, label_end, save_fig, save_json, setup_style

from scoreflow import VESDE, VPSDE, DiffusedGMM, GaussianMixture, LinearSDE, SubVPSDE, log_likelihood

F64 = torch.float64
EPS = 1e-3


def exactness() -> dict[str, object]:
    sdes: dict[str, LinearSDE] = {"VP": VPSDE(), "sub-VP": SubVPSDE(), "VE": VESDE(sigma_max=10.0)}
    out: dict[str, object] = {}
    for name, sde in sdes.items():
        dg = DiffusedGMM(GaussianMixture.anisotropic(), sde)
        x = dg.at(EPS).sample(256, generator=torch.Generator().manual_seed(0))
        exact = dg.log_prob(x, torch.tensor(EPS, dtype=F64))
        t_end = torch.tensor(sde.T, dtype=F64)
        rows = []
        for tol in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
            res = log_likelihood(
                sde,
                dg,
                x,
                eps=EPS,
                rtol=tol,
                atol=tol,
                prior_log_prob=lambda z, t_end=t_end, dg=dg: dg.log_prob(z, t_end),
            )
            rows.append({"tol": tol, "nfe": res.stats.nfe, "max_abs_error": float((res.log_prob - exact).abs().max())})
        out[name] = rows
    return out


def hutchinson(n_points: int, n_probes: int) -> dict[str, object]:
    sde = VPSDE()
    rows = []
    for d in (2, 4, 8, 16, 32, 64):
        g = torch.Generator().manual_seed(d)
        mix = GaussianMixture.random(4, d, generator=g)
        dg = DiffusedGMM(mix, sde)
        x = dg.at(EPS).sample(n_points, generator=g)
        exact = dg.log_prob(x, torch.tensor(EPS, dtype=F64))
        t_end = torch.tensor(sde.T, dtype=F64)
        xr = x.repeat_interleave(n_probes, dim=0)
        row: dict[str, object] = {"dim": d}
        for kind in ("rademacher", "gaussian"):
            res = log_likelihood(
                sde,
                dg,
                xr,
                eps=EPS,
                estimator=kind,  # type: ignore[arg-type]
                rtol=1e-6,
                atol=1e-6,
                prior_log_prob=lambda z, t_end=t_end, dg=dg: dg.log_prob(z, t_end),
                generator=g,
            )
            est = res.log_prob.reshape(n_points, n_probes)
            err = est - exact[:, None]
            row[kind] = {
                "bias": float(err.mean()),
                "bias_se": float(err.std() / math.sqrt(err.numel())),
                "per_point_std_nats": float(est.std(dim=1).mean()),
                "per_point_std_bits_per_dim": float(est.std(dim=1).mean() / (d * math.log(2))),
                "nfe": res.stats.nfe,
            }
        rows.append(row)
        print(f"d={d:3d}", {k: row[k] for k in ("rademacher", "gaussian")})
    return {"n_points": n_points, "n_probes": n_probes, "rows": rows}


def plot(exact: dict, hut: dict) -> None:
    setup_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"wspace": 0.32})
    for i, (name, rows) in enumerate(exact.items()):
        nfe = [r["nfe"] for r in rows]
        err = [max(r["max_abs_error"], 1e-14) for r in rows]
        a.loglog(nfe, err, color=SERIES[i], marker=MARKERS[i], label=f"{name} SDE")
    a.set_xlabel("score evaluations (NFE)")
    a.set_ylabel("max |PF-ODE log-lik - analytic|  (nats)")
    a.set_title("(a) Exact likelihood with the oracle score")
    a.legend(loc="upper right")

    dims = [r["dim"] for r in hut["rows"]]
    for i, kind in enumerate(("rademacher", "gaussian")):
        sd = [r[kind]["per_point_std_nats"] for r in hut["rows"]]
        b.loglog(dims, sd, color=SERIES[i], marker=MARKERS[i], label=f"{kind.capitalize()} probe")
        label_end(b, dims[-1], sd[-1], kind.capitalize(), dy=6 if kind == "gaussian" else -6)
    b.set_xscale("log", base=2)
    b.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    b.yaxis.set_minor_formatter(mticker.FormatStrFormatter("%g"))
    b.set_xlim(right=dims[-1] * 2.2)
    b.set_xlabel("dimension d")
    b.set_ylabel("std of log-lik estimate per point (nats)")
    b.set_title("(b) Hutchinson estimator: variance vs. dimension")
    b.legend(loc="upper left")
    save_fig(fig, "exp2_likelihood")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        saved = json.loads((RESULTS / "exp2_likelihood.json").read_text())
        plot(saved["exactness"], saved["hutchinson"])
        return
    ex = exactness()
    hut = hutchinson(args.points, args.probes)
    print("wrote", save_json("exp2_likelihood", {"exactness": ex, "hutchinson": hut}))
    plot(ex, hut)


if __name__ == "__main__":
    main()
