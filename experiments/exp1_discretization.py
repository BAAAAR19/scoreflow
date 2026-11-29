# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Experiment 1 - discretisation error of reverse-time samplers, isolated with the exact score.

Because the score is exact, every error measured here is *solver* error:

(a) Probability-flow ODE, strong (pathwise) error ``E||x_N - x_ref||`` against a
    tolerance-1e-11 reference, as a function of the number of score evaluations (NFE),
    for Euler / Heun / RK4 and adaptive Dormand-Prince 5(4).
(b) Reverse SDE (Euler-Maruyama), weak error ``|E||x_N||^2 - E_{p_eps}||x||^2|`` against the
    closed-form second moment, with a Monte-Carlo noise floor.

Run:  python experiments/exp1_discretization.py
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import torch
from _common import INK_2, MARKERS, RESULTS, SERIES, label_end, save_fig, save_json, setup_style

from scoreflow import VPSDE, DiffusedGMM, GaussianMixture, euler_maruyama, probability_flow
from scoreflow.ode import empirical_order

F64 = torch.float64
EPS = 1e-3


def strong_error(n_paths: int) -> dict[str, object]:
    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.ring(), sde)
    g = torch.Generator().manual_seed(0)
    x_T = dg.at(sde.T).sample(n_paths, generator=g)
    ref, ref_stats = probability_flow(sde, dg, x_T, rtol=1e-11, atol=1e-11, eps=EPS)
    out: dict[str, object] = {"reference_nfe": ref_stats.nfe}
    for method in ("euler", "heun", "rk4"):
        rows = []
        for n in (4, 8, 16, 32, 64, 128, 256, 512):
            x, st = probability_flow(sde, dg, x_T, method=method, n_steps=n, eps=EPS)
            rows.append({"steps": n, "nfe": st.nfe, "error": float((x - ref).norm(dim=1).mean())})
        tail = rows[-4:]  # asymptotic regime
        order = empirical_order([1 / r["steps"] for r in tail], [r["error"] for r in tail])
        out[method] = {"rows": rows, "empirical_order": order}
    rows = []
    for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        x, st = probability_flow(sde, dg, x_T, rtol=tol, atol=tol, eps=EPS)
        rows.append({"tol": tol, "nfe": st.nfe, "rejected": st.rejected, "error": float((x - ref).norm(dim=1).mean())})
    out["dopri5"] = {"rows": rows}
    return out


def weak_error(n_paths: int) -> dict[str, object]:
    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.ring(), sde)
    target = float(dg.at(EPS).second_moment().trace())
    g = torch.Generator().manual_seed(1)
    x_T = dg.at(sde.T).sample(n_paths, generator=g)
    rows = []
    for n in (8, 16, 32, 64, 128, 256, 512):
        x = euler_maruyama(sde, dg, x_T, n, eps=EPS, generator=g)
        sq = x.pow(2).sum(1)
        rows.append(
            {
                "steps": n,
                "estimate": float(sq.mean()),
                "abs_error": abs(float(sq.mean()) - target),
                "mc_se": float(sq.std() / math.sqrt(n_paths)),
            }
        )
    fit = [r for r in rows if r["abs_error"] > 4 * r["mc_se"]]
    order = empirical_order([1 / r["steps"] for r in fit], [r["abs_error"] for r in fit]) if len(fit) >= 3 else None
    return {"target_second_moment": target, "rows": rows, "empirical_weak_order": order, "n_paths": n_paths}


def plot(strong: dict, weak: dict) -> None:
    setup_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    names = {
        "euler": "Euler (order 1)",
        "heun": "Heun (order 2)",
        "rk4": "RK4 (order 4)",
        "dopri5": "Dormand-Prince 5(4)",
    }
    for i, key in enumerate(("euler", "heun", "rk4", "dopri5")):
        rows = strong[key]["rows"]
        nfe, err = [r["nfe"] for r in rows], [r["error"] for r in rows]
        a.loglog(nfe, err, color=SERIES[i], marker=MARKERS[i], label=names[key])
        label_end(a, nfe[-1], err[-1], key if key != "dopri5" else "DOPRI5")
    a.set_xlabel("score evaluations (NFE)")
    a.set_ylabel(r"mean pathwise error $\|x_N - x_{\rm ref}\|$")
    a.set_title("(a) Probability-flow ODE: strong error")
    a.legend(loc="lower left")

    rows = weak["rows"]
    steps = [r["steps"] for r in rows]
    a_err = [r["abs_error"] for r in rows]
    floor = [2 * r["mc_se"] for r in rows]
    b.loglog(steps, a_err, color=SERIES[0], marker=MARKERS[0], label=r"EM weak error  $|E\|x\|^2 - $exact$|$")
    b.loglog(steps, floor, color=INK_2, ls="--", lw=1.2, label="Monte-Carlo noise floor (2 s.e.)")
    ref = [a_err[0] * steps[0] / s for s in steps]
    b.loglog(steps, ref, color=SERIES[1], ls=":", lw=1.4, label=r"slope $-1$ reference")
    b.set_xlabel("Euler-Maruyama steps")
    b.set_ylabel("absolute error in second moment")
    b.set_title("(b) Reverse SDE: weak error")
    b.legend(loc="upper right")
    save_fig(fig, "exp1_discretization")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=int, default=2048, help="trajectories for the strong-error study")
    p.add_argument("--weak-paths", type=int, default=400_000, help="samples for the weak-error study")
    p.add_argument("--plot-only", action="store_true", help="re-draw the figure from results/*.json")
    args = p.parse_args()
    if args.plot_only:
        saved = json.loads((RESULTS / "exp1_discretization.json").read_text())
        plot(saved["strong"], saved["weak"])
        return
    strong = strong_error(args.paths)
    weak = weak_error(args.weak_paths)
    path = save_json("exp1_discretization", {"strong": strong, "weak": weak})
    plot(strong, weak)
    for m in ("euler", "heun", "rk4"):
        print(f"{m:6s} empirical order {strong[m]['empirical_order']:.2f}")  # type: ignore[index]
    print("EM weak order", weak["empirical_weak_order"])
    print("wrote", path)


if __name__ == "__main__":
    main()
