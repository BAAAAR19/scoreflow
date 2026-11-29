# SPDX-FileCopyrightText: 2026 Aymen Abderrahim Benamour
# SPDX-License-Identifier: Apache-2.0
"""Experiment 1 - discretisation error of reverse-time samplers, isolated with the exact score.

Because the score is exact, every error measured here is *solver* error:

(a) Probability-flow ODE, strong (pathwise) error ``E||x_N - x_ref||`` against a
    tolerance-1e-11 reference, as a function of the number of score evaluations (NFE),
    for Euler / Heun / RK4, adaptive Dormand-Prince 5(4) and the exponential integrators
    DDIM and DPM-Solver++(2M). Run twice: on smooth modes, and on sharp modes where the
    ODE is stiff near ``t = 0``.
(c) Reverse SDE (Euler-Maruyama), weak error ``|E||x_N||^2 - E_{p_eps}||x||^2|`` against the
    closed-form second moment, with a Monte-Carlo noise floor.

Run:  python experiments/exp1_discretization.py
"""

from __future__ import annotations

import argparse
import json
import math

import matplotlib.pyplot as plt
import torch
from _common import INK_2, MARKERS, RESULTS, SERIES, save_fig, save_json, setup_style

from scoreflow import VPSDE, DiffusedGMM, GaussianMixture, dpm_solver, euler_maruyama, probability_flow
from scoreflow.ode import empirical_order

F64 = torch.float64
EPS = 1e-3


FIXED = {"euler": 1, "heun": 2, "rk4": 4}  # score evaluations per step


def stiffness(std: float) -> float:
    """Largest decay rate of the PF-ODE inside one mixture component, max over ``t``.

    Within a component of std ``c`` the PF-ODE field is linear with slope
    ``f + g^2 / (2 (m^2 c^2 + s^2))``. It peaks near ``t = eps`` and sets the step size at
    which explicit Runge-Kutta methods leave their stability region.
    """
    sde = VPSDE()
    t = torch.linspace(EPS, sde.T, 20_000, dtype=F64)
    m, s = sde.mean_coef(t), sde.std(t)
    return float((sde.f(t) + 0.5 * sde.g2(t) / (m**2 * std**2 + s**2)).max())


def strong_error(n_paths: int, std: float) -> dict[str, object]:
    sde = VPSDE()
    dg = DiffusedGMM(GaussianMixture.ring(std=std), sde)
    g = torch.Generator().manual_seed(0)
    x_T = dg.at(sde.T).sample(n_paths, generator=g)
    ref, ref_stats = probability_flow(sde, dg, x_T, rtol=1e-11, atol=1e-11, eps=EPS)
    out: dict[str, object] = {"mode_std": std, "stiffness": stiffness(std), "reference_nfe": ref_stats.nfe}

    def err(x: torch.Tensor) -> float:
        return float((x - ref).norm(dim=1).mean())

    budgets = (8, 16, 32, 64, 128, 256, 512, 1024)
    for method, per_step in FIXED.items():
        rows = []
        for nfe in budgets:
            x, st = probability_flow(sde, dg, x_T, method=method, n_steps=nfe // per_step, eps=EPS)
            rows.append({"steps": nfe // per_step, "nfe": st.nfe, "error": err(x)})
        tail = rows[-4:]  # asymptotic regime
        order = empirical_order([1 / r["steps"] for r in tail], [r["error"] for r in tail])
        out[method] = {"rows": rows, "empirical_order": order}
    for key, order_ in (("ddim", 1), ("dpm2m", 2)):
        rows = []
        for nfe in budgets:
            x, st = dpm_solver(sde, dg, x_T, nfe, order=order_, grid="logsnr", eps=EPS)
            rows.append({"steps": nfe, "nfe": st.nfe, "error": err(x)})
        tail = rows[-4:]
        out[key] = {
            "rows": rows,
            "empirical_order": empirical_order([1 / r["steps"] for r in tail], [r["error"] for r in tail]),
        }
    rows = []
    for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        x, st = probability_flow(sde, dg, x_T, rtol=tol, atol=tol, eps=EPS)
        rows.append({"tol": tol, "nfe": st.nfe, "rejected": st.rejected, "error": err(x)})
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


KEYS = ("euler", "heun", "rk4", "dopri5", "ddim", "dpm2m")
NAMES = {
    "euler": "Euler (order 1)",
    "heun": "Heun (order 2)",
    "rk4": "RK4 (order 4)",
    "dopri5": "Dormand-Prince 5(4), adaptive",
    "ddim": "DDIM = exp. integrator, order 1",
    "dpm2m": "DPM-Solver++(2M), order 2",
}
SHORT = {"euler": "Euler", "heun": "Heun", "rk4": "RK4", "dopri5": "DOPRI5", "ddim": "DDIM", "dpm2m": "DPM-2M"}


def _strong_panel(ax: plt.Axes, strong: dict, title: str, *, legend: bool) -> None:
    for i, key in enumerate(KEYS):
        rows = [r for r in strong[key]["rows"] if r["error"] < 1e2]
        nfe, err = [r["nfe"] for r in rows], [r["error"] for r in rows]
        ax.loglog(nfe, err, color=SERIES[i], marker=MARKERS[i], label=NAMES[key])
    ax.set_xlabel("score evaluations (NFE)")
    ax.set_ylabel(r"mean pathwise error $\|x_N - x_{\rm ref}\|$")
    ax.set_title(title)
    if legend:
        ax.legend(loc="lower left")


def plot(smooth: dict, stiff: dict, weak: dict) -> None:
    setup_style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    _strong_panel(a, smooth, f"(a) PF-ODE, smooth modes (std {smooth['mode_std']})", legend=True)
    _strong_panel(b, stiff, f"(b) PF-ODE, sharp modes (std {stiff['mode_std']}): stiff", legend=False)
    b.set_ylim(top=30)
    b.annotate(
        f"stiffness {stiff['stiffness']:.0f}  (smooth: {smooth['stiffness']:.0f})\nexplicit RK unstable at low NFE",
        (0.97, 0.97),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK_2,
    )

    rows = weak["rows"]
    steps = [r["steps"] for r in rows]
    a_err = [r["abs_error"] for r in rows]
    floor = [2 * r["mc_se"] for r in rows]
    c.loglog(steps, a_err, color=SERIES[0], marker=MARKERS[0], label=r"EM weak error  $|E\|x\|^2 - $exact$|$")
    c.loglog(steps, floor, color=INK_2, ls="--", lw=1.2, label="Monte-Carlo noise floor (2 s.e.)")
    ref = [a_err[0] * steps[0] / s for s in steps]
    c.loglog(steps, ref, color=SERIES[1], ls=":", lw=1.4, label=r"slope $-1$ reference")
    c.set_xlabel("Euler-Maruyama steps")
    c.set_ylabel("absolute error in second moment")
    c.set_title("(c) Reverse SDE: weak error")
    c.legend(loc="upper right")
    save_fig(fig, "exp1_discretization")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=int, default=2048, help="trajectories for the strong-error study")
    p.add_argument("--weak-paths", type=int, default=400_000, help="samples for the weak-error study")
    p.add_argument("--plot-only", action="store_true", help="re-draw the figure from results/*.json")
    args = p.parse_args()
    if args.plot_only:
        saved = json.loads((RESULTS / "exp1_discretization.json").read_text())
        plot(saved["strong"], saved["stiff"], saved["weak"])
        return
    strong = strong_error(args.paths, std=0.35)
    stiff = strong_error(args.paths, std=0.02)
    weak = weak_error(args.weak_paths)
    path = save_json("exp1_discretization", {"strong": strong, "stiff": stiff, "weak": weak})
    plot(strong, stiff, weak)
    for name, res in (("smooth", strong), ("stiff", stiff)):
        for m in ("euler", "heun", "rk4", "ddim", "dpm2m"):
            print(f"{name:6s} {m:6s} empirical order {res[m]['empirical_order']:.2f}")  # type: ignore[index]
    print("EM weak order", weak["empirical_weak_order"])
    print("wrote", path)


if __name__ == "__main__":
    main()
