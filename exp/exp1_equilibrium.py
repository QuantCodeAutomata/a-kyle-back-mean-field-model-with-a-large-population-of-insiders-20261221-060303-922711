"""Exp 1: equilibrium ODE (4.1)-(4.2), Delta, k*, kernel (4.5), Proposition A.4 bounds and Corollary 4.4 closed forms."""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.equilibrium import (Equilibrium, closed_form_rho1, delta_by_quadrature, kernel_by_quadrature,
                             kernel_closed_form_rho1, kernel_matrix, time_grid)
from src.panels import RESULTS_DIR


def check_properties(rho: float, c: float, sigma0: float) -> dict:
    """Numerical check of Proposition A.4 and of the kernel extension for one parameter triple."""
    eq = Equilibrium(rho, c, sigma0, eps=config.EPS_ODE)
    grid = time_grid(config.EPS_ODE)
    v = eq.at(grid)
    tol = 1e-12
    r1 = eq.r1()
    _, kq = kernel_by_quadrature(eq)
    _, kc = kernel_matrix(eq)
    kmax = float(np.nanmax(kc))
    k_end = float(kc[-1, -1])
    out = {
        "rho": rho, "c": c, "sigma0": sigma0,
        "q_in_(0,1]": bool(v["q"].min() > 0 and v["q"].max() <= 1 + tol),
        "q_strictly_decreasing": bool(np.all(np.diff(v["q"]) < 0)),
        "q_le_1_minus_t": bool(np.all(v["q"] <= 1.0 - grid + tol)),
        "q_end": float(v["q"][-1]),
        "r_nonpositive": bool(v["r"].max() <= tol),
        "r_above_lower_bound": bool(v["r"].min() >= -rho ** 3 / (c * sigma0) - tol),
        "r_min": float(v["r"].min()), "r_lower_bound": -rho ** 3 / (c * sigma0),
        "r1": r1,
        "K_tt_end": k_end, "K11_predicted": 1.0 / (sigma0 * (1.0 - r1)),
        "K_max": kmax, "K_finite_positive": bool(np.all(np.isfinite(kc[np.tril_indices_from(kc)])) and np.nanmin(kc) > 0),
        "delta_quadrature_vs_ode_maxabs": float(np.abs(delta_by_quadrature(eq, grid) - v["delta"]).max()),
        "kernel_quadrature_vs_ode_maxabs": float(np.nanmax(np.abs(kq - kc))),
    }
    out["K11_relative_error"] = abs(out["K_tt_end"] - out["K11_predicted"]) / out["K11_predicted"]
    return out


def check_closed_form(c: float, sigma0: float) -> dict:
    """Compare the numerical rho = 1 solution with the closed forms of Corollary 4.4 and (4.12)."""
    eq = Equilibrium(1.0, c, sigma0, eps=config.EPS_ODE)
    grid = time_grid(config.EPS_ODE)
    v = eq.at(grid)
    cf = closed_form_rho1(grid, c, sigma0)
    kgrid, kn = kernel_matrix(eq)
    kcf = kernel_closed_form_rho1(kgrid[:, None], kgrid[None, :], c, sigma0)
    mask = np.tril(np.ones_like(kn, dtype=bool))
    return {"c": c, "sigma0": sigma0,
            "max_abs_err_r": float(np.abs(v["r"] - cf["r"]).max()),
            "max_abs_err_q": float(np.abs(v["q"] - cf["q"]).max()),
            "max_abs_err_lambda": float(np.abs(v["lam"] - cf["lam"]).max()),
            "max_abs_err_kernel": float(np.abs(kn[mask] - kcf[mask]).max()),
            "K11_closed_form": float(kernel_closed_form_rho1(kgrid[-1], kgrid[-1], c, sigma0)),
            "K11_numerical": float(kn[-1, -1])}


def plot_solution() -> None:
    """Figure of q, r and the kernel diagonal for the Section 5 baseline correlation levels at c = 1."""
    grid = time_grid(config.EPS_ODE)
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for rho in config.RHO_LIST:
        eq = Equilibrium(rho, 1.0, config.SIGMA0)
        v = eq.at(grid)
        axes[0].plot(grid, v["q"], label=f"rho = {rho:g}")
        axes[1].plot(grid, v["r"])
        axes[2].plot(grid, v["delta"])
        axes[3].plot(grid, v["s"] / config.SIGMA0)
    axes[0].plot(grid, 1.0 - grid, "k:", label="1 - t")
    for ax, name in zip(axes, ["q(t)", "r(t)", "Delta(t)", "K(t,t)"]):
        ax.set_xlabel("t")
        ax.set_ylabel(name)
    axes[0].legend(fontsize=7)
    fig.suptitle("Equilibrium solution (c = 1, sigma0 = 1)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_solution.png", dpi=130)
    plt.close(fig)

    eq = Equilibrium(0.9, 1.0, config.SIGMA0)
    kgrid, kmat = kernel_matrix(eq)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(kmat, origin="lower", extent=[0, 1, 0, 1], aspect="auto")
    ax.set_xlabel("s")
    ax.set_ylabel("t")
    ax.set_title("Kernel K(t,s), rho = 0.9, c = 1")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_kernel.png", dpi=130)
    plt.close(fig)


def main() -> None:
    """Run the Exp 1 checks and save the aggregate tables and figures."""
    props = pd.DataFrame([check_properties(r, c, s) for r, c, s in
                          itertools.product(config.EXP1_RHO_LIST, config.EXP1_C_LIST, config.EXP1_SIGMA0_LIST)])
    props.to_csv(RESULTS_DIR / "exp1_properties.csv", index=False)
    closed = pd.DataFrame([check_closed_form(c, s) for c, s in
                           itertools.product(config.EXP1_C_LIST + [0.5, 2.0], config.EXP1_SIGMA0_LIST)])
    closed.to_csv(RESULTS_DIR / "exp1_closed_form_rho1.csv", index=False)
    plot_solution()
    flags = [c for c in props.columns if props[c].dtype == bool]
    print(props[flags].all())
    print("max K(1,1) relative error:", props["K11_relative_error"].max())
    print(closed.drop(columns=["c", "sigma0"]).max())


if __name__ == "__main__":
    main()
