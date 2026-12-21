"""Exp 3: residual uncertainty Sigma^N(t) by Kalman-Bucy Riccati ODE and its mean-field limit rho^2 q(t) (Figure 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, paper_reference as ref
from src.panels import (RESULTS_DIR, comparison_table, finite_n_curves, panel, save_grid_figure, summarize_comparison)

LABELS = ["N = 10", "N = 30", "N = 100", "N = inf"]


def main() -> None:
    """Tabulate Sigma^N at the Figure 2 times, check Sigma^N(0) and monotonicity, compare with the paper and plot."""
    ns = config.N_LIST + [np.inf]
    computed, checks, curves = {}, [], {}
    for rho in config.RHO_LIST:
        for c in config.C_LIST:
            res = panel(rho, c, config.T_TABLE_FIG1_3)
            computed[(rho, c)] = np.array([res["Sigma"][n] for n in ns])
            grid, dense = finite_n_curves(rho, c, config.N_LIST)
            curves[(rho, c)] = (grid, dense)
            for n in config.N_LIST:
                s = dense["Sigma"][n]
                dsig = dense["dSigma"][n]
                checks.append({"rho": rho, "c": c, "N": n,
                               "Sigma0": s[0], "Sigma0_formula": rho ** 2 + (1 - rho ** 2) / n,
                               "non_increasing": bool(np.all(np.diff(s) <= 1e-12)),
                               "max_abs_dSigma_identity_err": float(np.abs(np.gradient(s, grid)[1:-1][grid[1:-1] <= 0.9]
                                                                           - dsig[1:-1][grid[1:-1] <= 0.9]).max()),
                               "above_mean_field": bool(np.all(s >= dense["Sigma"][np.inf] - 1e-9))})
    cmp = comparison_table(computed, ref.FIG2_SIGMA, LABELS, config.T_TABLE_FIG1_3)
    cmp.to_csv(RESULTS_DIR / "exp3_uncertainty_vs_paper.csv", index=False)
    summ = summarize_comparison(cmp, 0.015)  # the paper rounds to two decimals; entries come from a plot read-off
    pd.DataFrame([summ]).to_csv(RESULTS_DIR / "exp3_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(RESULTS_DIR / "exp3_checks.csv", index=False)
    save_grid_figure(curves, "Sigma", "Sigma^N(t)", "Figure 2: residual uncertainty", "exp3_uncertainty.png")
    print(summ)
    print(pd.DataFrame(checks).drop(columns=["rho", "c", "N"]).agg({"non_increasing": "all", "above_mean_field": "all",
                                                                    "max_abs_dSigma_identity_err": "max"}))


if __name__ == "__main__":
    main()
