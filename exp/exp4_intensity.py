"""Exp 4: trading intensity beta_N^OLS(t) = k*(t)/(c chi_N(t)) versus the mean-field level 1/c (Figure 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, paper_reference as ref
from src.panels import (RESULTS_DIR, comparison_table, finite_n_curves, panel, save_grid_figure, summarize_comparison)

LABELS = ["N = 10", "N = 30", "N = 100", "N = inf"]


def main() -> None:
    """Tabulate beta_N^OLS at the Figure 3 times, verify its qualitative properties, compare with the paper, plot."""
    ns = config.N_LIST + [np.inf]
    computed, checks, curves = {}, [], {}
    for rho in config.RHO_LIST:
        for c in config.C_LIST:
            res = panel(rho, c, config.T_TABLE_FIG1_3)
            computed[(rho, c)] = np.array([res["beta"][n] for n in ns])
            grid, dense = finite_n_curves(rho, c, config.N_LIST)
            curves[(rho, c)] = (grid, dense)
            prev = None
            for n in config.N_LIST:
                b = dense["beta"][n]
                checks.append({"rho": rho, "c": c, "N": n, "beta0": b[0], "max_abs_beta_minus_1_over_c": float(np.abs(b - 1 / c).max()),
                               "below_1_over_c": bool(np.all(b <= 1 / c + 1e-9)),
                               "non_increasing": bool(np.all(np.diff(b) <= 1e-9)),
                               "increases_in_N": True if prev is None else bool(np.all(b >= prev - 1e-9))})
                prev = b
    paper = {k: v for k, v in ref.FIG3_BETA.items()}
    cmp = comparison_table({k: computed[k] for k in paper}, paper, LABELS, config.T_TABLE_FIG1_3)
    cmp.to_csv(RESULTS_DIR / "exp4_intensity_vs_paper.csv", index=False)
    summ = summarize_comparison(cmp, 0.015)
    pd.DataFrame([summ]).to_csv(RESULTS_DIR / "exp4_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(RESULTS_DIR / "exp4_checks.csv", index=False)
    save_grid_figure(curves, "beta", "beta_N^OLS(t)", "Figure 3: trading intensity", "exp4_intensity.png")
    print(summ)
    chk = pd.DataFrame(checks)
    print("rho=1 max |beta - 1/c|:", chk[chk.rho == 1.0]["max_abs_beta_minus_1_over_c"].max())


if __name__ == "__main__":
    main()
