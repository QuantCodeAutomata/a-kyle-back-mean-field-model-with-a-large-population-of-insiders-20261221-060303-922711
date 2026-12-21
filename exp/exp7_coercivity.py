"""Exp 7: operator norm tau_N and coercivity constant kappa_N of the closed-loop operator T_N (Section 6.2.1, Remark 7)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import config
from src.coercivity import coercivity_summary, minimiser, operator_matrix, quadratic_form, threshold_n0
from src.equilibrium import Equilibrium
from src.panels import RESULTS_DIR


def scan(eq: Equilibrium, n_list: list[int], n_cells: int) -> pd.DataFrame:
    """tau_N, lambda_min, kappa_N and Q_N at the minimising direction for each N at one discretisation."""
    rows = []
    for n in n_list:
        t_mat = operator_matrix(eq, n, n_cells)
        s = coercivity_summary(t_mat, eq.c)
        f = minimiser(t_mat)
        rows.append({"N": n, "n_cells": n_cells, **s, "tau_times_N": s["tau"] * n,
                     "Q_at_minimiser": quadratic_form(t_mat, f, eq.c)})
    return pd.DataFrame(rows)


def main() -> None:
    """Scan N at the executed grid, determine N_0 and study the discretisation convergence near the threshold."""
    eq = Equilibrium(config.EXP7_RHO, config.EXP7_C, config.EXP7_SIGMA0, eps=config.EXP7_EPS)
    t0 = time.time()
    res = scan(eq, config.EXP7_N_LIST, config.EXP7_GRID_RUN)
    res["kappa_negative"] = res["kappa"] < 0
    res.to_csv(RESULTS_DIR / "exp7_kappa_scan.csv", index=False)
    n0 = threshold_n0(dict(zip(res["N"], res["kappa"])))
    print(res[["N", "tau", "tau_times_N", "kappa", "Q_at_minimiser"]].to_string())
    print("N_0 =", n0, "time", time.time() - t0)
    conv = pd.concat([scan(eq, [5, 6, 7, 8], m) for m in config.EXP7_GRID_CONVERGENCE], ignore_index=True)
    conv.to_csv(RESULTS_DIR / "exp7_grid_convergence.csv", index=False)
    pd.DataFrame([{"N_0": n0, "grid_cells": config.EXP7_GRID_RUN, "eps": config.EXP7_EPS}]).to_csv(
        RESULTS_DIR / "exp7_threshold.csv", index=False)
    print(conv[["N", "n_cells", "kappa"]].pivot(index="N", columns="n_cells", values="kappa"))
    sens = []
    for eps, t_min in [(1e-6, 1e-9), (1e-8, 1e-9), (1e-4, 1e-9), (1e-6, 1e-7), (1e-6, 1e-11)]:
        e = Equilibrium(config.EXP7_RHO, config.EXP7_C, config.EXP7_SIGMA0, eps=eps)
        for n in (6, 7):
            t_mat = operator_matrix(e, n, config.EXP7_GRID_CONVERGENCE[3], eps=eps, t_min=t_min)
            sens.append({"eps": eps, "t_min": t_min, "N": n, **coercivity_summary(t_mat, e.c)})
    pd.DataFrame(sens).to_csv(RESULTS_DIR / "exp7_endpoint_sensitivity.csv", index=False)
    print(pd.DataFrame(sens)[["eps", "t_min", "N", "kappa"]])


if __name__ == "__main__":
    main()
