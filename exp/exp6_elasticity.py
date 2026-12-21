"""Exp 6: informational advantage A(c), relative elasticities E_A and E_J = -1 + E_A, small-rho asymptotics (Figure 6)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, paper_reference as ref
from src.advantage import (elasticity_central, elasticity_spline, informational_advantage, mean_field_profit,
                           small_rho_ratio)
from src.panels import RESULTS_DIR
from src.finite_population import efh_profit
from src.equilibrium import Equilibrium


def main() -> None:
    """Figure 6 table (central difference and spline), identity J = A/(2c), sign relations and small-rho check."""
    rows = []
    for rho in config.RHO_LIST:
        spline = elasticity_spline(rho, np.array(config.EXP6_C_GRID))
        for c, e_spl in zip(config.EXP6_C_GRID, spline):
            a = informational_advantage(rho, c)
            e_cd = elasticity_central(rho, c)
            j_prop42 = efh_profit(Equilibrium(rho, c, eps=config.EPS_FILTER), np.array([1.0 - config.EPS_FILTER]))["Jinf"][0]
            paper = ref.FIG6_EA[rho][config.EXP6_C_GRID.index(c)]
            rows.append({"rho": rho, "c": c, "A": a, "J_inf": a / (2 * c), "J_inf_prop42": j_prop42,
                         "E_A_central": e_cd, "E_A_spline": e_spl, "E_J": e_cd - 1.0, "E_A_paper": paper,
                         "abs_diff_central": abs(e_cd - paper) if np.isfinite(paper) else np.nan})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS_DIR / "exp6_elasticity.csv", index=False)

    dense = [{"rho": rho, "c": c, "E_A_central": elasticity_central(rho, c), "E_A_paper": p}
             for rho in config.RHO_LIST for c, p in zip(ref.FIG6_DENSE_C, ref.FIG6_DENSE_EA[rho])]
    dense = pd.DataFrame(dense)
    dense["abs_diff"] = (dense["E_A_central"] - dense["E_A_paper"]).abs()
    dense.to_csv(RESULTS_DIR / "exp6_dense_vs_paper.csv", index=False)

    # sign relation dJ/dc > 0 iff E_A > 1 and location of E_A = 1 on a dense c grid
    c_dense = np.geomspace(1e-3, 1e2, 61)
    cross, curves = [], {}
    for rho in config.RHO_LIST:
        ea = elasticity_spline(rho, c_dense)
        j = np.array([mean_field_profit(rho, c) for c in c_dense])
        dj = np.gradient(j, np.log(c_dense))
        agree = bool(np.all((dj[1:-1] > 0) == (ea[1:-1] > 1.0)))
        k = int(np.argmax(j))
        c_cross = np.nan
        sign_change = np.where(np.diff(np.sign(ea - 1.0)) != 0)[0]
        if len(sign_change):
            i = sign_change[0]
            lc = np.log(c_dense[i]) + (1.0 - ea[i]) / (ea[i + 1] - ea[i]) * (np.log(c_dense[i + 1]) - np.log(c_dense[i]))
            c_cross = float(np.exp(lc))
        cross.append({"rho": rho, "c_where_E_A_equals_1": c_cross, "c_argmax_J": float(c_dense[k]),
                      "sign_relation_holds": agree})
        curves[rho] = (ea, j)
    pd.DataFrame(cross).to_csv(RESULTS_DIR / "exp6_threshold_crossing.csv", index=False)

    small = pd.DataFrame([{"rho": r, "c": config.EXP6_SMALL_RHO_C, "A_over_rho4": small_rho_ratio(r, config.EXP6_SMALL_RHO_C),
                           "limit": 1.0 / 3.0, "J_times_6c_over_rho4": 6 * config.EXP6_SMALL_RHO_C *
                           mean_field_profit(r, config.EXP6_SMALL_RHO_C) / r ** 4} for r in config.EXP6_SMALL_RHO])
    small.to_csv(RESULTS_DIR / "exp6_small_rho.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for rho in config.RHO_LIST:
        ea, j = curves[rho]
        axes[0].semilogx(c_dense, ea, label=f"rho = {rho:g}")
        axes[1].semilogx(c_dense, j, label=f"rho = {rho:g}")
    axes[0].axhline(1.0, color="k", ls=":")
    axes[0].set(xlabel="c", ylabel="E_A(c)", title="Relative elasticity of informational advantage")
    axes[1].set(xlabel="c", ylabel="mean-field profit", title="Terminal mean-field profit")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp6_elasticity.png", dpi=130)
    plt.close(fig)
    print(tab.round(4).to_string())
    print(pd.DataFrame(cross))
    print(small)


if __name__ == "__main__":
    main()
