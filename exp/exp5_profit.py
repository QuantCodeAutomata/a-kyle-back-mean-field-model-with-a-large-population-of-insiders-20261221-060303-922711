"""Exp 5: expected profit per insider, Jbar^N(t) = Jbar^inf(t) + pi^inf(t)/N (Figure 4) and terminal profit (Figure 5)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, paper_reference as ref
from src.panels import RESULTS_DIR, comparison_table, finite_n_curves, panel, save_grid_figure, summarize_comparison

LABELS = ["N = 10", "N = 30", "N = 100", "N = inf"]
NS = config.N_LIST + [np.inf]


def terminal_profit(rho: float, c: float) -> tuple[np.ndarray, float]:
    """Terminal Jbar^N for N = 10, 30, 100, inf (rows) and pi^inf(1); rho = 0 is the trivial limit (no information, zero profit)."""
    if rho == 0.0:
        return np.zeros(len(NS)), 0.0
    res = panel(rho, c, [1.0], n_list=config.N_LIST)
    return np.array([res["J"][n][0] for n in NS]), float(res["efh"]["pi_inf"][0])


def main() -> None:
    """Figure 4 tables and checks, Figure 5 terminal-profit tables and curves, and comparison with the paper."""
    computed, checks, curves = {}, [], {}
    for rho in config.RHO_LIST:
        for c in config.C_LIST:
            res = panel(rho, c, config.T_TABLE_FIG4)
            computed[(rho, c)] = np.array([res["J"][n] for n in NS])
            grid, dense = finite_n_curves(rho, c, config.N_LIST)
            curves[(rho, c)] = (grid, dense)
            pi = dense["efh"]["pi_inf"]
            checks.append({"rho": rho, "c": c, "pi_inf_terminal": pi[-1], "pi_inf_positive": bool(pi[-1] > 0),
                           "J_increasing_in_t": bool(np.all(np.diff(dense["J"][np.inf]) >= -1e-12)),
                           "J_decreasing_in_N": bool(all(np.all(dense["J"][a] >= dense["J"][b] - 1e-12)
                                                         for a, b in zip(config.N_LIST, config.N_LIST[1:] + [np.inf]))),
                           "decomposition_max_err": max(float(np.abs(dense["J"][n] - dense["efh"]["Jinf"] - pi / n).max())
                                                        for n in config.N_LIST)})
    cmp = comparison_table(computed, {k: v[:, [0, 1, 2, 4]] for k, v in ref.FIG4_PROFIT.items()}, LABELS, config.T_TABLE_FIG4)
    cmp.to_csv(RESULTS_DIR / "exp5_fig4_vs_paper.csv", index=False)
    summ4 = summarize_comparison(cmp, 0.0075)  # the paper rounds to three decimals; entries are a plot read-off
    pd.DataFrame([summ4]).to_csv(RESULTS_DIR / "exp5_fig4_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(RESULTS_DIR / "exp5_checks.csv", index=False)
    save_grid_figure(curves, "J", "cumulative profit", "Figure 4: expected profit per insider", "exp5_fig4_profit.png")

    fig5_rho, fig5_c = {}, {}
    for c in (0.5, 1.0, 2.0):
        fig5_rho[c] = np.array([terminal_profit(r, c)[0] for r in config.EXP5_RHO_GRID]).T
    for rho in config.RHO_LIST:
        fig5_c[rho] = np.array([terminal_profit(rho, c)[0] for c in config.EXP5_C_GRID]).T
    parts = []
    for c, ar in fig5_rho.items():
        cm = comparison_table({(c, 0.0): ar}, {(c, 0.0): ref.FIG5_RHO[c]}, LABELS, config.EXP5_RHO_GRID)
        cm["panel"] = f"vs_rho_c={c:g}"
        parts.append(cm.rename(columns={"rho": "c_panel", "c": "unused", "t": "rho"}).drop(columns=["unused"]))
    for rho, ar in fig5_c.items():
        cm = comparison_table({(rho, 0.0): ar}, {(rho, 0.0): ref.FIG5_C[rho]}, LABELS, config.EXP5_C_GRID)
        cm["panel"] = f"vs_c_rho={rho:g}"
        parts.append(cm.rename(columns={"rho": "rho_panel", "c": "unused", "t": "c"}).drop(columns=["unused"]))
    pd.concat(parts, ignore_index=True).to_csv(RESULTS_DIR / "exp5_fig5_vs_paper.csv", index=False)
    all5 = pd.concat(parts, ignore_index=True)
    summ5 = summarize_comparison(all5, 0.0075)
    pd.DataFrame([summ5]).to_csv(RESULTS_DIR / "exp5_fig5_summary.csv", index=False)

    # Figure 5 curves on dense grids; interior maximum in c
    c_dense = np.geomspace(*config.EXP5_C_CURVE_RANGE, config.EXP5_C_CURVE)
    rho_dense = np.linspace(0.0, 1.0, config.EXP5_RHO_CURVE)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    maxima = []
    for j, c in enumerate((0.5, 1.0, 2.0)):
        ax = axes[0][j]
        tp = np.array([terminal_profit(r, c)[0] for r in rho_dense]).T
        for i, n in enumerate(NS):
            ax.plot(rho_dense, tp[i], "k--" if np.isinf(n) else "-", label="mean-field" if np.isinf(n) else f"N = {n}")
        ax.set(title=f"c = {c:g}", xlabel="rho", ylabel="terminal profit")
    for j, rho in enumerate(config.RHO_LIST):
        ax = axes[1][j]
        tp = np.array([terminal_profit(rho, c)[0] for c in c_dense]).T
        for i, n in enumerate(NS):
            ax.plot(c_dense, tp[i], "k--" if np.isinf(n) else "-", label="mean-field" if np.isinf(n) else f"N = {n}")
        ax.set(title=f"rho = {rho:g}", xlabel="c", ylabel="terminal profit", xscale="log")
        k = int(np.argmax(tp[-1]))
        maxima.append({"rho": rho, "c_star_mean_field": c_dense[k], "J_max": tp[-1][k],
                       "interior_maximum": bool(0 < k < len(c_dense) - 1)})
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Figure 5: terminal expected profit per insider")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp5_fig5_terminal_profit.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(maxima).to_csv(RESULTS_DIR / "exp5_c_maximum.csv", index=False)
    print(summ4, summ5)
    print(pd.DataFrame(checks).drop(columns=["rho", "c"]).agg(["min", "max"]))
    print(pd.DataFrame(maxima))


if __name__ == "__main__":
    main()
