"""Exp 2: market depth 1/lambda(t) = 1/(rho K(t,t)) (Figure 1) and the rho = 1 closed forms of Section 5."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, paper_reference as ref
from src.equilibrium import Equilibrium
from src.panels import RESULTS_DIR, comparison_table, panel, summarize_comparison


def rho1_endpoint_check(c_values: list[float], sigma0: float = config.SIGMA0) -> pd.DataFrame:
    """lambda(0; c) = 1/sigma0 + 1/(c sigma0^2) and lambda(1; c) = c/(1 + c sigma0) for rho = 1 (Section 5)."""
    rows = []
    for c in c_values:
        lam = Equilibrium(1.0, c, sigma0, eps=config.EPS_FILTER).at(np.array([0.0, 1.0 - config.EPS_FILTER]))["lam"]
        rows.append({"c": c, "lambda0_numeric": lam[0], "lambda0_formula": 1 / sigma0 + 1 / (c * sigma0 ** 2),
                     "lambda1_numeric": lam[1], "lambda1_formula": c / (1 + c * sigma0)})
    return pd.DataFrame(rows)


def main() -> None:
    """Tabulate depth at the Figure 1 times for the nine (rho, c) pairs, compare with the paper and plot."""
    computed = {}
    for rho in config.RHO_LIST:
        for c in config.C_LIST:
            computed[(rho, c)] = panel(rho, c, config.T_TABLE_FIG1_3, n_list=[])["depth"][None, :]
    paper = {k: v[None, :] for k, v in ref.FIG1_DEPTH.items()}
    cmp = comparison_table(computed, paper, ["depth"], config.T_TABLE_FIG1_3)
    cmp.to_csv(RESULTS_DIR / "exp2_depth_vs_paper.csv", index=False)
    summ = summarize_comparison(cmp, 0.025)  # the paper rounds depth to the nearest 0.05
    pd.DataFrame([summ]).to_csv(RESULTS_DIR / "exp2_summary.csv", index=False)
    chk = rho1_endpoint_check(config.C_LIST + [0.1, 10.0])
    chk.to_csv(RESULTS_DIR / "exp2_rho1_formulas.csv", index=False)

    # N-independence: the depth uses only the pricing kernel, so every N shares one curve (Section 5).
    grid = np.linspace(0.0, 1.0 - config.EPS_FILTER, 300)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, c in zip(axes, config.C_LIST):
        for rho in config.RHO_LIST:
            ax.plot(grid, panel(rho, c, list(grid), n_list=[])["depth"], label=f"rho = {rho:g}")
        ax.set_title(f"c = {c:g}")
        ax.set_xlabel("t")
    axes[0].set_ylabel("market depth 1/lambda(t)")
    axes[0].legend()
    fig.suptitle("Figure 1: market depth (sigma0 = 1)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_depth.png", dpi=130)
    plt.close(fig)
    print(summ)
    print(chk)


if __name__ == "__main__":
    main()
