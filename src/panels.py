"""Shared computation of one (rho, c) panel of Figures 1-4 and table/plot helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.equilibrium import Equilibrium  # noqa: E402
from src.finite_population import (cumulative_profit, efh_profit, mean_field_uncertainty,  # noqa: E402
                                   riccati_uncertainty, trading_intensity)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def left_limit_time(t: float, eps: float) -> float:
    """Evaluation time for a table entry: t = 1 is understood as the left limit, taken at 1 - eps."""
    return min(t, 1.0 - eps)


def panel(rho: float, c: float, t_points: list[float], n_list: list[int] = config.N_LIST,
          sigma0: float = config.SIGMA0, sigma: float = config.SIGMA, eps: float = config.EPS_FILTER) -> dict:
    """Mean-field and finite-N quantities at t_points for one (rho, c) pair.

    Returns a dict with keys 'eq', 't', 'depth', 'Sigma' ({N or inf: array}), 'beta', 'J', 'lambda_N',
    'dSigma' (finite N only) and 'efh'. The key float('inf') denotes the mean-field limit.
    """
    t = np.array([left_limit_time(x, eps) for x in t_points])
    eq = Equilibrium(rho, c, sigma0, eps=eps)
    v = eq.at(t)
    efh = efh_profit(eq, t, sigma)
    out: dict = {"eq": eq, "t": t, "depth": 1.0 / v["lam"], "efh": efh,
                 "Sigma": {np.inf: mean_field_uncertainty(eq, t)}, "beta": {np.inf: np.full(len(t), 1.0 / c)},
                 "J": {np.inf: efh["Jinf"]}, "lambda_N": {}, "dSigma": {}}
    for n in n_list:
        unc = riccati_uncertainty(eq, n, t, sigma)
        out["Sigma"][n] = unc["Sigma"]
        out["lambda_N"][n] = unc["lambda_N"]
        out["dSigma"][n] = unc["dSigma"]
        out["beta"][n] = trading_intensity(eq, n, t, efh, unc)["beta"]
        out["J"][n] = cumulative_profit(efh, n)
    return out


def series_label(n: float) -> str:
    """Row label of a population size ('N = 10' or 'N = inf')."""
    return "N = inf" if np.isinf(n) else f"N = {int(n)}"


def panel_table(panels: dict[tuple[float, float], dict], key: str, t_points: list[float]) -> pd.DataFrame:
    """Long table of a per-N quantity (key 'Sigma', 'beta' or 'J') with one column per table time point."""
    rows = []
    for (rho, c), res in panels.items():
        for n, vals in res[key].items():
            rows.append({"rho": rho, "c": c, "series": series_label(n), **{f"t={x:g}": v for x, v in zip(t_points, vals)}})
    return pd.DataFrame(rows)


def finite_n_curves(rho: float, c: float, n_list: list[int], n_points: int = 200, eps: float = config.EPS_FILTER
                    ) -> tuple[np.ndarray, dict]:
    """Dense-grid curves for the figures (same code path as `panel`)."""
    grid = np.linspace(0.0, 1.0 - eps, n_points)
    return grid, panel(rho, c, list(grid), n_list, eps=eps)


def save_grid_figure(curves: dict[tuple[float, float], tuple[np.ndarray, dict]], key: str, ylabel: str, title: str,
                     fname: str, n_list: list[int] = config.N_LIST) -> None:
    """3x3 panel figure over (rho, c): solid curves for finite N and dashed for the mean-field limit (key = 'Sigma', ...)."""
    rhos = sorted({k[0] for k in curves})
    cs = sorted({k[1] for k in curves})
    fig, axes = plt.subplots(len(rhos), len(cs), figsize=(4 * len(cs), 3.2 * len(rhos)), sharex=True, squeeze=False)
    for i, rho in enumerate(rhos):
        for j, c in enumerate(cs):
            grid, res = curves[(rho, c)]
            ax = axes[i][j]
            for n in n_list:
                ax.plot(grid, res[key][n], label=f"N = {n}")
            ax.plot(grid, res[key][np.inf], "k--", label="mean-field")
            ax.set_title(f"rho = {rho:g}, c = {c:g}", fontsize=9)
            ax.set_xlabel("t")
            ax.set_ylabel(ylabel)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / fname, dpi=130)
    plt.close(fig)


def comparison_table(computed: dict[tuple[float, float], np.ndarray], paper: dict[tuple[float, float], np.ndarray],
                     row_labels: list[str], t_points: list[float]) -> pd.DataFrame:
    """Long table (rho, c, series, t, computed, paper, abs_diff); arrays have shape (series, times)."""
    rows = []
    for (rho, c), ref in paper.items():
        comp = np.asarray(computed[(rho, c)], dtype=float)
        assert comp.shape == ref.shape, (comp.shape, ref.shape)
        for i, lab in enumerate(row_labels):
            for j, t in enumerate(t_points):
                rows.append({"rho": rho, "c": c, "series": lab, "t": t, "computed": comp[i, j], "paper": ref[i, j],
                             "abs_diff": abs(comp[i, j] - ref[i, j])})
    return pd.DataFrame(rows)


def summarize_comparison(df: pd.DataFrame, decimals: float) -> dict[str, float]:
    """Max and mean absolute difference and the share of entries within the paper's rounding (decimals = half-unit)."""
    d = df["abs_diff"]
    return {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            "share_within_rounding": float((d <= decimals + 1e-12).mean())}
