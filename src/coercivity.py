"""Closed-loop price-impact operator T_N on L^2([0,1]) and its coercivity constant (Section 6.2.1, Remark 7)."""

from __future__ import annotations

import numpy as np

from src import config
from src.equilibrium import Equilibrium


def cell_nodes(n_cells: int, eps: float, power: float, t_min: float = config.EXP7_T_MIN,
               frac_log: float = config.EXP7_FRAC_LOG, t_split: float = config.EXP7_T_SPLIT) -> np.ndarray:
    """Cell edges 0 = t_0 < ... < t_M = 1 - eps.

    The coefficients of the operator vary on the scale of c near t = 0 (K(t,t) falls like 1/t over several decades), so a
    fraction `frac_log` of the cells is geometrically spaced on [t_min, t_split] after the cell [0, t_min]; the remaining
    cells cover [t_split, 1 - eps] with 1 - t = (1 - u)^power for u uniform (power = 1: uniform cells).
    """
    n_log = int(round(frac_log * n_cells))
    n_rest = n_cells - n_log - 1
    head = np.concatenate([[0.0], np.geomspace(t_min, t_split, n_log + 1)])
    u = np.linspace(0.0, 1.0, n_rest + 1)
    rest = 1.0 - (1.0 - u) ** power
    tail = t_split + rest * ((1.0 - eps) - t_split) / rest[-1]
    return np.concatenate([head, tail[1:]])


def _phi1(z: np.ndarray) -> np.ndarray:
    """(1 - exp(-z)) / z, stable for small z."""
    return np.where(z < 1e-6, 1.0 - 0.5 * z, -np.expm1(-z) / np.where(z < 1e-6, 1.0, z))


def _phi2(z: np.ndarray) -> np.ndarray:
    """(z - 1 + exp(-z)) / z^2, stable for small z."""
    zs = np.where(z < 1e-3, 1.0, z)
    return np.where(z < 1e-3, 0.5 - z / 6.0 + z * z / 24.0, (zs - 1.0 + np.exp(-zs)) / zs ** 2)


def operator_matrix(eq: Equilibrium, n: int, n_cells: int = config.EXP7_GRID_RUN,
                    eps: float = config.EXP7_EPS, power: float = config.EXP7_GRID_POWER,
                    t_min: float = config.EXP7_T_MIN) -> np.ndarray:
    """Matrix of T_N in the orthonormal basis of normalised indicators of n_cells cells of [0, 1 - eps].

    (T_N f)_t = rho int_0^t K(t,s) [f_s/N - ((N-1)/N) (k*(s)/c) (T_N f)_s] ds with
    K(t,s) = C_Z(s) + (eta(t) - eta(s)) C_M(s). Writing x = (int C_Z g, int C_M g, int eta C_M g) with
    g = f/N - ((N-1)/N)(k*/c) y gives y = rho (x_1 + eta x_2 - x_3) and the linear ODE x' = b g, b = (C_Z, C_M, eta C_M).
    With the coefficients frozen at the cell midpoint and f constant on the cell, s = u.x (u = a rho (1, eta, -1)) obeys s' = mu (f/N - s) with mu = u.b = a rho C_Z, so x is advanced exactly within each cell and the
    cell average of y is obtained in closed form. This stays accurate when the relaxation rate mu*h is large
    (the closed-loop operator is stiff for small c). Cell edges come from `cell_nodes`.
    """
    if n < 2:
        raise ValueError("N must be at least 2")
    rho, c = eq.rho, eq.c
    nodes = cell_nodes(n_cells, eps, power, t_min)
    h = np.diff(nodes)
    mids = 0.5 * (nodes[1:] + nodes[:-1])
    v = eq.at(mids)
    b_vec = np.stack([v["C_Z"], v["C_M"], v["eta"] * v["C_M"]], axis=1)  # (cells, 3)
    u_vec = rho * (n - 1) / n * v["kstar"][:, None] / c * np.stack(
        [np.ones(n_cells), v["eta"], -np.ones(n_cells)], axis=1)  # a(s) rho (1, eta, -1)
    mu = np.einsum("ij,ij->i", u_vec, b_vec)
    z = mu * h
    x = np.zeros((3, n_cells))  # column j: state for input = j-th basis function
    t_mat = np.zeros((n_cells, n_cells))
    for m in range(n_cells):
        cols = x[:, : m + 1]
        d = u_vec[m] @ cols
        d[m] -= 1.0 / (np.sqrt(h[m]) * n)  # f/N on the active cell
        avg = cols - np.outer(b_vec[m], d) * (h[m] * _phi2(z[m]))  # cell average of x
        x[:, : m + 1] = cols - np.outer(b_vec[m], d) * (h[m] * _phi1(z[m]))  # x at the cell end
        t_mat[m, : m + 1] = np.sqrt(h[m]) * rho * (avg[0] + v["eta"][m] * avg[1] - avg[2])
    return t_mat


def coercivity_summary(t_mat: np.ndarray, c: float) -> dict[str, float]:
    """tau_N = ||T||_{L^2 -> L^2} and kappa_N = c/2 + lambda_min of the symmetric part of T_N."""
    sym = 0.5 * (t_mat + t_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    tau = float(np.linalg.svd(t_mat, compute_uv=False)[0])
    return {"tau": tau, "lambda_min": float(eigvals[0]), "kappa": float(c / 2.0 + eigvals[0]),
            "lambda_max": float(eigvals[-1])}


def minimiser(t_mat: np.ndarray) -> np.ndarray:
    """Unit vector minimising <f, T f> (eigenvector of the smallest eigenvalue of the symmetric part)."""
    return np.linalg.eigh(0.5 * (t_mat + t_mat.T))[1][:, 0]


def quadratic_form(t_mat: np.ndarray, f: np.ndarray, c: float) -> float:
    """Q_N(f) = c/2 ||f||^2 + <f, T_N f>."""
    return float(c / 2.0 * f @ f + f @ (t_mat @ f))


def threshold_n0(kappas: dict[int, float]) -> int | None:
    """N_0 = min{n : kappa_m > 0 for all scanned m >= n}; None if the last scanned N has kappa <= 0."""
    ns = sorted(kappas)
    n0 = None
    for n in reversed(ns):
        if kappas[n] > 0:
            n0 = n
        else:
            break
    return n0
