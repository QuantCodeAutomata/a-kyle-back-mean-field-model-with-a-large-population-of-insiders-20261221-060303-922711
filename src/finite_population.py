"""Finite-population quantities: Kalman-Bucy residual uncertainty (App. C.1), trading intensity (App. C.2), profits (App. C.3)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from src import config
from src.equilibrium import Equilibrium

_E1 = np.array([1.0, 0.0, 0.0])


def _check_n(n: int) -> None:
    if n < 2:
        raise ValueError("N must be at least 2")


def riccati_uncertainty(eq: Equilibrium, n: int, t_eval: np.ndarray, sigma: float = config.SIGMA,
                        rtol: float = config.RTOL, atol: float = config.ATOL) -> dict[str, np.ndarray]:
    """Solve the 3x3 Kalman-Bucy Riccati ODE (App. C.1) and return Sigma^N(t) = w_N' Q_N w_N and lambda_N(t).

    State Z = (B^0_t, B^0_1, G~^N); Q(0) = diag(0, 1, 1); R_N = sigma0^2 + sigma^2/N; S_N = sigma0 e_1.
    """
    _check_n(n)
    rho, c, s0 = eq.rho, eq.c, eq.sigma0
    r_n = s0 ** 2 + sigma ** 2 / n
    s_vec = s0 * _E1
    w = np.array([0.0, rho, np.sqrt((1.0 - rho ** 2) / n)])
    t_eval = np.asarray(t_eval, dtype=float)

    def coeffs(t: float) -> tuple[np.ndarray, np.ndarray]:
        k = float(eq.at(t)["kstar"][0])
        inv = 1.0 / (1.0 - t)
        a_mat = np.zeros((3, 3))
        a_mat[0, 0], a_mat[0, 1] = -inv, inv
        gamma = k / c * np.sqrt((1.0 - rho ** 2) / n)
        c_vec = np.array([-s0 * inv, rho / c * k + s0 * inv, gamma])
        return a_mat, c_vec

    def rhs(t: float, z: np.ndarray) -> np.ndarray:
        q_mat = z.reshape(3, 3)
        a_mat, c_vec = coeffs(t)
        m = q_mat @ c_vec + s_vec
        dq = a_mat @ q_mat + q_mat @ a_mat.T + np.outer(_E1, _E1) - np.outer(m, m) / r_n
        return dq.ravel()

    sol = solve_ivp(rhs, (0.0, float(t_eval.max())), np.diag([0.0, 1.0, 1.0]).ravel(), method="Radau",
                    t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Riccati ODE failed: {sol.message}")
    q_all = sol.y.T.reshape(-1, 3, 3)
    sigma_n = np.einsum("i,tij,j->t", w, q_all, w)
    lam = np.empty(len(t_eval))
    for i, t in enumerate(sol.t):
        _, c_vec = coeffs(t)
        lam[i] = w @ (q_all[i] @ c_vec + s_vec) / r_n
    return {"t": sol.t, "Sigma": sigma_n, "lambda_N": lam, "dSigma": -r_n * lam ** 2, "R_N": np.full(len(sol.t), r_n)}


def mean_field_uncertainty(eq: Equilibrium, t: np.ndarray) -> np.ndarray:
    """Sigma^infty(t) = rho^2 q(t) (Section 5, residual uncertainty)."""
    return eq.rho ** 2 * eq.at(t)["q"]


def efh_profit(eq: Equilibrium, t_eval: np.ndarray, sigma: float = config.SIGMA,
               rtol: float = config.RTOL, atol: float = config.ATOL) -> dict[str, np.ndarray]:
    """Integrate the (e, f, h) system of App. C.2 with the cumulative profit integrands of App. C.3.

    Returns e, f, h, Jinf(t) = (1/2c) int rho^4 q^2/(rho^2 q + 1 - rho^2) (Proposition 4.2) and
    pi_inf(t) = (1/2c) int [k(2-k) e + (1-rho^2) k^2] (App. C.3).
    """
    rho, c = eq.rho, eq.c
    t_eval = np.asarray(t_eval, dtype=float)

    def rhs(t: float, z: np.ndarray) -> list[float]:
        e, f, h = z[:3]
        v = eq.at(t)
        lam, k, cm, ed, q = (float(v[x][0]) for x in ("lam", "kstar", "C_M", "eta_dot", "q"))
        kc = k / c
        de = -2.0 * lam * kc * e - 2.0 * rho * ed * f + sigma ** 2 * lam ** 2
        df = cm * kc * e - lam * kc * f - rho * ed * h - sigma ** 2 * lam * cm
        dh = 2.0 * cm * kc * f + sigma ** 2 * cm ** 2
        dj = rho ** 4 * q ** 2 / (rho ** 2 * q + 1.0 - rho ** 2) / (2.0 * c)
        dpi = (k * (2.0 - k) * e + (1.0 - rho ** 2) * k ** 2) / (2.0 * c)
        return [de, df, dh, dj, dpi]

    sol = solve_ivp(rhs, (0.0, float(t_eval.max())), [1.0 - rho ** 2, 0.0, 0.0, 0.0, 0.0], method="Radau",
                    t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"(e, f, h) ODE failed: {sol.message}")
    e, f, h, j_inf, pi_inf = sol.y
    return {"t": sol.t, "e": e, "f": f, "h": h, "Jinf": j_inf, "pi_inf": pi_inf}


def trading_intensity(eq: Equilibrium, n: int, t_eval: np.ndarray, efh: dict[str, np.ndarray],
                      unc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """beta_N^OLS(t) = k*(t) / (c chi_N(t)) with chi_N = (E^N - V^N)/E^N (Section 5, App. C.2).

    `efh` is the output of efh_profit and `unc` the output of riccati_uncertainty, both on t_eval.
    """
    _check_n(n)
    rho, c = eq.rho, eq.c
    v = eq.at(t_eval)
    e_n = rho ** 2 * v["q"] + efh["e"] / n
    d_n = (1.0 - rho ** 2) * (1.0 - 1.0 / n)
    sig = unc["Sigma"]
    v_n = sig * d_n / (sig + d_n)
    chi = (e_n - v_n) / e_n
    return {"t": np.asarray(t_eval, dtype=float), "E_N": e_n, "V_N": v_n, "chi_N": chi, "beta": v["kstar"] / (c * chi)}


def cumulative_profit(efh: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Jbar^N(t) = Jbar^infty(t) + pi^infty(t)/N (Section 5, App. C.3)."""
    _check_n(n)
    return efh["Jinf"] + efh["pi_inf"] / n
