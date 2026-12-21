"""Mean-field equilibrium ODE system (4.1)-(4.2), auxiliary functions (4.3)-(4.4) and kernel (4.5)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

from src import config


def validate_params(rho: float, c: float, sigma0: float) -> None:
    """Check the model assumptions rho in (0, 1], c > 0, sigma^0 > 0 (Section 4)."""
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho must lie in (0, 1], got {rho}")
    if c <= 0.0 or sigma0 <= 0.0:
        raise ValueError("c and sigma0 must be positive")


class Equilibrium:
    """Solution of (4.1)-(4.2) on [0, 1 - eps] with the derived quantities of Section 4.

    The system is integrated in the variables (r, y, ln Delta, eta) with y = (1 - t)/q, which removes the
    1/(1 - t) singularity of (4.2): with g = 1 - r - (1 - t) r', one has sqrt(-q') = g / y and
    (1 - t) y' = g^2 - y (see proof of Proposition A.5). Delta follows from Delta'/Delta = -(1 - r) sqrt(-q')/(1 - t)
    (proof of Proposition A.5) and eta' = sqrt(-q') Delta / (1 - t).
    """

    def __init__(self, rho: float, c: float, sigma0: float = config.SIGMA0, eps: float = config.EPS_ODE,
                 method: str = "DOP853", rtol: float = config.RTOL, atol: float = config.ATOL) -> None:
        validate_params(rho, c, sigma0)
        self.rho, self.c, self.sigma0, self.eps = rho, c, sigma0, eps
        self.t_end = 1.0 - eps
        sol = solve_ivp(self._rhs, (0.0, self.t_end), [0.0, 1.0, 0.0, 0.0], method=method,
                        rtol=rtol, atol=atol, dense_output=True)
        if not sol.success:
            raise RuntimeError(f"equilibrium ODE failed: {sol.message}")
        self.sol = sol

    def _k_of(self, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        q = (1.0 - t) / y
        return self.rho ** 2 * q / (self.rho ** 2 * q + 1.0 - self.rho ** 2)

    def _rhs(self, t: float, z: np.ndarray) -> list[float]:
        r, y, _, _ = z
        rdot = -self.rho * self._k_of(np.asarray(t), np.asarray(y)) / (self.c * self.sigma0)  # (4.1)
        g = 1.0 - r - (1.0 - t) * rdot
        s = g / y  # sqrt(-q') from (4.2)
        delta = np.exp(z[2])
        return [rdot, (g * g - y) / (1.0 - t), -(1.0 - r) * s / (1.0 - t), s * delta / (1.0 - t)]

    def at(self, t: np.ndarray | float) -> dict[str, np.ndarray]:
        """Evaluate all equilibrium quantities at times t in [0, 1 - eps]."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if t.min() < -1e-14 or t.max() > self.t_end + 1e-14:
            raise ValueError("t outside [0, 1 - eps]")
        t = np.clip(t, 0.0, self.t_end)
        r, y, lnd, eta = self.sol.sol(t)
        q = (1.0 - t) / y
        k = self._k_of(t, y)
        rdot = -self.rho * k / (self.c * self.sigma0)
        g = 1.0 - r - (1.0 - t) * rdot
        s = g / y
        delta = np.exp(lnd)
        return {
            "t": t, "r": r, "q": q, "rdot": rdot, "qdot": -s * s, "s": s, "delta": delta, "eta": eta,
            "kstar": k, "eta_dot": s * delta / (1.0 - t),
            "C_Z": s / self.sigma0,
            "C_M": (1.0 - (1.0 - r) * s) / (self.sigma0 * delta),
            "lam": self.rho * s / self.sigma0,
        }

    def r1(self) -> float:
        """r_1 = lim_{t->1} r(t), approximated by r at the truncation point."""
        return float(self.at(self.t_end)["r"][0])


def time_grid(eps: float, n_uniform: int = 4000, n_tail: int = 400, t_split: float = 0.99) -> np.ndarray:
    """Time grid on [0, 1 - eps]: uniform up to t_split, geometric towards 1."""
    uni = np.linspace(0.0, t_split, n_uniform, endpoint=False)
    tail = 1.0 - np.geomspace(1.0 - t_split, eps, n_tail)
    return np.concatenate([uni, tail])


def delta_by_quadrature(eq: Equilibrium, t: np.ndarray) -> np.ndarray:
    """Delta(t) from definition (4.3) via cumulative trapezoidal quadrature on grid t."""
    v = eq.at(t)
    integrand = v["rdot"] * v["s"]
    return v["q"] * np.exp(-cumulative_trapezoid(integrand, t, initial=0.0))


def kernel_matrix(eq: Equilibrium, n: int = config.N_GRID_KERNEL, eps: float = config.EPS_KERNEL
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Kernel (4.5) on the lower triangle of an n x n grid of [0, 1 - eps].

    K(t, s) = C_Z(s) + C_M(s) [eta(t) - eta(s)], s <= t; entries with s > t are NaN. Returns (grid, K[t_i, s_j]).
    """
    grid = np.linspace(0.0, 1.0 - eps, n)
    v = eq.at(grid)
    kmat = v["C_Z"][None, :] + v["C_M"][None, :] * (v["eta"][:, None] - v["eta"][None, :])
    kmat[np.triu_indices(n, k=1)] = np.nan
    return grid, kmat


def kernel_by_quadrature(eq: Equilibrium, n: int = config.N_GRID_KERNEL, eps: float = config.EPS_KERNEL
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Kernel (4.5) with the inner integral from cumulative trapezoidal quadrature of G = sqrt(-q') Delta/(1-u)."""
    grid = np.linspace(0.0, 1.0 - eps, n)
    v = eq.at(grid)
    cum = cumulative_trapezoid(v["eta_dot"], grid, initial=0.0)
    kmat = v["C_Z"][None, :] + v["C_M"][None, :] * (cum[:, None] - cum[None, :])
    kmat[np.triu_indices(n, k=1)] = np.nan
    return grid, kmat


def closed_form_rho1(t: np.ndarray, c: float, sigma0: float) -> dict[str, np.ndarray]:
    """Closed forms of Corollary 4.4 for rho = 1: r, q, lambda and the kernel diagonal."""
    t = np.asarray(t, dtype=float)
    chi = 1.0 + 1.0 / (c * sigma0)
    q = (1.0 - t) / (1.0 + (chi ** 2 - 1.0) * t)
    return {"r": -t / (c * sigma0), "q": q, "chi": np.full_like(t, chi),
            "lam": chi / (sigma0 * (1.0 + (chi ** 2 - 1.0) * t))}


def kernel_closed_form_rho1(t: np.ndarray, s: np.ndarray, c: float, sigma0: float) -> np.ndarray:
    """Closed-form kernel (4.12) for rho = 1, evaluated on broadcastable t, s."""
    chi = 1.0 + 1.0 / (c * sigma0)
    a = chi ** 2 - 1.0
    return chi / sigma0 * (1.0 + a * s) ** (-chi / (chi + 1.0)) * (1.0 + a * t) ** (-1.0 / (chi + 1.0))


def make_interpolant(eq: Equilibrium) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
    """Return the evaluation function of an equilibrium (convenience for downstream ODE right-hand sides)."""
    return eq.at
