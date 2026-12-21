"""Informational advantage A(c), mean-field profit and relative elasticities (Section 5, Figure 6)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from src import config
from src.equilibrium import Equilibrium, time_grid


def advantage_integrand(eq: Equilibrium, t: np.ndarray) -> np.ndarray:
    """E[(U_t - P_t)^2] = k*(t)^2 (rho^2 q + 1 - rho^2) = rho^4 q^2/(rho^2 q + 1 - rho^2)."""
    q = eq.at(t)["q"]
    rho2 = eq.rho ** 2
    return rho2 ** 2 * q ** 2 / (rho2 * q + 1.0 - rho2)


def informational_advantage(rho: float, c: float, sigma0: float = config.SIGMA0, eps: float = config.EPS_ODE) -> float:
    """A(c, rho) = int_0^1 E[(U_t^* - P_t^*)^2] dt (Section 5, bell-shape interpretation)."""
    eq = Equilibrium(rho, c, sigma0, eps=eps)
    grid = np.unique(np.concatenate([time_grid(eps), [0.0], np.geomspace(1e-9, 1e-2, 2000)]))
    return float(trapezoid(advantage_integrand(eq, grid), grid))


def mean_field_profit(rho: float, c: float, sigma0: float = config.SIGMA0, eps: float = config.EPS_ODE) -> float:
    """Jbar^infty = A/(2c) (Proposition 4.2)."""
    return informational_advantage(rho, c, sigma0, eps) / (2.0 * c)


def elasticity_central(rho: float, c: float, sigma0: float = config.SIGMA0, h: float = config.EXP6_LOG_STEP) -> float:
    """E_A(c) = d log A / d log c by a central difference in log c with half-width h."""
    up = informational_advantage(rho, c * np.exp(h), sigma0)
    dn = informational_advantage(rho, c * np.exp(-h), sigma0)
    return float((np.log(up) - np.log(dn)) / (2.0 * h))


def elasticity_spline(rho: float, c_points: np.ndarray, sigma0: float = config.SIGMA0,
                      c_range: tuple[float, float] = config.EXP6_SPLINE_C_RANGE,
                      n: int = config.EXP6_SPLINE_POINTS) -> np.ndarray:
    """E_A at c_points from a cubic spline of log A versus log c on a log-spaced grid."""
    grid = np.geomspace(c_range[0], c_range[1], n)
    log_a = np.array([np.log(informational_advantage(rho, cc, sigma0)) for cc in grid])
    spline = CubicSpline(np.log(grid), log_a)
    return spline(np.log(np.asarray(c_points, dtype=float)), 1)


def small_rho_ratio(rho: float, c: float, sigma0: float = config.SIGMA0) -> float:
    """A(c, rho)/rho^4, which tends to 1/3 as rho -> 0 (Section 5, role of correlation)."""
    return informational_advantage(rho, c, sigma0) / rho ** 4
