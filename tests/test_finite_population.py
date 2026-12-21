"""Unit tests of the finite-population quantities (Kalman-Bucy Riccati, (e, f, h) system, profits, elasticities)."""

import numpy as np
import pytest

from src.advantage import elasticity_central, informational_advantage, mean_field_profit, small_rho_ratio
from src.equilibrium import Equilibrium
from src.finite_population import (cumulative_profit, efh_profit, mean_field_uncertainty, riccati_uncertainty,
                                   trading_intensity)

T = np.array([0.0, 0.25, 0.5, 0.75, 0.999])


@pytest.fixture(scope="module")
def eq() -> Equilibrium:
    return Equilibrium(0.5, 0.5, 1.0, eps=1e-6)


def test_initial_uncertainty(eq):
    for n in (10, 100):
        s = riccati_uncertainty(eq, n, T)["Sigma"]
        assert s[0] == pytest.approx(eq.rho ** 2 + (1 - eq.rho ** 2) / n)


def test_uncertainty_nonincreasing_and_derivative(eq):
    t = np.linspace(0.0, 0.99, 100)
    u = riccati_uncertainty(eq, 30, t)
    assert np.all(np.diff(u["Sigma"]) <= 1e-10)
    assert np.all(u["dSigma"] <= 0)
    num = np.gradient(u["Sigma"], u["t"])
    np.testing.assert_allclose(num[5:-5], u["dSigma"][5:-5], rtol=5e-2, atol=1e-3)


def test_finite_n_approaches_mean_field(eq):
    inf = mean_field_uncertainty(eq, T)
    gaps = [np.abs(riccati_uncertainty(eq, n, T)["Sigma"] - inf).max() for n in (10, 30, 100, 1000)]
    assert gaps == sorted(gaps, reverse=True)


def test_intensity_rho_one_is_inverse_cost():
    e1 = Equilibrium(1.0, 0.5, 1.0, eps=1e-6)
    efh = efh_profit(e1, T)
    unc = riccati_uncertainty(e1, 10, T)
    np.testing.assert_allclose(trading_intensity(e1, 10, T, efh, unc)["beta"], 2.0, rtol=1e-6)


def test_intensity_below_mean_field_and_increasing_in_n(eq):
    efh = efh_profit(eq, T)
    b = {n: trading_intensity(eq, n, T, efh, riccati_uncertainty(eq, n, T))["beta"] for n in (10, 100)}
    assert np.all(b[10] < 1.0 / eq.c) and np.all(b[10] < b[100] + 1e-12)
    assert np.all(np.diff(b[10]) < 0)


def test_profit_decomposition(eq):
    efh = efh_profit(eq, T)
    assert efh["pi_inf"][-1] > 0
    j10, j100 = cumulative_profit(efh, 10), cumulative_profit(efh, 100)
    assert np.all(np.diff(j10) >= 0)
    assert j10[-1] > j100[-1] > efh["Jinf"][-1]
    np.testing.assert_allclose(j10 - efh["Jinf"], efh["pi_inf"] / 10)


def test_profit_equals_advantage_over_2c():
    assert mean_field_profit(0.9, 0.5) == pytest.approx(informational_advantage(0.9, 0.5) / 1.0)
    e = Equilibrium(0.9, 0.5, 1.0, eps=1e-8)
    efh = efh_profit(e, np.array([0.0, 1 - 1e-8]))
    assert efh["Jinf"][-1] == pytest.approx(mean_field_profit(0.9, 0.5), rel=1e-4)


def test_small_rho_asymptotics():
    assert small_rho_ratio(0.02, 1.0) == pytest.approx(1.0 / 3.0, rel=2e-2)


def test_elasticity_matches_paper_rho1_small_cost():
    assert elasticity_central(1.0, 1e-2) == pytest.approx(1.74, abs=0.05)
    assert elasticity_central(1.0, 10.0) < 0.2
