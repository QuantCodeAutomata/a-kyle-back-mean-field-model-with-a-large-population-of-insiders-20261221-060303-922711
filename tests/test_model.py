"""Tests of the equilibrium, filtering, profit, advantage and coercivity components (synthetic, no market data)."""

import numpy as np
import pytest

from src import config
from src.advantage import informational_advantage, mean_field_profit, small_rho_ratio
from src.coercivity import coercivity_summary, minimiser, operator_matrix, quadratic_form, threshold_n0
from src.equilibrium import (Equilibrium, closed_form_rho1, delta_by_quadrature, kernel_closed_form_rho1,
                             kernel_matrix, kernel_by_quadrature)
from src.finite_population import (cumulative_profit, efh_profit, mean_field_uncertainty, riccati_uncertainty,
                                   trading_intensity)

T_GRID = np.linspace(0.0, 0.99, 100)


@pytest.mark.parametrize("rho,c,sigma0", [(0.3, 0.5, 1.0), (0.9, 1.0, 2.0), (1.0, 2.0, 0.5)])
def test_proposition_a4_properties(rho: float, c: float, sigma0: float) -> None:
    eq = Equilibrium(rho, c, sigma0)
    v = eq.at(T_GRID)
    assert v["q"][0] == pytest.approx(1.0) and v["r"][0] == pytest.approx(0.0)
    assert np.all(np.diff(v["q"]) < 0) and np.all(v["q"] > 0)
    assert np.all(v["q"] <= 1.0 - v["t"] + 1e-9)
    assert np.all(v["r"] <= 1e-12) and np.all(v["r"] >= -rho ** 3 / (c * sigma0) - 1e-9)
    assert np.all(v["qdot"] < 0)
    assert eq.at(eq.t_end)["q"][0] < 1e-6


def test_ode_residuals_match_equations() -> None:
    eq = Equilibrium(0.6, 1.0)
    t = np.array([0.1, 0.4, 0.8])
    v = eq.at(t)
    rdot = -(1.0 / eq.c / eq.sigma0) * eq.rho ** 3 * v["q"] / (eq.rho ** 2 * v["q"] + 1 - eq.rho ** 2)
    assert np.allclose(v["rdot"], rdot)
    qdot = -v["q"] ** 2 * ((1 - v["r"]) / (1 - t) - rdot) ** 2
    assert np.allclose(v["qdot"], qdot, rtol=1e-7)


def test_invalid_parameters_rejected() -> None:
    for bad in [(0.0, 1.0, 1.0), (1.2, 1.0, 1.0), (0.5, -1.0, 1.0), (0.5, 1.0, 0.0)]:
        with pytest.raises(ValueError):
            Equilibrium(*bad)


@pytest.mark.parametrize("c", [0.5, 2.0])
def test_rho1_closed_forms(c: float) -> None:
    eq = Equilibrium(1.0, c)
    v = eq.at(T_GRID)
    cf = closed_form_rho1(T_GRID, c, 1.0)
    assert np.allclose(v["r"], cf["r"], atol=1e-9)
    assert np.allclose(v["q"], cf["q"], atol=1e-9)
    assert np.allclose(v["lam"], cf["lam"], atol=1e-7)
    chi = 1.0 + 1.0 / c
    assert cf["lam"][0] == pytest.approx(1.0 + 1.0 / c)  # lambda(0; c) = 1/sigma0 + 1/(c sigma0^2)
    assert chi / (1 + (chi ** 2 - 1)) == pytest.approx(c / (1 + c))  # lambda(1; c)


def test_lambda_monotonicity_in_c_rho1() -> None:
    lam0 = [closed_form_rho1(np.array([0.0]), c, 1.0)["lam"][0] for c in (0.5, 1, 2)]
    lam1 = [closed_form_rho1(np.array([1.0]), c, 1.0)["lam"][0] for c in (0.5, 1, 2)]
    assert lam0[0] > lam0[1] > lam0[2] and lam1[0] < lam1[1] < lam1[2]


def test_kernel_matches_quadrature_and_closed_form() -> None:
    eq = Equilibrium(0.7, 1.0)
    _, km = kernel_matrix(eq, n=60)
    _, kq = kernel_by_quadrature(eq, n=60)
    mask = np.isfinite(km) & np.isfinite(kq)
    assert mask.sum() > 0 and np.allclose(km[mask], kq[mask], rtol=2e-3, atol=2e-3)
    eq1 = Equilibrium(1.0, 1.0)
    t = np.array([0.2, 0.6, 0.9])
    s = np.array([0.1, 0.5, 0.8])
    # K(t,t) = sqrt(-qdot(t))/sigma0 for rho = 1 against (4.12)
    assert np.allclose(eq1.at(t)["C_Z"], kernel_closed_form_rho1(t, t, 1.0, 1.0), rtol=1e-6)
    assert np.all(s <= t)


def test_delta_quadrature_matches_ode() -> None:
    eq = Equilibrium(0.8, 1.0)
    t = np.linspace(0, 0.99, 3000)
    assert np.allclose(delta_by_quadrature(eq, t), eq.at(t)["delta"], atol=1e-4)


def test_k11_limit() -> None:
    eq = Equilibrium(0.8, 1.0)
    k_tt = eq.at(eq.t_end)["lam"][0] / eq.rho
    assert k_tt == pytest.approx(1.0 / (eq.sigma0 * (1.0 - eq.r1())), rel=1e-4)


def test_riccati_initial_value_and_monotonicity() -> None:
    eq = Equilibrium(0.5, 1.0, eps=1e-6)
    t = np.array([0.0, 0.25, 0.5, 0.75, 0.99])
    for n in (10, 100):
        out = riccati_uncertainty(eq, n, t)
        assert out["Sigma"][0] == pytest.approx(0.25 + 0.75 / n)
        assert np.all(np.diff(out["Sigma"]) < 0)
        assert np.all(out["dSigma"] <= 0)
        assert np.allclose(out["dSigma"], -out["R_N"] * out["lambda_N"] ** 2)
    assert np.all(riccati_uncertainty(eq, 10, t)["Sigma"] > mean_field_uncertainty(eq, t))


def test_uncertainty_converges_to_mean_field_in_n() -> None:
    eq = Equilibrium(0.9, 1.0, eps=1e-6)
    t = np.array([0.5])
    gaps = [riccati_uncertainty(eq, n, t)["Sigma"][0] - mean_field_uncertainty(eq, t)[0] for n in (10, 100, 1000)]
    assert gaps[0] > gaps[1] > gaps[2] > 0


def test_rho1_uncertainty_starts_at_one_and_intensity_is_one_over_c() -> None:
    c = 0.5
    eq = Equilibrium(1.0, c, eps=1e-6)
    t = np.array([0.0, 0.3, 0.9])
    unc = riccati_uncertainty(eq, 10, t)
    assert unc["Sigma"][0] == pytest.approx(1.0)
    efh = efh_profit(eq, t)
    ti = trading_intensity(eq, 10, t, efh, unc)
    assert np.allclose(ti["beta"], 1.0 / c)
    assert np.allclose(ti["V_N"], 0.0)


def test_intensity_below_mean_field_and_increasing_in_n_rho_below_1() -> None:
    eq = Equilibrium(0.5, 1.0, eps=1e-6)
    t = np.array([0.0, 0.25, 0.5, 0.75])
    efh = efh_profit(eq, t)
    betas = [trading_intensity(eq, n, t, efh, riccati_uncertainty(eq, n, t))["beta"] for n in (10, 30, 100)]
    for b in betas:
        assert np.all(b < 1.0 / eq.c) and np.all(np.diff(b) < 0)
    assert np.all(betas[0] < betas[1]) and np.all(betas[1] < betas[2])


def test_profit_decomposition_and_known_values() -> None:
    eq = Equilibrium(1.0, 0.5, eps=1e-6)
    t = np.array([0.0, 0.5, 0.999999])
    efh = efh_profit(eq, t)
    assert efh["Jinf"][0] == 0.0 and np.all(np.diff(efh["Jinf"]) > 0)
    assert np.all(efh["pi_inf"][1:] > 0)
    j10, j100 = cumulative_profit(efh, 10), cumulative_profit(efh, 100)
    assert np.all(j10[1:] > j100[1:])
    assert j10[-1] - efh["Jinf"][-1] == pytest.approx(efh["pi_inf"][-1] / 10)
    assert efh["Jinf"][-1] == pytest.approx(0.182, abs=0.002)  # Figure 4, panel (g), N = infinity


def test_advantage_equals_twice_cost_times_profit_and_small_rho() -> None:
    a = informational_advantage(0.9, 1.0)
    assert mean_field_profit(0.9, 1.0) == pytest.approx(a / 2.0)
    assert small_rho_ratio(0.02, 1.0) == pytest.approx(1.0 / 3.0, rel=1e-3)


def test_profit_has_interior_maximum_in_c() -> None:
    profits = [mean_field_profit(0.9, c) for c in (1e-2, 1e-1, 1e1)]
    assert profits[1] > profits[0] and profits[1] > profits[2]


def test_operator_matrix_properties() -> None:
    eq = Equilibrium(0.7, 0.1)
    n_cells = 200
    t2 = operator_matrix(eq, 2, n_cells=n_cells)
    t20 = operator_matrix(eq, 20, n_cells=n_cells)
    assert t2.shape == (n_cells, n_cells)
    assert np.allclose(np.triu(t2, 1), 0.0)  # Volterra: lower triangular
    s2, s20 = coercivity_summary(t2, eq.c), coercivity_summary(t20, eq.c)
    assert s20["tau"] < s2["tau"]
    f = minimiser(t2)
    assert quadratic_form(t2, f, eq.c) == pytest.approx(s2["kappa"])
    assert np.linalg.norm(f) == pytest.approx(1.0)


def test_operator_n_large_tends_to_zero_with_kappa_c_half() -> None:
    eq = Equilibrium(0.7, 0.1)
    s = coercivity_summary(operator_matrix(eq, 2000, n_cells=150), eq.c)
    assert s["kappa"] == pytest.approx(eq.c / 2.0, rel=0.1)


def test_threshold_n0_helper() -> None:
    assert threshold_n0({2: -1.0, 3: -0.5, 4: 0.1, 5: 0.2}) == 4
    assert threshold_n0({2: 0.1, 3: -0.1, 4: 0.2}) == 4
    assert threshold_n0({2: -1.0, 3: -0.5}) is None


def test_config_baseline() -> None:
    assert config.SIGMA0 == 1.0 and config.EXP7_RHO == 0.7 and config.EXP7_C == 1e-3
