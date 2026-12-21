"""Unit tests of the equilibrium ODE system (4.1)-(4.2), the kernel (4.5) and the Corollary 4.4 closed forms."""

import numpy as np
import pytest

from src.equilibrium import (Equilibrium, closed_form_rho1, kernel_closed_form_rho1, kernel_matrix, time_grid,
                             validate_params)


@pytest.mark.parametrize("rho,c,sigma0", [(0.3, 0.1, 1.0), (0.5, 1.0, 1.0), (0.9, 2.0, 0.5), (1.0, 10.0, 2.0)])
def test_proposition_a4_bounds(rho, c, sigma0):
    eq = Equilibrium(rho, c, sigma0, eps=1e-8)
    t = time_grid(1e-8)
    v = eq.at(t)
    assert v["q"][0] == pytest.approx(1.0) and v["r"][0] == pytest.approx(0.0)
    assert np.all(np.diff(v["q"]) < 0)
    assert np.all(v["q"] <= 1.0 - t + 1e-12)
    assert v["q"][-1] < 1e-6
    assert v["r"].max() <= 1e-12
    assert v["r"].min() >= -rho ** 3 / (c * sigma0) - 1e-12


def test_rho_one_closed_form():
    c, s0 = 0.5, 1.0
    eq = Equilibrium(1.0, c, s0, eps=1e-8)
    t = np.linspace(0.0, 0.999, 50)
    v, cf = eq.at(t), closed_form_rho1(t, c, s0)
    np.testing.assert_allclose(v["r"], cf["r"], atol=1e-8)
    np.testing.assert_allclose(v["q"], cf["q"], atol=1e-8)


def test_rho_one_kernel_closed_form():
    eq = Equilibrium(1.0, 1.0, 1.0, eps=1e-8)
    grid, k = kernel_matrix(eq, n=60)
    kcf = kernel_closed_form_rho1(grid[:, None], grid[None, :], 1.0, 1.0)
    mask = np.tril(np.ones_like(k, dtype=bool))
    np.testing.assert_allclose(k[mask], kcf[mask], rtol=1e-5)


def test_kernel_end_value():
    eq = Equilibrium(0.7, 1.0, 1.0, eps=1e-8)
    assert eq.at(eq.t_end)["C_Z"][0] == pytest.approx(1.0 / (1.0 - eq.r1()), rel=1e-3)


def test_depth_rho_one_endpoints():
    c = 2.0
    eq = Equilibrium(1.0, c, 1.0, eps=1e-8)
    lam = eq.at(np.array([0.0, eq.t_end]))["lam"]
    assert lam[0] == pytest.approx(1.0 + 1.0 / c, rel=1e-6)
    assert lam[1] == pytest.approx(c / (1.0 + c), rel=1e-3)


@pytest.mark.parametrize("args", [(0.0, 1.0, 1.0), (1.1, 1.0, 1.0), (0.5, -1.0, 1.0), (0.5, 1.0, 0.0)])
def test_invalid_parameters_rejected(args):
    with pytest.raises(ValueError):
        validate_params(*args)
