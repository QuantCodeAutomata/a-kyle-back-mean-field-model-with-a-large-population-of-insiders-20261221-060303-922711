"""Unit tests of the closed-loop price-impact operator T_N (Section 6.2.1)."""

import numpy as np
import pytest

from src.coercivity import (cell_nodes, coercivity_summary, minimiser, operator_matrix, quadratic_form,
                            threshold_n0)
from src.equilibrium import Equilibrium


def test_cell_nodes_increasing_and_bounded():
    nd = cell_nodes(300, 1e-6, 1.0)
    assert len(nd) == 301 and nd[0] == 0.0 and nd[-1] == pytest.approx(1 - 1e-6)
    assert np.all(np.diff(nd) > 0)


def test_operator_is_lower_triangular_causal():
    eq = Equilibrium(0.7, 1e-2, 1.0, eps=1e-6)
    t_mat = operator_matrix(eq, 5, 120)
    assert np.allclose(np.triu(t_mat, 1), 0.0)


def test_open_loop_limit_matches_direct_quadrature():
    # For N -> infinity-free check: with k* = 0 the operator reduces to rho * int K f / N, which is linear in 1/N.
    eq = Equilibrium(0.7, 1e9, 1.0, eps=1e-6)
    a, b = operator_matrix(eq, 2, 200), operator_matrix(eq, 4, 200)
    np.testing.assert_allclose(a * 0.5, b, atol=1e-6 * np.abs(a).max())


def test_norm_scales_like_one_over_n():
    eq = Equilibrium(0.7, 1e-2, 1.0, eps=1e-6)
    tau = {n: coercivity_summary(operator_matrix(eq, n, 200), 1e-2)["tau"] for n in (10, 40)}
    assert tau[10] * 10 == pytest.approx(tau[40] * 40, rel=0.5)
    assert tau[40] < tau[10]


def test_negative_quadratic_form_at_minimiser_when_not_coercive():
    eq = Equilibrium(0.7, 1e-3, 1.0, eps=1e-6)
    t_mat = operator_matrix(eq, 3, 400)
    s = coercivity_summary(t_mat, 1e-3)
    assert s["kappa"] < 0
    assert quadratic_form(t_mat, minimiser(t_mat), 1e-3) == pytest.approx(s["kappa"])


def test_threshold_n0():
    assert threshold_n0({2: -1.0, 3: -0.1, 4: 0.1, 5: 0.2}) == 4
    assert threshold_n0({2: 1.0, 3: -0.1, 4: 0.1}) == 4
    assert threshold_n0({2: -1.0}) is None
