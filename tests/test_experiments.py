"""Integration tests of the experiment workflows on reduced configurations (no market data is used)."""

import numpy as np
import pytest

from exp.exp1_equilibrium import check_closed_form, check_properties
from src import config
from src.panels import panel
from src.paper_reference import FIG1_DEPTH


def test_exp1_properties_all_pass():
    out = check_properties(0.7, 1.0, 1.0)
    for key in ("q_strictly_decreasing", "q_le_1_minus_t", "r_nonpositive", "r_above_lower_bound",
                "K_finite_positive"):
        assert out[key], key
    assert out["K11_relative_error"] < 1e-3


def test_exp1_closed_form_rho1():
    out = check_closed_form(1.0, 1.0)
    assert out["max_abs_err_r"] < 1e-7 and out["max_abs_err_q"] < 1e-7


@pytest.mark.parametrize("key", [(0.5, 0.5), (1.0, 1.0)])
def test_panel_depth_within_figure_resolution(key):
    p = panel(key[0], key[1], config.T_TABLE_FIG1_3, n_list=[10])
    assert np.abs(p["depth"] - FIG1_DEPTH[key]).max() < 0.1
    assert np.all(p["Sigma"][10] >= p["Sigma"][np.inf] - 1e-9)
