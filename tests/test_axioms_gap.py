"""Tests for src/axioms_gap.py (Characterization II, Section 3.2, Theorem 3.12)."""
from __future__ import annotations

import numpy as np

from src.axioms_gap import (
    cauchy_check,
    condition_D2_vanishing,
    condition_D3_numeraire,
    constant_mean_set_affine_check,
    difference_scale_invariance_check,
    gap_function,
    k_alpha,
    phi_log,
    phi_sqrt,
    phi_square,
    sample_constant_mean_simplex_points,
    unweighted_exponential_mean,
)
from src.simplex_ops import excess_growth_rate

PI_3 = np.array([0.2, 0.3, 0.5])
R_3 = np.array([1.1, 0.9, 1.05])


def test_gap_function_log_equals_excess_growth_rate() -> None:
    g_val = gap_function(phi_log, PI_3, R_3)
    gamma_val = excess_growth_rate(PI_3, R_3)
    assert abs(g_val - gamma_val) < 1e-12


def test_gap_function_non_log_generators_differ_from_excess_growth_rate() -> None:
    gamma_val = excess_growth_rate(PI_3, R_3)
    g_square = gap_function(phi_square, PI_3, R_3)
    g_sqrt = gap_function(phi_sqrt, PI_3, R_3)
    assert abs(g_square - gamma_val) > 1e-3
    assert abs(g_sqrt - gamma_val) > 1e-3


def test_condition_D2_vanishing_holds_for_log() -> None:
    assert abs(condition_D2_vanishing(phi_log, n=4)) < 1e-12


def test_condition_D3_numeraire_holds_for_log() -> None:
    for alpha in (0.3, 0.7, 1.5, 2.5):
        g_r, g_alpha_r = condition_D3_numeraire(phi_log, PI_3, R_3, alpha)
        assert abs(g_r - g_alpha_r) < 1e-12


def test_condition_D3_numeraire_fails_for_square_and_sqrt() -> None:
    # A wider-spread R than R_3 is used here so the mismatch is unambiguously
    # large for phi_sqrt too (phi_sqrt's gap is small when R is nearly constant).
    R_wide = np.array([0.5, 1.0, 2.0])
    for phi in (phi_square, phi_sqrt):
        max_abs_diff = 0.0
        for alpha in (0.3, 0.7, 1.5, 2.5):
            g_r, g_alpha_r = condition_D3_numeraire(phi, PI_3, R_wide, alpha)
            max_abs_diff = max(max_abs_diff, abs(g_r - g_alpha_r))
        assert max_abs_diff > 1e-3


def test_condition_D4_affine_fit_small_residual_for_log() -> None:
    rng = np.random.default_rng(0)
    R = np.array([1.2, 0.8, 1.5])
    mean = 1.1
    pi_samples = sample_constant_mean_simplex_points(R, mean, 30, rng)
    assert len(pi_samples) >= 10
    g_values = constant_mean_set_affine_check(phi_log, R, mean, pi_samples)
    pi_matrix = np.array(pi_samples)
    design = np.column_stack([pi_matrix[:, :-1], np.ones(len(pi_samples))])
    coeffs, *_ = np.linalg.lstsq(design, g_values, rcond=None)
    residual = np.linalg.norm(g_values - design @ coeffs)
    g_scale = np.std(g_values) + 1e-12
    assert residual / (g_scale * np.sqrt(len(g_values))) < 1e-6


def test_k_alpha_is_constant_in_u_for_log_generator() -> None:
    """h(u)=log(u) gives k_alpha(u) = log(alpha*u)-log(u) = log(alpha), independent of u
    (the degenerate affine-in-u case used in the Cauchy-equation derivation, page 25-26)."""

    def h(u: np.ndarray) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return phi_log(u) - phi_log(np.array([1.0]))[0]

    alpha = 2.0
    us = np.array([0.5, 1.0, 1.7, 3.3])
    k_vals = k_alpha(h, alpha, us)
    assert np.allclose(k_vals, np.log(alpha), atol=1e-12)


def test_cauchy_equation_holds_for_linear_psi() -> None:
    x = np.array([1.0, -2.0, 3.5])
    y = np.array([0.5, 2.0, -1.0])
    psi = lambda t: 2.0 * t
    lhs, rhs = cauchy_check(psi, x, y)
    assert np.allclose(lhs, rhs, atol=1e-12)


def test_difference_scale_invariance_of_unweighted_exponential_mean() -> None:
    R = np.array([0.1, -0.3, 0.8, 1.2])
    c = 1.7
    lhs, rhs = difference_scale_invariance_check(R, c)
    assert abs(lhs - rhs) < 1e-12
    assert abs(unweighted_exponential_mean(R + c) - (unweighted_exponential_mean(R) + c)) < 1e-12
