"""Tests for src/axioms_divergence.py (Characterization III, Section 3.3)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.axioms_divergence import (
    bregman_divergence,
    cross_entropy,
    exponential_concavity_second_derivative,
    fisher_rao_taylor_gap,
    logarithmic_divergence,
    logarithmic_divergence_cross_entropy_analytic,
    perturbation_invariance_gap,
    phi_cross_entropy,
    portfolio_map,
    quadratic_phi,
    quartic_phi,
    translation_invariance_gap,
)
from src.simplex_ops import as_array, excess_growth_rate_divergence

# Finite-difference checks below use h=1e-6 (central differences): the
# resulting error is amplified through log() and further differencing, so a
# looser tolerance of 1e-4 is used for those assertions.
FD_TOL = 1e-4

PI_3 = np.array([0.2, 0.3, 0.5])
Q_3 = np.array([0.5, 0.2, 0.3])
P_3 = np.array([0.3, 0.4, 0.3])


def _renyi_phi(pi: np.ndarray, alpha: float = 0.5) -> Callable[[np.ndarray], float]:
    """Example 3.18 pattern Renyi-type generator, not the cross-entropy of pi."""
    pi = as_array(pi)

    def phi(p: np.ndarray) -> float:
        p = as_array(p)
        return float(np.log(np.sum(pi * p ** (alpha - 1.0))) / (alpha - 1.0))

    return phi


def test_phi_cross_entropy_matches_cross_entropy_formula() -> None:
    phi = phi_cross_entropy(PI_3)
    assert abs(phi(P_3) - (-cross_entropy(PI_3, P_3))) < 1e-12


def test_logarithmic_divergence_analytic_equals_excess_growth_rate_divergence() -> None:
    analytic = logarithmic_divergence_cross_entropy_analytic(PI_3, Q_3, P_3)
    direct = excess_growth_rate_divergence(PI_3, Q_3, P_3)
    assert analytic == direct


def test_logarithmic_divergence_finite_difference_matches_analytic() -> None:
    phi = phi_cross_entropy(PI_3)
    fd_val = logarithmic_divergence(phi, Q_3, P_3, h=1e-6)
    analytic_val = logarithmic_divergence_cross_entropy_analytic(PI_3, Q_3, P_3)
    assert abs(fd_val - analytic_val) < FD_TOL


def test_exponential_concavity_is_nonpositive_for_cross_entropy_generator() -> None:
    phi = phi_cross_entropy(PI_3)
    p = np.array([0.3, 0.3, 0.4])
    v = np.array([0.1, -0.05, -0.05])
    second_derivative = exponential_concavity_second_derivative(phi, p, v)
    assert second_derivative < 1e-6  # small positive tolerance for FD truncation error


def test_perturbation_invariance_holds_for_cross_entropy_generator() -> None:
    phi = phi_cross_entropy(PI_3)
    h_vec = np.array([0.4, 0.3, 0.3])
    lhs, rhs = perturbation_invariance_gap(phi, P_3, Q_3, h_vec, h=1e-6)
    assert abs(lhs - rhs) < FD_TOL


def test_perturbation_invariance_fails_for_renyi_generator() -> None:
    phi = _renyi_phi(PI_3, alpha=0.5)
    h_vec = np.array([0.4, 0.3, 0.3])
    lhs, rhs = perturbation_invariance_gap(phi, P_3, Q_3, h_vec, h=1e-6)
    assert abs(lhs - rhs) > 1e-3


def test_portfolio_map_recovers_pi_itself() -> None:
    phi = phi_cross_entropy(PI_3)
    pi_of_p = portfolio_map(phi, P_3, h=1e-6)
    assert np.allclose(pi_of_p, PI_3, atol=FD_TOL)


def test_translation_invariance_holds_for_quadratic_phi() -> None:
    rng = np.random.default_rng(0)
    M = rng.normal(size=(3, 3))
    A = M @ M.T + 0.1 * np.eye(3)
    phi = quadratic_phi(A)
    y = np.array([1.0, -1.0, 0.5])
    x = np.array([0.2, 0.1, -0.3])
    z = np.array([0.5, 0.5, 0.5])
    lhs, rhs = translation_invariance_gap(phi, y, x, z, h=1e-6)
    # Central FD of a quadratic form has zero truncation error (3rd derivative is 0).
    assert abs(lhs - rhs) < 1e-6


def test_translation_invariance_fails_for_quartic_phi() -> None:
    y = np.array([1.0, -1.0, 0.5])
    x = np.array([0.2, 0.1, -0.3])
    z = np.array([0.5, 0.5, 0.5])
    lhs, rhs = translation_invariance_gap(quartic_phi, y, x, z, h=1e-6)
    assert abs(lhs - rhs) > 1e-3


def test_bregman_divergence_quadratic_matches_closed_form() -> None:
    A = np.eye(3)
    phi = quadratic_phi(A)
    y = np.array([1.0, 2.0, 3.0])
    x = np.array([0.5, 0.5, 0.5])
    # For phi(x)=0.5 x^T A x, B_phi(y||x) = 0.5 (y-x)^T A (y-x) exactly.
    expected = 0.5 * (y - x) @ A @ (y - x)
    assert abs(bregman_divergence(phi, y, x, h=1e-6) - expected) < 1e-6


def test_fisher_rao_taylor_relative_error_shrinks_with_t() -> None:
    p = np.array([0.3, 0.3, 0.4])
    v = np.array([0.1, -0.06, -0.04])
    exact_large, approx_large = fisher_rao_taylor_gap(p, p, v, 1e-3)
    exact_small, approx_small = fisher_rao_taylor_gap(p, p, v, 1e-4)
    rel_err_large = abs(exact_large - approx_large) / abs(exact_large)
    rel_err_small = abs(exact_small - approx_small) / abs(exact_small)
    assert rel_err_small < rel_err_large
