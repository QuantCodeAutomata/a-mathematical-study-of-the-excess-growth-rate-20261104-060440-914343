"""Tests for src/information_theory.py: Helmholtz free energy, the Gibbs
distribution, the optimal tilt, and Campbell's measure of code length.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.information_theory import (
    average_energy,
    campbell_gap_via_gamma,
    campbell_measure,
    gamma_from_energy,
    gibbs_distribution,
    helmholtz_free_energy,
    optimal_tilt,
    shannon_code_length,
)


# --- Gamma = beta * (U - A) ----------------------------------------------------

def test_gamma_equals_beta_times_U_minus_A_explicit() -> None:
    pi = np.array([0.3, 0.3, 0.4])
    E = np.array([1.0, 2.0, 0.5])
    beta = 0.7
    gamma_val = gamma_from_energy(pi, E, beta)
    U = average_energy(pi, E)
    A = helmholtz_free_energy(pi, E, beta)
    assert gamma_val == pytest.approx(beta * (U - A), abs=1e-9)


def test_gamma_equals_beta_times_U_minus_A_explicit_n2() -> None:
    pi = np.array([0.4, 0.6])
    E = np.array([-1.0, 2.0])
    beta = 1.5
    gamma_val = gamma_from_energy(pi, E, beta)
    U = average_energy(pi, E)
    A = helmholtz_free_energy(pi, E, beta)
    assert gamma_val == pytest.approx(beta * (U - A), abs=1e-9)


# --- gibbs_distribution is a valid probability vector --------------------------

def test_gibbs_distribution_sums_to_one_and_is_nonnegative() -> None:
    pi = np.array([0.3, 0.3, 0.4])
    E = np.array([1.0, 2.0, 0.5])
    beta = 0.7
    p_star = gibbs_distribution(pi, E, beta)
    assert p_star.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p_star >= 0.0)


def test_gibbs_distribution_valid_probability_vector_negative_beta() -> None:
    pi = np.array([0.5, 0.5])
    E = np.array([0.2, -0.3])
    beta = -0.5
    p_star = gibbs_distribution(pi, E, beta)
    assert p_star.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(p_star >= 0.0)


# --- optimal_tilt matches a hand-derived softmax -------------------------------

def test_optimal_tilt_matches_hand_derived_softmax_tiny_example() -> None:
    pi = np.array([0.5, 0.5])
    r = np.array([0.0, 1.0])
    # p*_i = pi_i * e^{r_i} / sum_j pi_j * e^{r_j}, equation (2.20)/Proposition 2.8.
    unnorm = pi * np.exp(r)
    expected = unnorm / unnorm.sum()
    np.testing.assert_allclose(optimal_tilt(pi, r), expected, atol=1e-10)


def test_optimal_tilt_matches_hand_derived_softmax_nonuniform_pi() -> None:
    pi = np.array([0.2, 0.3, 0.5])
    r = np.array([1.0, -0.5, 0.2])
    unnorm = pi * np.exp(r)
    expected = unnorm / unnorm.sum()
    np.testing.assert_allclose(optimal_tilt(pi, r), expected, atol=1e-10)


# --- Campbell's measure limits as rho -> 0 and rho -> infinity ----------------

def test_campbell_measure_matches_shannon_code_length_as_rho_to_zero() -> None:
    pi = np.array([0.5, 0.3, 0.2])
    ell = np.array([1.0, 2.0, 3.0])
    D = 2.0
    S = shannon_code_length(pi, ell)
    L_small_rho = campbell_measure(pi, ell, D, 1e-6)
    assert L_small_rho == pytest.approx(S, abs=1e-3)


def test_campbell_measure_matches_max_ell_as_rho_to_infinity() -> None:
    pi = np.array([0.5, 0.3, 0.2])
    ell = np.array([1.0, 2.0, 3.0])
    D = 2.0
    L_large_rho = campbell_measure(pi, ell, D, 1e4)
    assert L_large_rho == pytest.approx(float(np.max(ell)), abs=1e-2)


# --- campbell_gap_via_gamma equals the direct gap exactly ----------------------

@pytest.mark.parametrize("D", [2.0, 4.0])
@pytest.mark.parametrize("rho", [0.1, 1.0, 10.0])
def test_campbell_gap_via_gamma_equals_direct_gap(D: float, rho: float) -> None:
    pi = np.array([0.5, 0.3, 0.2])
    ell = np.array([1.0, 2.0, 3.0])
    direct_gap = campbell_measure(pi, ell, D, rho) - shannon_code_length(pi, ell)
    gap_via_gamma = campbell_gap_via_gamma(pi, ell, D, rho)
    assert gap_via_gamma == pytest.approx(direct_gap, abs=1e-9)
