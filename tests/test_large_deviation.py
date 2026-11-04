"""Tests for src/large_deviation.py: scaled Dirichlet sampling, the Aitchison
log-density, and the large-deviation rate-function gap of equation (2.33).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.large_deviation import (
    ldp_rate_gap,
    log_density_mu,
    sample_dirichlet,
    sample_scaled_dirichlet,
)


# --- sampling returns points on the simplex ------------------------------------

def test_sample_scaled_dirichlet_rows_sum_to_one() -> None:
    rng = np.random.default_rng(42)
    alpha = np.array([1.0, 2.0, 3.0])
    beta = np.array([1.0, 1.0, 1.0])
    Y = sample_scaled_dirichlet(alpha, beta, 100, rng)
    assert Y.shape == (100, 3)
    np.testing.assert_allclose(Y.sum(axis=1), np.ones(100), atol=1e-10)
    assert np.all(Y >= 0.0)


def test_sample_dirichlet_rows_sum_to_one() -> None:
    rng = np.random.default_rng(42)
    alpha = np.array([0.5, 1.5, 2.0, 1.0])
    Z = sample_dirichlet(alpha, 100, rng)
    assert Z.shape == (100, 4)
    np.testing.assert_allclose(Z.sum(axis=1), np.ones(100), atol=1e-10)
    assert np.all(Z >= 0.0)


# --- Lemma 2.12: scale invariance of SD(alpha, beta) in beta -------------------

def test_scaled_dirichlet_scale_invariance_of_beta_lemma_2_12() -> None:
    """SD(alpha,beta) and SD(alpha, c*beta) should have close sample means."""
    rng = np.random.default_rng(0)
    alpha = np.array([1.0, 2.0, 3.0])
    beta = np.array([1.0, 1.0, 1.0])
    c = 2.5
    size = 20000
    Y1 = sample_scaled_dirichlet(alpha, beta, size, rng)
    Y2 = sample_scaled_dirichlet(alpha, c * beta, size, rng)
    mean_diff = np.max(np.abs(Y1.mean(axis=0) - Y2.mean(axis=0)))
    assert mean_diff < 0.03


# --- log_density_mu -------------------------------------------------------------

def test_log_density_mu_finite_on_valid_input() -> None:
    pi = np.array([0.3, 0.3, 0.4])
    loc = np.array([1.0, 1.1, 0.9])
    y = np.array([0.33, 0.33, 0.34])
    val = log_density_mu(y, pi, loc, 0.3)
    assert isinstance(val, float)
    assert np.isfinite(val)


def test_log_density_mu_raises_on_degenerate_input_outside_support() -> None:
    """y_i = 0 for an i in supp(pi) violates supp(pi) subset supp(y/loc), as for excess_growth_rate."""
    pi = np.array([0.3, 0.3, 0.4])
    loc = np.array([1.0, 1.1, 0.9])
    y_degenerate = np.array([0.0, 0.5, 0.5])
    with pytest.raises(ValueError):
        log_density_mu(y_degenerate, pi, loc, 0.3)


# --- ldp_rate_gap depends only on (pi, sigma), not (x, y), eq. (2.33) ----------

def test_ldp_rate_gap_independent_of_x_y_for_fixed_pi_sigma() -> None:
    pi = np.array([0.3, 0.3, 0.4])
    sigma = 0.2
    pairs = [
        (np.array([0.3, 0.4, 0.3]), np.array([0.2, 0.5, 0.3])),
        (np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.8])),
        (np.array([0.2, 0.2, 0.6]), np.array([0.6, 0.2, 0.2])),
    ]
    gaps = [ldp_rate_gap(pi, x, y, sigma) for x, y in pairs]
    for g in gaps[1:]:
        assert g == pytest.approx(gaps[0], abs=1e-6)
