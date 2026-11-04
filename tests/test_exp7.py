"""Tests for exp/exp7.py (Experiment 7: Characterization III, logarithmic divergence)."""
from __future__ import annotations

import numpy as np

from exp.exp7 import (
    check_cross_entropy_generator_matches_divergence,
    check_exponential_concavity,
    check_fisher_rao_taylor_expansion,
    check_perturbation_invariance,
    check_portfolio_map,
    check_translation_invariance_quadratic_vs_quartic,
    make_phi_renyi,
    run,
)
from src import config


def test_check_cross_entropy_generator_matches_divergence_passes() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_cross_entropy_generator_matches_divergence(rng)
    assert result["passed"] is True


def test_check_exponential_concavity_passes() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_exponential_concavity(rng)
    assert result["passed"] is True
    assert result["max_second_derivative"] < 1e-6


def test_check_perturbation_invariance_distinguishes_generators() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_perturbation_invariance(rng)
    assert result["cross_entropy_satisfies_perturbation_invariance"] is True
    assert result["renyi_fails_perturbation_invariance"] is True
    assert result["passed"] is True


def test_check_portfolio_map_passes() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_portfolio_map(rng)
    assert result["passed"] is True


def test_check_translation_invariance_distinguishes_quadratic_from_quartic() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_translation_invariance_quadratic_vs_quartic(rng)
    assert result["quadratic_satisfies_translation_invariance"] is True
    assert result["quartic_fails_translation_invariance"] is True
    assert result["passed"] is True


def test_check_fisher_rao_taylor_expansion_passes() -> None:
    rng = np.random.default_rng(config.EXP7_SEED)
    result = check_fisher_rao_taylor_expansion(rng)
    assert result["passed"] is True


def test_make_phi_renyi_is_callable_generator() -> None:
    pi = np.array([0.2, 0.3, 0.5])
    phi = make_phi_renyi(pi, alpha=0.5)
    value = phi(np.array([0.3, 0.3, 0.4]))
    assert isinstance(value, float)


def test_run_all_properties_verified() -> None:
    result = run()
    assert result["all_properties_verified"] is True
