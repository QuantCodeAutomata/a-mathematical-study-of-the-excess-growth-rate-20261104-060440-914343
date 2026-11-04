"""Tests for exp/exp6.py (Experiment 6: Characterization II via the Jensen gap)."""
from __future__ import annotations

import numpy as np

from exp.exp6 import (
    check_condition_D2_vanishing,
    check_condition_D3_numeraire,
    check_condition_D4_affine,
    check_cauchy_equation_step,
    check_log_generator_equals_excess_growth_rate,
    check_non_log_generators_do_not_reduce,
    check_proposition_3_13_unweighted_exponential_mean,
    run,
)
from src import config


def test_check_log_generator_equals_excess_growth_rate_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_log_generator_equals_excess_growth_rate(rng)
    assert result["passed"] is True
    assert result["max_abs_diff"] < 1e-9


def test_check_non_log_generators_do_not_reduce_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_non_log_generators_do_not_reduce(rng)
    assert result["passed"] is True


def test_check_condition_D2_vanishing_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_condition_D2_vanishing(rng)
    assert result["passed"] is True


def test_check_condition_D3_numeraire_distinguishes_log_from_others() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_condition_D3_numeraire(rng)
    assert result["log_satisfies_D3"] is True
    assert result["square_fails_D3"] is True
    assert result["sqrt_fails_D3"] is True
    assert result["passed"] is True


def test_check_condition_D4_affine_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_condition_D4_affine(rng)
    assert result["passed"] is True


def test_check_cauchy_equation_step_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_cauchy_equation_step(rng)
    assert result["passed"] is True


def test_check_proposition_3_13_passes() -> None:
    rng = np.random.default_rng(config.EXP6_SEED)
    result = check_proposition_3_13_unweighted_exponential_mean(rng)
    assert result["passed"] is True


def test_run_all_properties_verified() -> None:
    result = run()
    assert result["all_properties_verified"] is True
