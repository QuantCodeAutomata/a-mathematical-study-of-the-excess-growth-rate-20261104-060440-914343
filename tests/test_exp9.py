"""Tests for exp/exp9.py (expected excess growth rate maximization)."""
from __future__ import annotations

import numpy as np

from exp.exp9 import build_models, check_model, run


def test_exp9_run_all_properties_verified() -> None:
    results = run()
    assert results["all_properties_verified"] is True


def test_exp9_constant_mean_model_pi_star_matches_pi_G() -> None:
    rng = np.random.default_rng(123)
    models = build_models(rng)
    spec = models["constant_mean"]
    result = check_model("constant_mean", spec["m"], spec["cov"], rng)
    assert result["remark_4_9_agreement_passed"] is True
    assert result["constant_mean_pi_star_vs_pi_G_max_abs_diff"] < 0.1


def test_exp9_correlated_model_pi_star_differs_from_pi_G_with_lower_exposure() -> None:
    rng = np.random.default_rng(456)
    models = build_models(rng)
    spec = models["correlated"]
    result = check_model("correlated", spec["m"], spec["cov"], rng)
    assert result["remark_4_9_lower_exposure_passed"] is True
    pi_star = np.array(result["pi_star"])
    pi_G = np.array(result["pi_G"])
    assert np.max(np.abs(pi_star - pi_G)) > 1e-3
