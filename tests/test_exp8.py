"""Tests for exp/exp8.py (deterministic optimization of the excess growth rate)."""
from __future__ import annotations

import numpy as np

from exp.exp8 import check_proposition_4_4, check_theorem_4_2, run


def test_exp8_run_all_properties_verified() -> None:
    results = run()
    assert results["all_properties_verified"] is True


def test_exp8_theorem_4_2_check_detects_support_on_argmax_argmin() -> None:
    results = check_theorem_4_2((( -1.0, -0.3, 0.2, 0.6, 1.2),))
    entry = results["per_vector"][0]
    assert entry["closed_form_support_correct"] is True
    assert entry["passed"] is True


def test_exp8_proposition_4_4_tilts_toward_highest_return_asset() -> None:
    r = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    results = check_proposition_4_4(r, (1.0, 2.0))
    for entry in results["per_lambda"]:
        assert entry["q_star_tilts_more_toward_argmax"] is True
    assert results["passed"] is True
