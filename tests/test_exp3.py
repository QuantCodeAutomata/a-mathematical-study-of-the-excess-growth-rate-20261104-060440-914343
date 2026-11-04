"""Integration test for exp/exp3.py: Campbell's measure / Section 2.3."""
from __future__ import annotations

import pytest

from exp.exp3 import run


@pytest.fixture(scope="module")
def exp3_results() -> dict:
    return run()


def test_exp3_all_properties_verified(exp3_results: dict) -> None:
    assert exp3_results["all_properties_verified"] is True


def test_exp3_both_D_values_present(exp3_results: dict) -> None:
    assert "D=2" in exp3_results
    assert "D=4" in exp3_results


def test_exp3_identity_check_passed_for_D2_and_D4(exp3_results: dict) -> None:
    assert exp3_results["D=2"]["identity"]["passed"] is True
    assert exp3_results["D=4"]["identity"]["passed"] is True


def test_exp3_shannon_and_max_limits_converge_for_D2_and_D4(exp3_results: dict) -> None:
    for D_key in ("D=2", "D=4"):
        assert exp3_results[D_key]["shannon_limit"]["converges"] is True
        assert exp3_results[D_key]["max_limit"]["converges"] is True
