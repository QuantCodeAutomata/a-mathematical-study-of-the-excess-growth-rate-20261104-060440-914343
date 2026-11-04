"""Integration test for exp/exp1.py: Definition 1.1 / Section 2.1 properties."""
from __future__ import annotations

import pytest

from exp.exp1 import run


@pytest.fixture(scope="module")
def exp1_results() -> dict:
    return run()


def test_exp1_all_properties_verified(exp1_results: dict) -> None:
    assert exp1_results["all_properties_verified"] is True


def test_exp1_permutation_invariance_passed(exp1_results: dict) -> None:
    assert exp1_results["permutation_invariance"]["passed"] is True


def test_exp1_numeraire_invariance_passed(exp1_results: dict) -> None:
    assert exp1_results["numeraire_invariance"]["passed"] is True


def test_exp1_nonnegativity_and_vanishing_passed(exp1_results: dict) -> None:
    sub = exp1_results["nonnegativity_and_vanishing"]
    assert sub["nonnegative"] is True
    assert sub["zero_on_constants_passed"] is True
