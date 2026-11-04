"""Integration test for exp/exp4.py: scaled Dirichlet LDP / Section 2.4."""
from __future__ import annotations

import pytest

from exp.exp4 import run


@pytest.fixture(scope="module")
def exp4_results() -> dict:
    return run()


def test_exp4_all_properties_verified(exp4_results: dict) -> None:
    assert exp4_results["all_properties_verified"] is True


def test_exp4_lemma_2_12_scale_invariance_passed(exp4_results: dict) -> None:
    assert exp4_results["lemma_2_12_scale_invariance"]["passed"] is True


def test_exp4_ldp_limit_passed(exp4_results: dict) -> None:
    assert exp4_results["ldp_limit"]["passed"] is True
