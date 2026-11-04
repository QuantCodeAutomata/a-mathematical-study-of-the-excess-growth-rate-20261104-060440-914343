"""Integration test for exp/exp5.py: Characterization I / Section 3.1."""
from __future__ import annotations

import pytest

from exp.exp5 import run


@pytest.fixture(scope="module")
def exp5_results() -> dict:
    return run()


def test_exp5_all_properties_verified(exp5_results: dict) -> None:
    assert exp5_results["all_properties_verified"] is True


def test_exp5_lemma_3_5_passed(exp5_results: dict) -> None:
    assert exp5_results["lemma_3_5"]["passed"] is True


def test_exp5_gamma_satisfies_A1_A4_passed(exp5_results: dict) -> None:
    assert exp5_results["gamma_satisfies_A1_A4"]["passed"] is True


def test_exp5_entropy_augmented_counterexample_passed(exp5_results: dict) -> None:
    assert exp5_results["entropy_augmented_counterexample_A4_necessary"]["passed"] is True
