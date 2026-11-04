"""Integration test for exp/exp2.py: Helmholtz free energy / Section 2.2."""
from __future__ import annotations

import pytest

from exp.exp2 import run


@pytest.fixture(scope="module")
def exp2_results() -> dict:
    return run()


def test_exp2_all_properties_verified(exp2_results: dict) -> None:
    assert exp2_results["all_properties_verified"] is True


def test_exp2_helmholtz_identity_passed(exp2_results: dict) -> None:
    assert exp2_results["helmholtz_identity"]["passed"] is True


def test_exp2_variational_representation_passed(exp2_results: dict) -> None:
    assert exp2_results["variational_representation"]["passed"] is True


def test_exp2_gibbs_variational_principle_passed(exp2_results: dict) -> None:
    assert exp2_results["gibbs_variational_principle"]["passed"] is True
