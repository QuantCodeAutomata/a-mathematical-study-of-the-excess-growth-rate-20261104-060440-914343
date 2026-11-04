"""Tests for src/axioms_entropy.py: Lemma 3.5, axioms (A1)-(A5) for Gamma, and
the two counterexamples (variance functional, entropy-augmented functional).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.axioms_entropy import (
    entropy_augmented_chain_rule_sides,
    entropy_augmented_vanishes_on_constants,
    lemma_3_5_identity,
    permutation_invariant,
    vanishes_on_constants,
    variance_chain_rule_sides,
)
from src.simplex_ops import shannon_entropy


# --- Lemma 3.5: Gamma(pi, r) = H(pi || pi (+)_pi r) ----------------------------

def test_lemma_3_5_identity_matches_explicit_example() -> None:
    pi = np.array([0.3, 0.3, 0.4])
    r = np.array([0.1, -0.2, 0.05])
    lhs, rhs = lemma_3_5_identity(pi, r)
    assert lhs == pytest.approx(rhs, abs=1e-8)


def test_lemma_3_5_identity_matches_explicit_example_n2() -> None:
    pi = np.array([0.4, 0.6])
    r = np.array([0.2, -0.1])
    lhs, rhs = lemma_3_5_identity(pi, r)
    assert lhs == pytest.approx(rhs, abs=1e-8)


# --- (A1) permutation invariance and (A4) vanishing on constants --------------

def test_permutation_invariant_explicit() -> None:
    pi = np.array([0.2, 0.8])
    R = np.array([1.1, 0.9])
    sigma = np.array([1, 0])
    lhs, rhs = permutation_invariant(pi, R, sigma)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_permutation_invariant_explicit_n3() -> None:
    pi = np.array([0.2, 0.3, 0.5])
    R = np.array([1.1, 0.9, 1.3])
    sigma = np.array([2, 0, 1])
    lhs, rhs = permutation_invariant(pi, R, sigma)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_vanishes_on_constants_explicit() -> None:
    pi = np.array([0.5, 0.5])
    assert vanishes_on_constants(pi, 2) == pytest.approx(0.0, abs=1e-12)

    pi3 = np.array([0.2, 0.3, 0.5])
    assert vanishes_on_constants(pi3, 3) == pytest.approx(0.0, abs=1e-12)


# --- Counterexample 1: Var_pi(r) and the chain rule ---------------------------

def test_variance_chain_rule_sides_on_explicit_composite_example() -> None:
    """Counterexample 1 (Section 3.1): Var_pi(r) fails the chain rule (A5).

    The right-hand side uses the group-level aggregate log<p,R> required by
    equation (2.7), not the group arithmetic mean of r; with that aggregate
    the two sides of the candidate chain rule disagree in general (they
    would coincide only if the sub-portfolio excess growth rates Gamma(p^i,
    R^i) happened to cancel exactly), demonstrating that the chain rule is
    not an identity for the variance functional.
    """
    pi = np.array([0.4, 0.6])
    p_list = [np.array([0.5, 0.5]), np.array([0.3, 0.7])]
    r_list = [np.array([0.1, -0.1]), np.array([0.2, -0.3])]
    lhs, rhs = variance_chain_rule_sides(pi, p_list, r_list)
    assert abs(lhs - rhs) > 1e-6


def test_variance_chain_rule_sides_gap_is_generically_nonzero_randomized() -> None:
    """The chain-rule gap for Var_pi(r) is generically nonzero across random inputs."""
    rng = np.random.default_rng(7)
    gaps = []
    for _ in range(10):
        pi = rng.dirichlet(np.ones(2))
        p_list = [rng.dirichlet(np.ones(2)) for _ in range(2)]
        r_list = [rng.normal(size=2) for _ in range(2)]
        lhs, rhs = variance_chain_rule_sides(pi, p_list, r_list)
        gaps.append(abs(lhs - rhs))
    assert max(gaps) > 1e-3


# --- Counterexample 2: g_hat = c*Gamma + c*H(pi) ------------------------------

def test_entropy_augmented_chain_rule_holds_while_vanishing_fails() -> None:
    """g_hat satisfies the chain rule (A5) exactly, but fails (A4) since H(pi) != 0."""
    c = 2.0
    pi = np.array([0.3, 0.7])  # not uniform, so H(pi) != 0
    assert shannon_entropy(pi) != pytest.approx(0.0, abs=1e-6)

    p_list = [np.array([0.5, 0.5]), np.array([0.4, 0.6])]
    R_list = [np.array([1.1, 0.9]), np.array([1.2, 0.8])]
    lhs, rhs = entropy_augmented_chain_rule_sides(c, pi, p_list, R_list)
    assert lhs == pytest.approx(rhs, abs=1e-8)

    vanish_val = entropy_augmented_vanishes_on_constants(c, pi, 2)
    assert abs(vanish_val) > 1e-6
    assert vanish_val == pytest.approx(c * shannon_entropy(pi), abs=1e-10)
