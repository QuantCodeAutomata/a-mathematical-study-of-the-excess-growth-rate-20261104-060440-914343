"""Tests for src/simplex_ops.py: closure, perturbation, powering, the excess
growth rate Gamma, and the auxiliary entropy/variance functionals.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.simplex_ops import (
    chain_rule_sides,
    closure,
    excess_growth_rate,
    inverse,
    perturb,
    power,
    relative_entropy,
    shannon_entropy,
    variance_weighted,
)


# --- closure ----------------------------------------------------------------

def test_closure_normalizes_to_one_on_given_support_and_zeros_elsewhere() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    support = np.array([True, True, False, True])
    out = closure(x, support)
    total = x[support].sum()  # 1 + 2 + 4 = 7
    expected = np.array([1.0 / total, 2.0 / total, 0.0, 4.0 / total])
    np.testing.assert_allclose(out, expected)
    assert out[~support] == pytest.approx(0.0)
    assert out.sum() == pytest.approx(1.0)


def test_closure_defaults_to_support_of_x_when_no_support_given() -> None:
    x = np.array([0.0, 5.0, 15.0])
    out = closure(x)
    np.testing.assert_allclose(out, np.array([0.0, 0.25, 0.75]))
    assert out.sum() == pytest.approx(1.0)


# --- perturb / inverse / power group-like identities -------------------------

@pytest.mark.parametrize("x", [np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 8.0])])
def test_perturb_with_inverse_gives_uniform_point_on_shared_support(x: np.ndarray) -> None:
    """x (+) C[x^{-1}] = C[x * x^{-1}] = C[1,...,1], the uniform point (Section 2.1)."""
    result = perturb(x, inverse(x))
    uniform = np.full(len(x), 1.0 / len(x))
    np.testing.assert_allclose(result, uniform, atol=1e-12)


def test_power_one_equals_closure_and_power_minus_one_equals_inverse() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(power(1.0, x), closure(x))
    np.testing.assert_allclose(power(-1.0, x), inverse(x))


# --- excess_growth_rate: permutation invariance ------------------------------

def test_excess_growth_rate_permutation_invariant_explicit_n2() -> None:
    pi = np.array([0.3, 0.7])
    R = np.array([1.2, 0.8])
    sigma = np.array([1, 0])
    lhs = excess_growth_rate(pi, R)
    rhs = excess_growth_rate(pi[sigma], R[sigma])
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_excess_growth_rate_permutation_invariant_explicit_n3() -> None:
    pi = np.array([0.2, 0.3, 0.5])
    R = np.array([1.1, 0.9, 1.3])
    sigma = np.array([2, 0, 1])
    lhs = excess_growth_rate(pi, R)
    rhs = excess_growth_rate(pi[sigma], R[sigma])
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_excess_growth_rate_permutation_invariant_randomized() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 3, 5):
        for _ in range(50):
            pi = rng.dirichlet(np.ones(n))
            R = rng.uniform(0.3, 3.0, size=n)
            sigma = rng.permutation(n)
            lhs = excess_growth_rate(pi, R)
            rhs = excess_growth_rate(pi[sigma], R[sigma])
            assert lhs == pytest.approx(rhs, abs=1e-9)


# --- excess_growth_rate: numeraire invariance ---------------------------------

def test_excess_growth_rate_numeraire_invariant_explicit() -> None:
    pi = np.array([0.4, 0.6])
    R = np.array([1.1, 0.9])
    for a in (0.1, 1.0, 2.5, 10.0):
        assert excess_growth_rate(pi, R) == pytest.approx(excess_growth_rate(pi, a * R), abs=1e-12)


def test_excess_growth_rate_numeraire_invariant_randomized() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 3, 5):
        for _ in range(50):
            pi = rng.dirichlet(np.ones(n))
            R = rng.uniform(0.3, 3.0, size=n)
            a = rng.uniform(0.05, 20.0)
            assert excess_growth_rate(pi, R) == pytest.approx(excess_growth_rate(pi, a * R), abs=1e-9)


# --- excess_growth_rate: non-negativity (Jensen) ------------------------------

def test_excess_growth_rate_nonnegative_explicit() -> None:
    assert excess_growth_rate(np.array([0.5, 0.5]), np.array([1.5, 0.5])) >= -1e-12
    assert excess_growth_rate(np.array([0.2, 0.3, 0.5]), np.array([0.8, 1.2, 1.0])) >= -1e-12


def test_excess_growth_rate_nonnegative_randomized() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 3, 5):
        for _ in range(100):
            pi = rng.dirichlet(np.ones(n))
            R = rng.uniform(0.2, 5.0, size=n)
            assert excess_growth_rate(pi, R) >= -1e-9


# --- excess_growth_rate: zero on constants ------------------------------------

def test_excess_growth_rate_zero_when_R_constant_on_support_explicit() -> None:
    assert excess_growth_rate(np.array([0.5, 0.5]), np.array([3.0, 3.0])) == pytest.approx(0.0, abs=1e-12)
    assert excess_growth_rate(np.array([0.2, 0.3, 0.5]), np.array([2.0, 2.0, 2.0])) == pytest.approx(0.0, abs=1e-12)
    # R off the support of pi may be anything (even different): only supp(pi) matters.
    pi = np.array([0.5, 0.5, 0.0])
    R = np.array([3.0, 3.0, 999.0])
    assert excess_growth_rate(pi, R) == pytest.approx(0.0, abs=1e-12)


def test_excess_growth_rate_zero_on_constants_randomized() -> None:
    rng = np.random.default_rng(0)
    for n in (2, 3, 5):
        for _ in range(50):
            pi = rng.dirichlet(np.ones(n))
            c = rng.uniform(0.2, 5.0)
            R_const = np.full(n, c)
            assert excess_growth_rate(pi, R_const) == pytest.approx(0.0, abs=1e-9)


# --- excess_growth_rate: supp(pi) not subset supp(R) --------------------------

def test_excess_growth_rate_raises_when_support_of_pi_not_subset_support_of_R() -> None:
    """Per the source: raises ValueError if R_i<=0 on any i in supp(pi)."""
    pi = np.array([0.5, 0.5])
    R = np.array([1.0, 0.0])  # R_2 = 0, but pi_2 > 0
    with pytest.raises(ValueError):
        excess_growth_rate(pi, R)

    pi2 = np.array([0.3, 0.3, 0.4])
    R2 = np.array([1.0, -2.0, 1.0])  # negative R where pi>0
    with pytest.raises(ValueError):
        excess_growth_rate(pi2, R2)


# --- chain_rule_sides ---------------------------------------------------------

def test_chain_rule_sides_matches_for_explicit_two_groups_of_two() -> None:
    pi = np.array([0.4, 0.6])
    p_list = [np.array([0.5, 0.5]), np.array([0.3, 0.7])]
    R_list = [np.array([1.1, 0.9]), np.array([1.2, 0.8])]
    lhs, rhs = chain_rule_sides(pi, p_list, R_list)
    assert lhs == pytest.approx(rhs, abs=1e-9)


def test_chain_rule_sides_matches_with_conversion_factors() -> None:
    pi = np.array([0.4, 0.6])
    p_list = [np.array([0.5, 0.5]), np.array([0.3, 0.7])]
    R_list = [np.array([1.1, 0.9]), np.array([1.2, 0.8])]
    a = np.array([2.0, 0.5])
    lhs, rhs = chain_rule_sides(pi, p_list, R_list, a)
    assert lhs == pytest.approx(rhs, abs=1e-9)


# --- shannon_entropy / relative_entropy ---------------------------------------

def test_relative_entropy_of_distribution_with_itself_is_zero() -> None:
    p = np.array([0.25, 0.25, 0.5])
    assert relative_entropy(p, p) == pytest.approx(0.0, abs=1e-12)

    q = np.array([0.1, 0.4, 0.3, 0.2])
    assert relative_entropy(q, q) == pytest.approx(0.0, abs=1e-12)


def test_relative_entropy_nonnegative_gibbs_inequality() -> None:
    p = np.array([0.2, 0.3, 0.5])
    q = np.array([0.3, 0.3, 0.4])
    assert relative_entropy(p, q) >= -1e-12

    p2 = np.array([0.1, 0.1, 0.1, 0.7])
    q2 = np.array([0.25, 0.25, 0.25, 0.25])
    assert relative_entropy(p2, q2) >= -1e-12


def test_shannon_entropy_nonnegative_explicit() -> None:
    assert shannon_entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2.0))
    assert shannon_entropy(np.array([1.0, 0.0])) == pytest.approx(0.0, abs=1e-12)
    assert shannon_entropy(np.array([0.2, 0.3, 0.5])) >= 0.0


# --- variance_weighted ---------------------------------------------------------

def test_variance_weighted_matches_direct_formula_on_two_point_example() -> None:
    pi = np.array([0.4, 0.6])
    r = np.array([0.1, -0.2])
    mean = pi[0] * r[0] + pi[1] * r[1]
    expected = pi[0] * r[0] ** 2 + pi[1] * r[1] ** 2 - mean ** 2
    assert variance_weighted(pi, r) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(0.0216, abs=1e-12)
