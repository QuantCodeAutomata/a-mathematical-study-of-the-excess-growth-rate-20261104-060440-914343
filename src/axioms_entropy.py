"""Characterization I: excess growth rate via relative entropy (Section 3.1).

Custom implementation of Lemma 3.5 and the axioms (A1)-(A5) of Theorem 3.2,
together with the two counterexamples (Example 3.3-style variance functional,
and an entropy-augmented functional) that show (A4) and (A5) are each
necessary. These are paper-specific algebraic identities, not provided by any
library.
"""
from __future__ import annotations

import numpy as np

from src.simplex_ops import (
    as_array,
    chain_rule_sides,
    excess_growth_rate,
    excess_growth_rate_log,
    perturb,
    relative_entropy,
    shannon_entropy,
    support_mask,
    variance_weighted,
)


def lemma_3_5_identity(pi: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """Lemma 3.5: Gamma(pi, r) = H(pi || pi (+)_pi r), for (pi, r) in A_n.

    Here r plays the role of R restricted to the support of pi (log-return
    vector in the slice A_n(pi|.), i.e. e^r acts as the gross return R).
    """
    pi = as_array(pi)
    r = as_array(r)
    R = np.exp(r)
    lhs = excess_growth_rate(pi, R)
    tilted = perturb(pi, R, support=support_mask(pi))
    rhs = relative_entropy(pi, tilted)
    return lhs, rhs


def permutation_invariant(pi: np.ndarray, R: np.ndarray, sigma: np.ndarray) -> tuple[float, float]:
    """(A1): Gamma(pi[sigma], R[sigma]) == Gamma(pi, R)."""
    pi = as_array(pi)
    R = as_array(R)
    return excess_growth_rate(pi, R), excess_growth_rate(pi[sigma], R[sigma])


def vanishes_on_constants(pi: np.ndarray, n: int) -> float:
    """(A4): Gamma(pi, R) = 0 when R is constant on supp(pi)."""
    pi = as_array(pi)
    R = np.full(n, 3.7)
    return excess_growth_rate(pi, R)


def chain_rule_holds(pi: np.ndarray, p_list: list[np.ndarray], R_list: list[np.ndarray]) -> tuple[float, float]:
    """(A5): the chain rule (2.7) for the excess growth rate."""
    return chain_rule_sides(pi, p_list, R_list)


# --- Counterexample 1: the variance functional Var_pi(r) --------------------

def variance_chain_rule_sides(
    pi: np.ndarray, p_list: list[np.ndarray], r_list: list[np.ndarray]
) -> tuple[float, float]:
    """Chain-rule-style comparison for Var_pi(r), to show it fails (A5).

    LHS is Var_{pi o p}(r) for the composite log-return vector (the r_list
    concatenated); RHS is the candidate decomposition Var_pi(g) +
    sum_i pi_i Var_{p^i}(r^i), where g_i = log<p^i, exp(r^i)> is the
    group-level LOG return built from the SAME group gross return <p,R>
    that appears on the right-hand side of the excess-growth-rate chain
    rule (2.7). Using the group arithmetic mean of r instead of log<p,R>
    makes the right-hand side identical to the law of total variance
    (a true identity for any inputs), which would trivially satisfy the
    candidate chain rule and hide the counterexample; equation (2.7) is
    stated in terms of the gross-return aggregate <p,R>, so the correct
    analog must use log<p,R>, which differs from <p,r> by exactly the
    sub-portfolio excess growth rate Gamma(p,R). With that aggregate, the
    decomposition generally fails, which is the content of Example 3.3 /
    Remark showing that (A5) is not satisfied by the variance functional.
    """
    pi = as_array(pi)
    n = len(pi)
    composite_pi = np.concatenate([pi[i] * as_array(p_list[i]) for i in range(n)])
    composite_r = np.concatenate([as_array(r_list[i]) for i in range(n)])
    lhs = variance_weighted(composite_pi, composite_r)

    group_log_returns = np.array(
        [np.log(np.dot(as_array(p_list[i]), np.exp(as_array(r_list[i])))) for i in range(n)]
    )
    rhs = variance_weighted(pi, group_log_returns)
    rhs += sum(pi[i] * variance_weighted(as_array(p_list[i]), as_array(r_list[i])) for i in range(n))
    return lhs, rhs


def variance_satisfies_A1_A4(pi: np.ndarray, r: np.ndarray, sigma: np.ndarray, n_const: int) -> dict:
    """Check that Var_pi(r) satisfies (A1) permutation invariance and (A4) vanishing on constants."""
    pi = as_array(pi)
    r = as_array(r)
    perm_lhs = variance_weighted(pi, r)
    perm_rhs = variance_weighted(pi[sigma], r[sigma])
    constant_r = np.full(n_const, 2.0)
    pi_const = pi if len(pi) == n_const else np.ones(n_const) / n_const
    vanish = variance_weighted(pi_const, constant_r)
    return {"permutation_lhs": perm_lhs, "permutation_rhs": perm_rhs, "vanishes_on_constant": vanish}


# --- Counterexample 2: g_hat = c*Gamma + c*H(pi) -----------------------------

def entropy_augmented_functional(c: float, pi: np.ndarray, R: np.ndarray) -> float:
    """g_hat(pi, R) = c*Gamma(pi, R) + c*H(pi), used to show (A5) alone does not force g=cGamma."""
    pi = as_array(pi)
    return c * excess_growth_rate(pi, R) + c * shannon_entropy(pi)


def entropy_augmented_chain_rule_sides(
    c: float, pi: np.ndarray, p_list: list[np.ndarray], R_list: list[np.ndarray]
) -> tuple[float, float]:
    """Chain rule check for g_hat; holds because H(pi o p) = H(pi) + sum_i pi_i H(p^i)."""
    pi = as_array(pi)
    n = len(pi)
    composite_pi = np.concatenate([pi[i] * as_array(p_list[i]) for i in range(n)])
    composite_R = np.concatenate([as_array(R_list[i]) for i in range(n)])
    lhs = entropy_augmented_functional(c, composite_pi, composite_R)

    group_returns = np.array([np.dot(as_array(p_list[i]), as_array(R_list[i])) for i in range(n)])
    rhs = entropy_augmented_functional(c, pi, group_returns)
    rhs += sum(pi[i] * entropy_augmented_functional(c, as_array(p_list[i]), as_array(R_list[i])) for i in range(n))
    return lhs, rhs


def entropy_augmented_vanishes_on_constants(c: float, pi: np.ndarray, n: int) -> float:
    """g_hat(pi, R) for constant R: nonzero whenever H(pi) != 0, showing (A4) fails."""
    R = np.full(n, 5.0)
    return entropy_augmented_functional(c, pi, R)
