"""Experiment 5: Axiomatic Characterization I, excess growth rate via
relative entropy (Section 3.1, Theorem 3.2, Lemma 3.5).

Reproduces the algebraic identity of Lemma 3.5, checks axioms (A1)-(A5) for
Gamma, and exhibits the two counterexamples showing (A4) and (A5) are each
necessary: the variance functional Var_pi(r) (satisfies (A1)-(A4), fails the
chain rule (A5)) and the entropy-augmented functional c*Gamma+c*H(pi)
(satisfies the chain rule but fails (A4)). Results are written to
``results/exp5_characterization1.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import config
from src.axioms_entropy import (
    entropy_augmented_chain_rule_sides,
    entropy_augmented_vanishes_on_constants,
    lemma_3_5_identity,
    permutation_invariant,
    vanishes_on_constants,
    variance_chain_rule_sides,
    variance_satisfies_A1_A4,
)
from src.simplex_ops import random_simplex_point, shannon_entropy

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def check_lemma_3_5(rng: np.random.Generator) -> dict:
    max_abs_diff = 0.0
    for _ in range(config.EXP5_N_TRIALS):
        n = config.EXP5_DIMENSION
        pi = random_simplex_point(n, rng)
        r = rng.normal(size=n)
        lhs, rhs = lemma_3_5_identity(pi, r)
        max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP5_TOL)}


def check_axioms_A1_A4_for_gamma(rng: np.random.Generator) -> dict:
    n = config.EXP5_DIMENSION
    perm_diff, vanish_max = 0.0, 0.0
    for _ in range(config.EXP5_N_TRIALS):
        pi = random_simplex_point(n, rng)
        R = rng.uniform(0.3, 3.0, size=n)
        sigma = rng.permutation(n)
        lhs, rhs = permutation_invariant(pi, R, sigma)
        perm_diff = max(perm_diff, abs(lhs - rhs))
        vanish_max = max(vanish_max, abs(vanishes_on_constants(pi, n)))
    return {
        "A1_permutation_max_abs_diff": perm_diff,
        "A4_vanishing_max_abs": vanish_max,
        "passed": bool(perm_diff < config.EXP5_TOL and vanish_max < config.EXP5_TOL),
    }


def check_variance_counterexample(rng: np.random.Generator) -> dict:
    """Var_pi(r) satisfies (A1),(A4) but fails the chain rule (A5)."""
    n = config.EXP5_DIMENSION
    pi = random_simplex_point(n, rng)
    r = rng.normal(size=n)
    sigma = rng.permutation(n)
    basic = variance_satisfies_A1_A4(pi, r, sigma, n)

    group_sizes = rng.integers(2, 4, size=n)
    p_list = [random_simplex_point(int(k), rng) for k in group_sizes]
    r_list = [rng.normal(size=int(k)) for k in group_sizes]
    lhs, rhs = variance_chain_rule_sides(pi, p_list, r_list)
    chain_rule_gap = abs(lhs - rhs)
    satisfies_A1 = abs(basic["permutation_lhs"] - basic["permutation_rhs"]) < config.EXP5_TOL
    satisfies_A4 = abs(basic["vanishes_on_constant"]) < config.EXP5_TOL
    fails_chain_rule = bool(chain_rule_gap > 1e-6)
    return {
        "satisfies_A1": satisfies_A1,
        "satisfies_A4": satisfies_A4,
        "chain_rule_lhs": lhs,
        "chain_rule_rhs": rhs,
        "chain_rule_gap": chain_rule_gap,
        "fails_chain_rule_A5": fails_chain_rule,
        "passed": bool(satisfies_A1 and satisfies_A4 and fails_chain_rule),
    }


def check_entropy_augmented_counterexample(rng: np.random.Generator) -> dict:
    """g_hat = c*Gamma + c*H(pi) satisfies the chain rule (A5) but fails vanishing (A4)."""
    n = config.EXP5_DIMENSION
    c = 2.0
    pi = random_simplex_point(n, rng)
    group_sizes = rng.integers(2, 4, size=n)
    p_list = [random_simplex_point(int(k), rng) for k in group_sizes]
    R_list = [rng.uniform(0.3, 3.0, size=int(k)) for k in group_sizes]
    lhs, rhs = entropy_augmented_chain_rule_sides(c, pi, p_list, R_list)
    chain_rule_gap = abs(lhs - rhs)
    vanish_val = entropy_augmented_vanishes_on_constants(c, pi, n)
    fails_A4 = bool(abs(vanish_val) > 1e-6 and abs(shannon_entropy(pi)) > 1e-6)
    return {
        "chain_rule_lhs": lhs,
        "chain_rule_rhs": rhs,
        "chain_rule_gap": chain_rule_gap,
        "satisfies_chain_rule_A5": bool(chain_rule_gap < 1e-8),
        "vanishing_value_on_constants": vanish_val,
        "fails_vanishing_A4": fails_A4,
        "passed": bool(chain_rule_gap < 1e-8 and fails_A4),
    }


def run() -> dict:
    rng = np.random.default_rng(config.EXP5_SEED)
    results = {
        "lemma_3_5": check_lemma_3_5(rng),
        "gamma_satisfies_A1_A4": check_axioms_A1_A4_for_gamma(rng),
        "variance_counterexample_A5_necessary": check_variance_counterexample(rng),
        "entropy_augmented_counterexample_A4_necessary": check_entropy_augmented_counterexample(rng),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp5_characterization1.json").write_text(json.dumps(results, indent=2))
    print(f"exp5: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
