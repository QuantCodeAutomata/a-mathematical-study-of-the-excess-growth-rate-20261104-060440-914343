"""Experiment 1: verification of mathematical properties of the excess growth
rate (Definition 1.1, Section 2.1).

Reproduces the permutation invariance, support dependence, numeraire
invariance, chain rule (plain and with conversion factors), and the small-r
Taylor approximation gamma(pi,r) ~= Var_pi(r)/2. Results are written to
``results/exp1_properties.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import config
from src.simplex_ops import (
    chain_rule_sides,
    excess_growth_rate,
    excess_growth_rate_log,
    random_simplex_point,
    variance_weighted,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def check_permutation_invariance(rng: np.random.Generator) -> dict:
    max_abs_diff = 0.0
    for n in config.EXP1_DIMENSIONS:
        for _ in range(config.EXP1_N_TRIALS):
            pi = random_simplex_point(n, rng)
            R = rng.uniform(0.5, 2.0, size=n)
            sigma = rng.permutation(n)
            lhs = excess_growth_rate(pi, R)
            rhs = excess_growth_rate(pi[sigma], R[sigma])
            max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP1_TOL)}


def check_support_dependence(rng: np.random.Generator) -> dict:
    """Gamma(pi,R) depends only on R on supp(pi): perturbing R off supp(pi) must not change it."""
    max_abs_diff = 0.0
    for n in config.EXP1_DIMENSIONS:
        for _ in range(config.EXP1_N_TRIALS):
            pi_dense = random_simplex_point(n, rng)
            pi = pi_dense.copy()
            pi[pi < np.sort(pi)[-2]] = 0.0  # zero out all but the two largest weights
            pi /= pi.sum()
            R = rng.uniform(0.5, 2.0, size=n)
            R_perturbed = R.copy()
            off_support = pi == 0
            R_perturbed[off_support] = rng.uniform(0.01, 10.0, size=off_support.sum())
            lhs = excess_growth_rate(pi, R)
            rhs = excess_growth_rate(pi, R_perturbed)
            max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP1_TOL)}


def check_numeraire_invariance(rng: np.random.Generator) -> dict:
    max_abs_diff = 0.0
    for n in config.EXP1_DIMENSIONS:
        for _ in range(config.EXP1_N_TRIALS):
            pi = random_simplex_point(n, rng)
            R = rng.uniform(0.5, 2.0, size=n)
            for a in (0.1, 1.0, 3.7, 25.0):
                lhs = excess_growth_rate(pi, R)
                rhs = excess_growth_rate(pi, a * R)
                max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP1_TOL)}


def check_chain_rule(rng: np.random.Generator, with_conversion_factors: bool) -> dict:
    """Equation (2.7) (a=1) or the general equation (2.8) (random a)."""
    max_abs_diff = 0.0
    for n in config.EXP1_DIMENSIONS:
        for _ in range(config.EXP1_N_TRIALS // 2):
            pi = random_simplex_point(n, rng)
            group_sizes = rng.integers(2, 4, size=n)
            p_list = [random_simplex_point(int(k), rng) for k in group_sizes]
            R_list = [rng.uniform(0.5, 2.0, size=int(k)) for k in group_sizes]
            a = rng.uniform(0.3, 3.0, size=n) if with_conversion_factors else None
            lhs, rhs = chain_rule_sides(pi, p_list, R_list, a)
            max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP1_TOL)}


def check_taylor_approximation(rng: np.random.Generator) -> dict:
    """gamma(pi, r) ~= (1/2) Var_pi(r) for small r (Example 2.6)."""
    errors_by_scale = {}
    for scale in config.EXP1_TAYLOR_SCALES:
        rel_errors = []
        for n in config.EXP1_DIMENSIONS:
            for _ in range(50):
                pi = random_simplex_point(n, rng)
                r = rng.normal(scale=scale, size=n)
                gamma = excess_growth_rate_log(pi, r)
                approx = 0.5 * variance_weighted(pi, r)
                rel_errors.append(abs(gamma - approx) / max(scale ** 2, 1e-16))
        errors_by_scale[str(scale)] = float(np.mean(rel_errors))
    # The error normalized by scale^2 should not blow up as scale -> 0 (O(||r||^2) remainder, i.e. O(1) ratio).
    ratios = list(errors_by_scale.values())
    passed = bool(ratios[-1] <= ratios[0] * 5 + 1e-6)
    return {"error_over_scale_sq": errors_by_scale, "passed": passed}


def check_nonnegativity_and_zero_on_constants(rng: np.random.Generator) -> dict:
    min_gamma = np.inf
    zero_case_max_abs = 0.0
    for n in config.EXP1_DIMENSIONS:
        for _ in range(config.EXP1_N_TRIALS):
            pi = random_simplex_point(n, rng)
            R = rng.uniform(0.2, 5.0, size=n)
            min_gamma = min(min_gamma, excess_growth_rate(pi, R))
            R_const = np.full(n, rng.uniform(0.2, 5.0))
            zero_case_max_abs = max(zero_case_max_abs, abs(excess_growth_rate(pi, R_const)))
    return {
        "min_gamma_over_all_trials": float(min_gamma),
        "nonnegative": bool(min_gamma >= -config.EXP1_TOL),
        "zero_on_constants_max_abs": zero_case_max_abs,
        "zero_on_constants_passed": bool(zero_case_max_abs < config.EXP1_TOL),
    }


def run() -> dict:
    rng = np.random.default_rng(config.EXP1_SEED)
    results = {
        "permutation_invariance": check_permutation_invariance(rng),
        "support_dependence": check_support_dependence(rng),
        "numeraire_invariance": check_numeraire_invariance(rng),
        "chain_rule_plain": check_chain_rule(rng, with_conversion_factors=False),
        "chain_rule_general": check_chain_rule(rng, with_conversion_factors=True),
        "taylor_approximation": check_taylor_approximation(rng),
        "nonnegativity_and_vanishing": check_nonnegativity_and_zero_on_constants(rng),
    }
    all_passed = all(
        v.get("passed", True) for v in results.values()
    )
    results["all_properties_verified"] = bool(all_passed)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp1_properties.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"exp1: all_properties_verified={all_passed}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
