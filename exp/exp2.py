"""Experiment 2: Helmholtz free energy connection and variational
representation (Section 2.2).

Reproduces equation (2.18) (Gamma = beta(U-A)), the variational
representation of Proposition 2.8 (equation 2.20) with its closed-form
maximizer, and Gibbs' variational principle (equation 2.19). Results are
written to ``results/exp2_helmholtz.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import config
from src.information_theory import (
    average_energy,
    gamma_from_energy,
    gibbs_distribution,
    gibbs_variational_objective,
    helmholtz_free_energy,
    numeric_gibbs_inf,
    numeric_variational_sup,
    optimal_tilt,
    variational_objective,
)
from src.simplex_ops import excess_growth_rate_log, random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def check_helmholtz_identity(rng: np.random.Generator) -> dict:
    """Gamma(pi,R) = beta(U(pi,E) - A(pi,E,beta)) with R=exp(-beta E), equation (2.18)."""
    max_abs_diff = 0.0
    for _ in range(config.EXP2_N_TRIALS):
        n = config.EXP2_DIMENSION
        pi = random_simplex_point(n, rng)
        E = rng.normal(size=n)
        beta = rng.uniform(*config.EXP2_BETA_RANGE)
        gamma_val = gamma_from_energy(pi, E, beta)
        U = average_energy(pi, E)
        A = helmholtz_free_energy(pi, E, beta)
        rhs = beta * (U - A)
        max_abs_diff = max(max_abs_diff, abs(gamma_val - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < config.EXP2_TOL)}


def check_variational_representation(rng: np.random.Generator) -> dict:
    """gamma(pi,r) = sup_p {<p-pi,r> - H(p||pi)}, equation (2.20), maximizer p*=softmax tilt."""
    max_abs_diff_value = 0.0
    max_abs_diff_maximizer = 0.0
    max_abs_diff_numeric = 0.0
    for _ in range(min(config.EXP2_N_TRIALS, 20)):  # numeric optimization is the costly part
        n = config.EXP2_DIMENSION
        pi = random_simplex_point(n, rng)
        r = rng.normal(size=n)
        gamma_val = excess_growth_rate_log(pi, r)

        p_star = optimal_tilt(pi, r)
        value_at_p_star = variational_objective(p_star, pi, r)
        max_abs_diff_value = max(max_abs_diff_value, abs(gamma_val - value_at_p_star))

        sup_numeric, p_numeric = numeric_variational_sup(pi, r)
        max_abs_diff_numeric = max(max_abs_diff_numeric, abs(gamma_val - sup_numeric))
        max_abs_diff_maximizer = max(max_abs_diff_maximizer, float(np.max(np.abs(p_star - p_numeric))))
    return {
        "closed_form_value_max_abs_diff": max_abs_diff_value,
        "numeric_optimizer_value_max_abs_diff": max_abs_diff_numeric,
        "maximizer_max_abs_diff": max_abs_diff_maximizer,
        "passed": bool(max_abs_diff_value < 1e-8 and max_abs_diff_numeric < 1e-4 and max_abs_diff_maximizer < 1e-3),
    }


def check_gibbs_variational_principle(rng: np.random.Generator) -> dict:
    """A(pi,E,beta) = inf_p {<p,E> + (1/beta)H(p||pi)}, equation (2.19), minimizer p* of (2.16)."""
    max_abs_diff_value = 0.0
    max_abs_diff_minimizer = 0.0
    for _ in range(min(config.EXP2_N_TRIALS, 20)):
        n = config.EXP2_DIMENSION
        pi = random_simplex_point(n, rng)
        E = rng.normal(size=n)
        beta = rng.uniform(*config.EXP2_BETA_RANGE)
        A = helmholtz_free_energy(pi, E, beta)
        p_star = gibbs_distribution(pi, E, beta)
        value_at_p_star = gibbs_variational_objective(p_star, E, beta, pi)
        max_abs_diff_value = max(max_abs_diff_value, abs(A - value_at_p_star))

        inf_numeric, p_numeric = numeric_gibbs_inf(pi, E, beta)
        max_abs_diff_value = max(max_abs_diff_value, abs(A - inf_numeric))
        max_abs_diff_minimizer = max(max_abs_diff_minimizer, float(np.max(np.abs(p_star - p_numeric))))
    return {
        "value_max_abs_diff": max_abs_diff_value,
        "minimizer_max_abs_diff": max_abs_diff_minimizer,
        "passed": bool(max_abs_diff_value < 1e-4 and max_abs_diff_minimizer < 1e-3),
    }


def run() -> dict:
    rng = np.random.default_rng(config.EXP2_SEED)
    results = {
        "helmholtz_identity": check_helmholtz_identity(rng),
        "variational_representation": check_variational_representation(rng),
        "gibbs_variational_principle": check_gibbs_variational_principle(rng),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp2_helmholtz.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"exp2: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
