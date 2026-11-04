"""Experiment 8: deterministic optimization of the excess growth rate
(Section 4.1: Lemma 4.1, Theorem 4.2, Proposition 4.4, Proposition C.4).

Reproduces the closed-form two-asset-support maximizer of Theorem 4.2 and
cross-checks it against a numerical SLSQP solver (equation (4.3)); verifies
the variational/duality identity of Proposition 4.4 (equation (4.5)) by
directly evaluating the sup_{pi,q}{<q-pi,r> - lambda*H(q||pi)} objective at
the closed-form (pi*, q*); and verifies the entropy-constrained problem C.4
(Proposition C.4) is monotone non-decreasing in the entropy budget eta, with
the dual optimizer q* concentrating on the highest-return asset as eta grows.
Results are written to ``results/exp8_deterministic_optimization.json`` and a
plot to ``results/exp8_deterministic_optimization.png``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.optimization import (
    constrained_problem_c4,
    gamma_objective,
    numeric_deterministic_argmax,
    proposition_4_4_solution,
    theorem_4_2_solution,
)
from src.simplex_ops import relative_entropy

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Numerical tolerances used throughout this experiment:
VALUE_TOL = 1e-4  # closed-form vs. numerical SLSQP maximum value (Theorem 4.2 vs eq. 4.3)
SUPPORT_ZERO_TOL = 1e-8  # threshold below which a closed-form pi entry counts as "zero"
NUMERIC_SUPPORT_TOL = 1e-4  # threshold above which a numerical pi entry counts as "in support"
ELEMENTWISE_TOL = 1e-3  # closed-form vs numerical pi, elementwise, after SLSQP noise
DUALITY_TOL = 1e-9  # Proposition 4.4: value == lambda * gamma(pi*, r/lambda), by construction
SUP_TOL = 1e-6  # Proposition 4.4: value == sup_{pi,q}{<q-pi,r> - lambda*H(q||pi)} at (pi*,q*)
MONOTONE_STEP_TOL = 1e-3  # allowed numerical-noise regression per step of the C.4 value sequence


def check_theorem_4_2(r_vectors: tuple[tuple[float, ...], ...]) -> dict:
    """Theorem 4.2 closed form vs. numerical SLSQP maximization of gamma(pi, r)."""
    per_vector = []
    all_passed = True
    for r_tuple in r_vectors:
        r = np.array(r_tuple, dtype=float)
        n = len(r)
        i_star, j_star = int(np.argmax(r)), int(np.argmin(r))
        pi_closed, val_closed = theorem_4_2_solution(r)
        pi_numeric, val_numeric = numeric_deterministic_argmax(r)

        value_diff = abs(val_closed - val_numeric)
        value_matches = bool(value_diff < VALUE_TOL)

        expected_support = {i_star, j_star}
        closed_support = set(np.where(pi_closed > SUPPORT_ZERO_TOL)[0].tolist())
        support_correct = closed_support == expected_support

        numeric_support = set(np.where(pi_numeric > NUMERIC_SUPPORT_TOL)[0].tolist())
        numeric_support_subset = numeric_support.issubset(expected_support)

        elementwise_diff = float(np.max(np.abs(pi_closed - pi_numeric)))
        elementwise_matches = bool(elementwise_diff < ELEMENTWISE_TOL)

        value_positive = bool(val_closed > 0)

        entry = {
            "r": r_tuple,
            "n": n,
            "argmax_index": i_star,
            "argmin_index": j_star,
            "closed_form_pi": pi_closed.tolist(),
            "closed_form_value": val_closed,
            "numeric_pi": pi_numeric.tolist(),
            "numeric_value": val_numeric,
            "value_abs_diff": value_diff,
            "value_matches": value_matches,
            "closed_form_support_correct": support_correct,
            "numeric_support_subset_of_argmax_argmin": numeric_support_subset,
            "elementwise_abs_diff": elementwise_diff,
            "elementwise_matches": elementwise_matches,
            "max_value_strictly_positive": value_positive,
        }
        entry["passed"] = bool(
            value_matches and support_correct and numeric_support_subset and elementwise_matches and value_positive
        )
        all_passed = all_passed and entry["passed"]
        per_vector.append(entry)

    return {"per_vector": per_vector, "passed": bool(all_passed)}


def check_proposition_4_4(r: np.ndarray, lambdas: tuple[float, ...]) -> dict:
    """Proposition 4.4: variational consistency of equation (4.5) for one representative r."""
    i_star = int(np.argmax(r))
    per_lambda = []
    all_passed = True
    for lam in lambdas:
        pi_star, q_star, value = proposition_4_4_solution(r, lam)

        direct_value = lam * gamma_objective(pi_star, r / lam)
        duality_diff = abs(value - direct_value)
        duality_ok = bool(duality_diff < DUALITY_TOL)

        H = relative_entropy(q_star, pi_star)
        sup_value = float(np.dot(q_star - pi_star, r) - lam * H)
        sup_diff = abs(value - sup_value)
        sup_ok = bool(sup_diff < SUP_TOL)

        tilts_toward_max = bool(q_star[i_star] > pi_star[i_star])

        entry = {
            "lambda": lam,
            "pi_star": pi_star.tolist(),
            "q_star": q_star.tolist(),
            "value": value,
            "direct_value_lambda_gamma": direct_value,
            "duality_abs_diff": duality_diff,
            "duality_consistent": duality_ok,
            "relative_entropy_q_given_pi": H,
            "sup_objective_at_pi_star_q_star": sup_value,
            "sup_abs_diff": sup_diff,
            "sup_interpretation_consistent": sup_ok,
            "q_star_argmax_weight": q_star[i_star],
            "pi_star_argmax_weight": pi_star[i_star],
            "q_star_tilts_more_toward_argmax": tilts_toward_max,
        }
        entry["passed"] = bool(duality_ok and sup_ok and tilts_toward_max)
        all_passed = all_passed and entry["passed"]
        per_lambda.append(entry)

    return {"per_lambda": per_lambda, "passed": bool(all_passed)}


def check_constrained_problem_c4(r: np.ndarray, etas: tuple[float, ...]) -> dict:
    """Proposition C.4: the constrained value is non-decreasing in eta, and the dual q*
    concentrates on the highest-return asset as eta grows."""
    i_star = int(np.argmax(r))
    lam_grid = np.geomspace(0.01, 50, 400)
    values, best_lambdas, weights_on_max = [], [], []
    for eta in etas:
        best_val, best_lam = constrained_problem_c4(r, eta, lam_grid)
        _, q_star, _ = proposition_4_4_solution(r, best_lam)
        values.append(best_val)
        best_lambdas.append(best_lam)
        weights_on_max.append(float(q_star[i_star]))

    monotone_steps = [values[i + 1] >= values[i] - MONOTONE_STEP_TOL for i in range(len(values) - 1)]
    value_monotone = bool(all(monotone_steps))

    concentration_steps = [
        weights_on_max[i + 1] >= weights_on_max[i] - MONOTONE_STEP_TOL for i in range(len(weights_on_max) - 1)
    ]
    concentration_increasing = bool(all(concentration_steps)) and bool(weights_on_max[-1] > weights_on_max[0])

    return {
        "etas": list(etas),
        "best_values": values,
        "best_lambdas": best_lambdas,
        "weight_on_argmax_asset": weights_on_max,
        "value_monotone_nondecreasing": value_monotone,
        "weight_on_argmax_increasing": concentration_increasing,
        "passed": bool(value_monotone and concentration_increasing),
    }


def run() -> dict:
    r_vectors = config.EXP8_R_VECTORS
    r_rep = np.array(r_vectors[0], dtype=float)

    results = {
        "theorem_4_2_vs_numeric": check_theorem_4_2(r_vectors),
        "proposition_4_4_variational_consistency": check_proposition_4_4(r_rep, config.EXP8_LAMBDA_VALUES),
        "constrained_problem_c4": check_constrained_problem_c4(r_rep, config.EXP8_ETA_VALUES),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp8_deterministic_optimization.json").write_text(json.dumps(results, indent=2))

    # Plot: closed-form argmax-asset weight per problem (left) and the constrained-problem
    # value together with the argmax-asset weight of q* as functions of eta (right).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    entries = results["theorem_4_2_vs_numeric"]["per_vector"]
    idx = np.arange(len(entries))
    closed_weights = [e["closed_form_pi"][e["argmax_index"]] for e in entries]
    numeric_weights = [e["numeric_pi"][e["argmax_index"]] for e in entries]
    ax.plot(idx, closed_weights, "o-", label="closed form pi*[argmax r]")
    ax.plot(idx, numeric_weights, "x--", label="numeric pi*[argmax r]")
    ax.set_xlabel("problem index (EXP8_R_VECTORS)")
    ax.set_ylabel("weight on max-return asset")
    ax.set_title("Theorem 4.2: weight on argmax(r)")
    ax.legend()

    ax2 = axes[1]
    c4 = results["constrained_problem_c4"]
    ax2.plot(c4["etas"], c4["best_values"], "o-", color="tab:blue", label="C.4 best value")
    ax2.set_xlabel("eta (entropy budget)")
    ax2.set_ylabel("best value", color="tab:blue")
    ax2.set_xscale("log")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(c4["etas"], c4["weight_on_argmax_asset"], "s--", color="tab:red", label="q*[argmax r]")
    ax2_twin.set_ylabel("q*[argmax r]", color="tab:red")
    ax2.set_title("Proposition C.4 vs eta")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp8_deterministic_optimization.png", dpi=150)
    plt.close(fig)

    print(f"exp8: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
