"""Experiment 6: Axiomatic Characterization II, excess growth rate as the
unique numeraire-invariant Jensen gap (Section 3.2, Theorem 3.12, equation
(3.6)).

Reproduces: the identity g(pi,R) = Gamma(pi,R) for the log generator phi_log
(equation 3.6 specialized to phi=log); condition (D2) (vanishing on constant
returns); condition (D3) (numeraire invariance), which holds for phi_log and
fails for phi_square and phi_sqrt; condition (D4) (affinity of g on
constant-mean subsets of the simplex); the Cauchy functional-equation step
used in the proof (page 25-26) that phi=log is (up to affine transformation)
the only generator satisfying (D1)-(D4); and Proposition 3.13 (the unweighted
exponential mean is the unique difference-scale-invariant mean). Results are
written to ``results/exp6_characterization2.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import config
from src.axioms_gap import (
    cauchy_check,
    condition_D2_vanishing,
    condition_D3_numeraire,
    constant_mean_set_affine_check,
    difference_scale_invariance_check,
    gap_function,
    k_alpha,
    phi_log,
    phi_sqrt,
    phi_square,
    sample_constant_mean_simplex_points,
)
from src.simplex_ops import excess_growth_rate, random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Tolerance for exact algebraic identities (gap_function with phi=log reduces
# to Gamma analytically): both sides are computed from the same closed-form
# log-expressions, so only floating point round-off (~1e-15) should remain.
EXACT_TOL = 1e-9


def check_log_generator_equals_excess_growth_rate(rng: np.random.Generator) -> dict:
    """g(pi, R) with phi=phi_log equals Gamma(pi, R) exactly (equation 3.6)."""
    n = config.EXP6_DIMENSION
    max_abs_diff = 0.0
    for _ in range(config.EXP6_N_TRIALS):
        pi = random_simplex_point(n, rng)
        R = rng.uniform(0.3, 3.0, size=n)
        g_val = gap_function(phi_log, pi, R)
        gamma_val = excess_growth_rate(pi, R)
        max_abs_diff = max(max_abs_diff, abs(g_val - gamma_val))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < EXACT_TOL)}


def check_non_log_generators_do_not_reduce(rng: np.random.Generator) -> dict:
    """Contrast: phi_square, phi_sqrt do NOT give g(pi,R) == Gamma(pi,R) in general.

    A handful of (pi, R) draws may coincidentally give a tiny gap (e.g. pi close
    to a vertex, where every generator's gap vanishes by (D2)-like behavior), so
    the criterion is on the typical (mean/fraction) size of the mismatch across
    trials, not on the single smallest observed value.
    """
    n = config.EXP6_DIMENSION
    diffs_square, diffs_sqrt = [], []
    for _ in range(config.EXP6_N_TRIALS):
        pi = random_simplex_point(n, rng)
        R = rng.uniform(0.3, 3.0, size=n)
        gamma_val = excess_growth_rate(pi, R)
        diffs_square.append(abs(gap_function(phi_square, pi, R) - gamma_val))
        diffs_sqrt.append(abs(gap_function(phi_sqrt, pi, R) - gamma_val))
    diffs_square = np.array(diffs_square)
    diffs_sqrt = np.array(diffs_sqrt)
    mean_diff_square = float(np.mean(diffs_square))
    mean_diff_sqrt = float(np.mean(diffs_sqrt))
    frac_substantial_square = float(np.mean(diffs_square > 1e-6))
    frac_substantial_sqrt = float(np.mean(diffs_sqrt > 1e-6))
    return {
        "mean_abs_diff_square": mean_diff_square,
        "mean_abs_diff_sqrt": mean_diff_sqrt,
        "fraction_trials_substantial_square": frac_substantial_square,
        "fraction_trials_substantial_sqrt": frac_substantial_sqrt,
        "passed": bool(
            mean_diff_square > 1e-3
            and mean_diff_sqrt > 1e-3
            and frac_substantial_square > 0.9
            and frac_substantial_sqrt > 0.9
        ),
    }


def check_condition_D2_vanishing(rng: np.random.Generator) -> dict:
    """(D2): g(pi, R) = 0 when R is constant on supp(pi), for phi_log."""
    n = config.EXP6_DIMENSION
    value = condition_D2_vanishing(phi_log, n)
    return {"value": value, "passed": bool(abs(value) < EXACT_TOL)}


def check_condition_D3_numeraire(rng: np.random.Generator) -> dict:
    """(D3): numeraire invariance holds for phi_log, fails for phi_square/phi_sqrt."""
    n = config.EXP6_DIMENSION
    log_max_abs_diff = 0.0
    square_max_abs_diff = 0.0
    sqrt_max_abs_diff = 0.0
    for _ in range(config.EXP6_N_TRIALS):
        pi = random_simplex_point(n, rng)
        R = rng.uniform(0.3, 3.0, size=n)
        for alpha in config.EXP6_ALPHA_VALUES:
            g_log, g_log_alpha = condition_D3_numeraire(phi_log, pi, R, alpha)
            log_max_abs_diff = max(log_max_abs_diff, abs(g_log - g_log_alpha))

            g_sq, g_sq_alpha = condition_D3_numeraire(phi_square, pi, R, alpha)
            square_max_abs_diff = max(square_max_abs_diff, abs(g_sq - g_sq_alpha))

            g_sqrt, g_sqrt_alpha = condition_D3_numeraire(phi_sqrt, pi, R, alpha)
            sqrt_max_abs_diff = max(sqrt_max_abs_diff, abs(g_sqrt - g_sqrt_alpha))

    log_holds = log_max_abs_diff < EXACT_TOL
    square_fails = square_max_abs_diff > 1e-3
    sqrt_fails = sqrt_max_abs_diff > 1e-3
    return {
        "log_max_abs_diff": log_max_abs_diff,
        "square_max_abs_diff": square_max_abs_diff,
        "sqrt_max_abs_diff": sqrt_max_abs_diff,
        "log_satisfies_D3": bool(log_holds),
        "square_fails_D3": bool(square_fails),
        "sqrt_fails_D3": bool(sqrt_fails),
        "passed": bool(log_holds and square_fails and sqrt_fails),
    }


def check_condition_D4_affine(rng: np.random.Generator) -> dict:
    """(D4): g(.,R) restricted to a constant-mean subset of the simplex is affine in pi,
    for phi_log. With n=3 the constant-mean set {pi : <pi,R>=mean} is a 1-D line segment,
    so "affine in pi" reduces to g being an affine function of the single free coordinate
    along that line; we check this with a least-squares fit (np.linalg.lstsq).
    """
    n = config.EXP6_DIMENSION
    R = rng.uniform(0.5, 2.5, size=n)
    pi0 = random_simplex_point(n, rng)
    mean = float(np.dot(pi0, R))
    n_points = 40
    pi_samples = sample_constant_mean_simplex_points(R, mean, n_points, rng)
    g_values = constant_mean_set_affine_check(phi_log, R, mean, pi_samples)

    pi_matrix = np.array(pi_samples)
    # Use the first n-1 coordinates as the free parameters along the line
    # (the n-th is determined by the simplex and mean constraints).
    design = np.column_stack([pi_matrix[:, :-1], np.ones(len(pi_samples))])
    coeffs, residuals, _, _ = np.linalg.lstsq(design, g_values, rcond=None)
    fitted = design @ coeffs
    residual_norm = float(np.linalg.norm(g_values - fitted))
    g_scale = float(np.std(g_values)) + 1e-12
    relative_residual = residual_norm / (g_scale * np.sqrt(len(g_values)))
    return {
        "n_points_sampled": len(pi_samples),
        "residual_norm": residual_norm,
        "relative_residual": relative_residual,
        "passed": bool(len(pi_samples) >= n_points // 2 and relative_residual < 1e-6),
    }


def check_cauchy_equation_step(rng: np.random.Generator) -> dict:
    """The algebraic step (page 25-26): k_alpha(u) = h(alpha*u) - h(u) is affine in u,
    where h(u) = phi_log([u]) - phi_log([1]) = log(u). For phi_log this k_alpha is in
    fact constant in u (log(alpha*u)-log(u) = log(alpha)), the degenerate affine case
    confirming the derivation. Then a stand-in measurable solution psi(t)=2*t is checked
    against Cauchy's functional equation psi(x+y)=psi(x)+psi(y), illustrating that the
    general solution family of the derivation is linear.
    """

    def h(u: np.ndarray) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return phi_log(u) - phi_log(np.array([1.0]))[0]

    alphas = config.EXP6_ALPHA_VALUES
    max_ratio_spread = 0.0
    for alpha in alphas:
        us = rng.uniform(0.5, 5.0, size=6)
        k_vals = np.array([k_alpha(h, alpha, np.array([u]))[0] for u in us])
        # k_alpha should be (degenerate) affine in u, i.e. differences between
        # k values at different u are all ~0 (slope 0, intercept log(alpha)).
        diffs = k_vals - k_vals[0]
        max_ratio_spread = max(max_ratio_spread, float(np.max(np.abs(diffs))))

    x = rng.uniform(-2.0, 2.0, size=5)
    y = rng.uniform(-2.0, 2.0, size=5)
    psi = lambda t: 2.0 * t  # stand-in linear (measurable) solution of Cauchy's equation
    lhs, rhs = cauchy_check(psi, x, y)
    cauchy_max_abs_diff = float(np.max(np.abs(lhs - rhs)))

    return {
        "k_alpha_affine_max_spread": max_ratio_spread,
        "cauchy_equation_max_abs_diff": cauchy_max_abs_diff,
        "passed": bool(max_ratio_spread < 1e-9 and cauchy_max_abs_diff < 1e-9),
    }


def check_proposition_3_13_unweighted_exponential_mean(rng: np.random.Generator) -> dict:
    """Proposition 3.13: M(R + c) == M(R) + c for the unweighted exponential mean M."""
    n = config.EXP6_DIMENSION
    max_abs_diff = 0.0
    for _ in range(config.EXP6_N_TRIALS):
        R = rng.normal(size=n)
        c = rng.uniform(-3.0, 3.0)
        lhs, rhs = difference_scale_invariance_check(R, c)
        max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < EXACT_TOL)}


def run() -> dict:
    rng = np.random.default_rng(config.EXP6_SEED)
    results = {
        "log_generator_equals_excess_growth_rate": check_log_generator_equals_excess_growth_rate(rng),
        "non_log_generators_do_not_reduce": check_non_log_generators_do_not_reduce(rng),
        "condition_D2_vanishing": check_condition_D2_vanishing(rng),
        "condition_D3_numeraire": check_condition_D3_numeraire(rng),
        "condition_D4_affine": check_condition_D4_affine(rng),
        "cauchy_equation_step": check_cauchy_equation_step(rng),
        "proposition_3_13_unweighted_exponential_mean": check_proposition_3_13_unweighted_exponential_mean(rng),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp6_characterization2.json").write_text(json.dumps(results, indent=2))
    print(f"exp6: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
