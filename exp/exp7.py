"""Experiment 7: Axiomatic Characterization III, the excess growth rate as a
logarithmic (Bregman-type) divergence of an exponentially concave generator
(Section 3.3, Proposition 3.17, Theorem 3.19, Theorem 3.14, Remark 3.20).

Reproduces: the identity between the finite-difference logarithmic divergence
L_phi of the cross-entropy generator phi = -H^x(pi||.) and the analytic
excess-growth-rate divergence Gamma_pi(q||p) (equation 3.19); exponential
concavity of that generator; perturbation invariance (equation 3.22), which
holds for the cross-entropy generator but fails for a Renyi-entropy-type
generator (Example 3.18 pattern); the portfolio map recovering pi itself
(Section 3.3); Theorem 3.14 (translation invariance of the Bregman divergence
holds only for quadratic generators); and the Fisher-Rao Taylor expansion of
Remark 3.20 (equation 3.26). Results are written to
``results/exp7_characterization3.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from src import config
from src.axioms_divergence import (
    bregman_divergence,
    exponential_concavity_second_derivative,
    fisher_rao_taylor_gap,
    logarithmic_divergence,
    logarithmic_divergence_cross_entropy_analytic,
    perturbation_invariance_gap,
    phi_cross_entropy,
    portfolio_map,
    quadratic_phi,
    quartic_phi,
    translation_invariance_gap,
)
from src.simplex_ops import as_array, excess_growth_rate_divergence, random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Finite-difference gradient checks (directional_derivative, logarithmic_divergence,
# portfolio_map, perturbation_invariance_gap) all use central differences with step
# config.EXP7_FD_STEP = 1e-6; the resulting truncation error is O(h^2) ~ 1e-12 for the
# derivative itself, but is amplified by further finite differences / log()
# compositions, so a looser tolerance of 1e-4 is used for those checks.
FD_TOL = 1e-4
EXACT_TOL = 1e-9


def make_phi_renyi(pi: np.ndarray, alpha: float = 0.5) -> Callable[[np.ndarray], float]:
    """Renyi-entropy-type generator, phi(p) = 1/(alpha-1) * log(sum_i pi_i p_i^(alpha-1)),
    Example 3.18 pattern. This is exponentially concave but is NOT the cross-entropy
    generator of pi, so perturbation invariance (equation 3.22) is expected to fail.
    """
    pi = as_array(pi)

    def phi(p: np.ndarray) -> float:
        p = as_array(p)
        return float(np.log(np.sum(pi * p ** (alpha - 1.0))) / (alpha - 1.0))

    return phi


def _random_tangent(n: int, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """A random vector in R^n with sum(v) = 0 (tangent to the simplex)."""
    v = rng.normal(size=n) * scale
    return v - v.mean()


def check_cross_entropy_generator_matches_divergence(rng: np.random.Generator) -> dict:
    """Proposition 3.17/Theorem 3.19: L_phi(q||p) for phi=-H^x(pi||.) equals Gamma_pi(q||p)."""
    n = config.EXP7_DIMENSION
    max_abs_diff_fd_vs_analytic = 0.0
    max_abs_diff_analytic_vs_direct = 0.0
    for _ in range(config.EXP7_N_TRIALS):
        pi = random_simplex_point(n, rng, alpha=2.0)
        q = random_simplex_point(n, rng, alpha=2.0)
        p = random_simplex_point(n, rng, alpha=2.0)
        phi = phi_cross_entropy(pi)
        fd_val = logarithmic_divergence(phi, q, p, h=config.EXP7_FD_STEP)
        analytic_val = logarithmic_divergence_cross_entropy_analytic(pi, q, p)
        direct_val = excess_growth_rate_divergence(pi, q, p)
        max_abs_diff_fd_vs_analytic = max(max_abs_diff_fd_vs_analytic, abs(fd_val - analytic_val))
        max_abs_diff_analytic_vs_direct = max(max_abs_diff_analytic_vs_direct, abs(analytic_val - direct_val))
    return {
        "max_abs_diff_fd_vs_analytic": max_abs_diff_fd_vs_analytic,
        "max_abs_diff_analytic_vs_direct": max_abs_diff_analytic_vs_direct,
        "passed": bool(max_abs_diff_fd_vs_analytic < FD_TOL and max_abs_diff_analytic_vs_direct < EXACT_TOL),
    }


def check_exponential_concavity(rng: np.random.Generator) -> dict:
    """phi=phi_cross_entropy(pi) is exponentially concave: d^2/dt^2 exp(phi(p+tv))|_0 <= 0."""
    n = config.EXP7_DIMENSION
    max_second_derivative = -np.inf
    for _ in range(config.EXP7_N_TRIALS):
        pi = random_simplex_point(n, rng, alpha=2.0)
        p = random_simplex_point(n, rng, alpha=5.0)  # away from the boundary, for FD stability
        v = _random_tangent(n, rng, scale=0.05)
        phi = phi_cross_entropy(pi)
        second_derivative = exponential_concavity_second_derivative(phi, p, v)
        max_second_derivative = max(max_second_derivative, second_derivative)
    # Small positive tolerance: second-order central finite differences carry an
    # O(h^2) truncation error, so values must be <= 0 only up to that noise floor.
    tol = 1e-6
    return {
        "max_second_derivative": max_second_derivative,
        "passed": bool(max_second_derivative < tol),
    }


def check_perturbation_invariance(rng: np.random.Generator) -> dict:
    """Equation (3.22): perturbation invariance holds for phi_cross_entropy(pi),
    fails for the Renyi-type generator (Example 3.18 pattern)."""
    n = config.EXP7_DIMENSION
    max_abs_diff_cross_entropy = 0.0
    max_abs_diff_renyi = 0.0
    for _ in range(config.EXP7_N_TRIALS):
        pi = random_simplex_point(n, rng, alpha=2.0)
        p = random_simplex_point(n, rng, alpha=2.0)
        q = random_simplex_point(n, rng, alpha=2.0)
        h_vec = random_simplex_point(n, rng, alpha=2.0)

        phi_ce = phi_cross_entropy(pi)
        lhs_ce, rhs_ce = perturbation_invariance_gap(phi_ce, p, q, h_vec, h=config.EXP7_FD_STEP)
        max_abs_diff_cross_entropy = max(max_abs_diff_cross_entropy, abs(lhs_ce - rhs_ce))

        phi_renyi = make_phi_renyi(pi, alpha=0.5)
        lhs_r, rhs_r = perturbation_invariance_gap(phi_renyi, p, q, h_vec, h=config.EXP7_FD_STEP)
        max_abs_diff_renyi = max(max_abs_diff_renyi, abs(lhs_r - rhs_r))

    cross_entropy_invariant = max_abs_diff_cross_entropy < FD_TOL
    renyi_fails = max_abs_diff_renyi > 1e-3
    return {
        "max_abs_diff_cross_entropy": max_abs_diff_cross_entropy,
        "max_abs_diff_renyi": max_abs_diff_renyi,
        "cross_entropy_satisfies_perturbation_invariance": bool(cross_entropy_invariant),
        "renyi_fails_perturbation_invariance": bool(renyi_fails),
        "passed": bool(cross_entropy_invariant and renyi_fails),
    }


def check_portfolio_map(rng: np.random.Generator) -> dict:
    """Section 3.3: for phi=phi_cross_entropy(pi), pi(p) == pi for all p (not p itself)."""
    n = config.EXP7_DIMENSION
    max_abs_diff = 0.0
    for _ in range(config.EXP7_N_TRIALS):
        pi = random_simplex_point(n, rng, alpha=2.0)
        p = random_simplex_point(n, rng, alpha=2.0)
        phi = phi_cross_entropy(pi)
        pi_of_p = portfolio_map(phi, p, h=config.EXP7_FD_STEP)
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(pi_of_p - pi))))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < FD_TOL)}


def check_translation_invariance_quadratic_vs_quartic(rng: np.random.Generator) -> dict:
    """Theorem 3.14: Bregman translation invariance holds for quadratic_phi, fails for quartic_phi."""
    n = config.EXP7_DIMENSION
    max_abs_diff_quadratic = 0.0
    max_abs_diff_quartic = 0.0
    # The Bregman divergence of a quadratic form has an *exact* (zero-truncation-error)
    # central finite-difference directional derivative, so a tight step/tolerance suffices.
    h_quadratic = 1e-6
    for _ in range(config.EXP7_N_TRIALS):
        M = rng.normal(size=(n, n))
        A = M @ M.T + 0.1 * np.eye(n)  # symmetric positive-definite
        y = rng.normal(size=n)
        x = rng.normal(size=n)
        z = rng.normal(size=n)

        phi_quad = quadratic_phi(A)
        lhs_q, rhs_q = translation_invariance_gap(phi_quad, y, x, z, h=h_quadratic)
        max_abs_diff_quadratic = max(max_abs_diff_quadratic, abs(lhs_q - rhs_q))

        lhs_quartic, rhs_quartic = translation_invariance_gap(quartic_phi, y, x, z, h=config.EXP7_FD_STEP)
        max_abs_diff_quartic = max(max_abs_diff_quartic, abs(lhs_quartic - rhs_quartic))

    quadratic_invariant = max_abs_diff_quadratic < 1e-6
    quartic_fails = max_abs_diff_quartic > 1e-3
    return {
        "max_abs_diff_quadratic": max_abs_diff_quadratic,
        "max_abs_diff_quartic": max_abs_diff_quartic,
        "quadratic_satisfies_translation_invariance": bool(quadratic_invariant),
        "quartic_fails_translation_invariance": bool(quartic_fails),
        "passed": bool(quadratic_invariant and quartic_fails),
    }


def check_fisher_rao_taylor_expansion(rng: np.random.Generator) -> dict:
    """Remark 3.20, equation (3.26): the O(t^2) approximation's relative error shrinks as t -> 0."""
    n = config.EXP7_DIMENSION
    t_large = config.EXP7_TAYLOR_T
    t_small = t_large / 10.0
    n_shrinking = 0
    n_trials = config.EXP7_N_TRIALS
    for _ in range(n_trials):
        p = random_simplex_point(n, rng, alpha=5.0)
        v = _random_tangent(n, rng, scale=1.0)
        exact_large, approx_large = fisher_rao_taylor_gap(p, p, v, t_large)
        exact_small, approx_small = fisher_rao_taylor_gap(p, p, v, t_small)
        rel_err_large = abs(exact_large - approx_large) / (abs(exact_large) + 1e-15)
        rel_err_small = abs(exact_small - approx_small) / (abs(exact_small) + 1e-15)
        if rel_err_small < rel_err_large:
            n_shrinking += 1
    fraction_shrinking = n_shrinking / n_trials
    return {
        "fraction_trials_relative_error_shrinks": fraction_shrinking,
        "passed": bool(fraction_shrinking > 0.7),
    }


def run() -> dict:
    rng = np.random.default_rng(config.EXP7_SEED)
    results = {
        "cross_entropy_generator_matches_divergence": check_cross_entropy_generator_matches_divergence(rng),
        "exponential_concavity": check_exponential_concavity(rng),
        "perturbation_invariance": check_perturbation_invariance(rng),
        "portfolio_map": check_portfolio_map(rng),
        "translation_invariance_quadratic_vs_quartic": check_translation_invariance_quadratic_vs_quartic(rng),
        "fisher_rao_taylor_expansion": check_fisher_rao_taylor_expansion(rng),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp7_characterization3.json").write_text(json.dumps(results, indent=2))
    print(f"exp7: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
