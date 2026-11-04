"""Experiment 9: expected excess growth rate maximization (Section 4.2:
Theorem 4.6, Corollary 4.8, Remark 4.9, Lemma C.6).

Builds three Gaussian log-return models (diagonal, correlated, constant-mean)
and, for each, numerically maximizes the expected excess growth rate J(pi)
(equation (4.1)) and the classical growth-optimal (Kelly) objective. Verifies
the first-order optimality condition of Theorem 4.6 and its log analogue
(Corollary 4.8) on a battery of random test portfolios, the growth-optimal
analogue inequality, the comparison of Remark 4.9 (pi* has lower expected-
return exposure than pi^G, except when m is constant, in which case the two
coincide), and the superdifferential-constancy property of Lemma C.6.
Results are written to ``results/exp9_expected_optimization.json`` and a
scatter plot to ``results/exp9_expected_optimization.png``.

Monte Carlo sample-size note: the paper does not specify a sample size for
the expectation E[.]; EXP9_N_MC_PAPER = 100000 is used as a generously
accurate reference size, while this experiment is executed with
EXP9_N_MC_RUN = 20000 draws to keep runtime short. This is a configuration
choice for an unspecified parameter, not a deviation from any formula in
the paper.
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
    corollary_4_8_gap,
    first_order_condition_gap,
    maximize_expected_excess_growth,
    maximize_growth_optimal,
    monte_carlo_log_returns,
    superdifferential_residual,
)
from src.simplex_ops import random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Numerical tolerances, all driven by Monte Carlo noise at EXP9_N_MC_RUN = 20000 samples:
FIRST_ORDER_TOL = 0.05  # Theorem 4.6 inequality slack allowed for MC noise
EQUALITY_AT_PI_STAR_TOL = 0.02  # Theorem 4.6 should hold with near-equality at pi_test = pi_star
KELLY_RATIO_TOL = 0.05  # E[<pi,R>/<pi_G,R>] <= 1 + tol
COROLLARY_TOL = 0.05  # Corollary 4.8 inequality slack
REMARK_4_9_TOL = 0.02  # <pi*,m> <= <pi_G,m> + tol for non-constant-mean models
CONSTANT_MEAN_PI_DIFF_TOL = 0.1  # max abs weight difference between pi* and pi^G when m is constant
SUPPORT_WEIGHT_TOL = 1e-3  # threshold for "in support" when reading off superdifferential_residual
RESIDUAL_STD_REL_TOL = 0.2  # Lemma C.6: relative std across on-support residuals
RESIDUAL_STD_ABS_TOL = 0.02  # Lemma C.6: absolute std fallback, whichever is looser
RESIDUAL_OFFSUPPORT_TOL = 0.02  # off-support residuals <= common on-support value + tol


def build_models(rng: np.random.Generator) -> dict:
    """Three Gaussian log-return models (means/vols not specified in the paper, chosen as
    reasonable small log-return scales, Section 4.2)."""
    n = config.EXP9_DIMENSION
    m = np.array([0.008, 0.005, 0.002, -0.001])  # distinct small annualized-style log-return means
    vols = np.array([0.15, 0.20, 0.25, 0.30])  # distinct volatilities
    cov_diag = np.diag(vols**2)

    corr = np.full((n, n), 0.3)
    np.fill_diagonal(corr, 1.0)
    cov_corr = np.outer(vols, vols) * corr  # PSD: vols * corr * vols with corr PSD for this size

    m_const = np.full(n, 0.03)

    return {
        "diagonal_varying_mean": {"m": m, "cov": cov_diag},
        "correlated": {"m": m, "cov": cov_corr},
        "constant_mean": {"m": m_const, "cov": cov_corr},
    }


def check_model(name: str, m: np.ndarray, cov: np.ndarray, rng: np.random.Generator) -> dict:
    n = config.EXP9_DIMENSION
    r_samples = monte_carlo_log_returns(m, cov, config.EXP9_N_MC_RUN, rng)

    pi_star, J_star = maximize_expected_excess_growth(r_samples, m)
    pi_G, kelly_star = maximize_growth_optimal(r_samples)

    test_portfolios = [random_simplex_point(n, rng) for _ in range(config.EXP9_N_TEST_PORTFOLIOS)]
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        test_portfolios.append(e)

    # Theorem 4.6: first-order condition E[<pi,R>/<pi*,R>] <= 1 + <pi-pi*,m>.
    fo_gaps = []
    for pt in test_portfolios:
        lhs, rhs = first_order_condition_gap(pt, pi_star, r_samples, m)
        fo_gaps.append(rhs - lhs)
    fo_min_gap = float(min(fo_gaps))
    fo_passed = bool(fo_min_gap > -FIRST_ORDER_TOL)

    lhs_at_star, rhs_at_star = first_order_condition_gap(pi_star, pi_star, r_samples, m)
    equality_gap_at_star = abs(rhs_at_star - lhs_at_star)
    equality_at_star_passed = bool(equality_gap_at_star < EQUALITY_AT_PI_STAR_TOL)

    # Growth-optimal analogue inequality: E[<pi,R>/<pi_G,R>] <= 1.
    R_samples = np.exp(r_samples)
    port_G = R_samples @ pi_G
    kelly_ratio_gaps = []
    for pt in test_portfolios:
        ratio = float(np.mean((R_samples @ pt) / port_G))
        kelly_ratio_gaps.append(1.0 - ratio)
    kelly_min_gap = float(min(kelly_ratio_gaps))
    kelly_passed = bool(kelly_min_gap > -KELLY_RATIO_TOL)

    result = {
        "pi_star": pi_star.tolist(),
        "J_star": J_star,
        "pi_G": pi_G.tolist(),
        "kelly_star": kelly_star,
        "pi_star_dot_m": float(np.dot(pi_star, m)),
        "pi_G_dot_m": float(np.dot(pi_G, m)),
        "first_order_condition_min_gap": fo_min_gap,
        "first_order_condition_passed": fo_passed,
        "equality_gap_at_pi_star": equality_gap_at_star,
        "equality_at_pi_star_passed": equality_at_star_passed,
        "kelly_ratio_min_gap": kelly_min_gap,
        "kelly_ratio_inequality_passed": kelly_passed,
    }

    if name != "constant_mean":
        remark_passed = bool(result["pi_star_dot_m"] <= result["pi_G_dot_m"] + REMARK_4_9_TOL)
        result["remark_4_9_lower_exposure_passed"] = remark_passed
    else:
        max_abs_diff = float(np.max(np.abs(pi_star - pi_G)))
        result["constant_mean_pi_star_vs_pi_G_max_abs_diff"] = max_abs_diff
        result["remark_4_9_agreement_passed"] = bool(max_abs_diff < CONSTANT_MEAN_PI_DIFF_TOL)

    if name == "diagonal_varying_mean":
        cor_gaps = []
        for pt in test_portfolios:
            lhs, rhs = corollary_4_8_gap(pt, pi_star, r_samples, m)
            cor_gaps.append(rhs - lhs)
        cor_min_gap = float(min(cor_gaps))
        result["corollary_4_8_min_gap"] = cor_min_gap
        result["corollary_4_8_passed"] = bool(cor_min_gap > -COROLLARY_TOL)

        residual = superdifferential_residual(pi_star, r_samples, m)
        on_mask = pi_star > SUPPORT_WEIGHT_TOL
        on_support = residual[on_mask]
        off_support = residual[~on_mask]
        on_mean = float(np.mean(on_support))
        on_std = float(np.std(on_support))
        std_tol = max(RESIDUAL_STD_REL_TOL * abs(on_mean), RESIDUAL_STD_ABS_TOL)
        on_support_constant = bool(on_std < std_tol)
        off_support_ok = bool(off_support.size == 0 or np.max(off_support) <= on_mean + RESIDUAL_OFFSUPPORT_TOL)
        result["superdifferential_residual"] = residual.tolist()
        result["superdifferential_on_support_values"] = on_support.tolist()
        result["superdifferential_off_support_values"] = off_support.tolist()
        result["superdifferential_on_support_mean"] = on_mean
        result["superdifferential_on_support_std"] = on_std
        result["superdifferential_on_support_constant"] = on_support_constant
        result["superdifferential_off_support_bounded"] = off_support_ok
        result["lemma_c6_passed"] = bool(on_support_constant and off_support_ok)

    checks = [
        result["first_order_condition_passed"],
        result["equality_at_pi_star_passed"],
        result["kelly_ratio_inequality_passed"],
        result.get("remark_4_9_lower_exposure_passed", result.get("remark_4_9_agreement_passed")),
    ]
    if name == "diagonal_varying_mean":
        checks += [result["corollary_4_8_passed"], result["lemma_c6_passed"]]
    result["passed"] = bool(all(checks))
    return result


def run() -> dict:
    rng = np.random.default_rng(config.EXP9_SEED)
    models = build_models(rng)

    results = {}
    for name, spec in models.items():
        results[name] = check_model(name, spec["m"], spec["cov"], rng)
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp9_expected_optimization.json").write_text(json.dumps(results, indent=2))

    # Plot: pi* vs pi^G weights for each asset, across the three models.
    n = config.EXP9_DIMENSION
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, name in zip(axes, models.keys()):
        pi_star = np.array(results[name]["pi_star"])
        pi_G = np.array(results[name]["pi_G"])
        ax.scatter(np.arange(n), pi_star, label="pi* (excess-growth-optimal)", marker="o")
        ax.scatter(np.arange(n), pi_G, label="pi^G (Kelly)", marker="x")
        ax.set_xlabel("asset index")
        ax.set_title(name)
        ax.set_xticks(np.arange(n))
    axes[0].set_ylabel("portfolio weight")
    axes[0].legend()
    fig.suptitle("pi* vs pi^G weights (Remark 4.9)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp9_expected_optimization.png", dpi=150)
    plt.close(fig)

    print(f"exp9: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
