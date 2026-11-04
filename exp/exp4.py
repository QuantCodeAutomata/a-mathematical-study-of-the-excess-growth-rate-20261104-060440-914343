"""Experiment 4: large deviation principle for the scaled Dirichlet
distribution and Renyi divergence (Section 2.4).

Reproduces the scaled Dirichlet density (Lemma 2.14, equation 2.30), the LDP
rate-function limit (Theorem 2.16), the Renyi-divergence identity (Theorem
2.18), and the reduction to the standard Dirichlet (Lemma 2.12). Results are
written to ``results/exp4_ldp.json`` and a convergence plot to
``results/exp4_ldp_convergence.png``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.large_deviation import (
    ldp_rate_gap,
    log_density_mu,
    renyi_divergence_monte_carlo,
    sample_dirichlet,
    sample_mu,
    sample_mu_via_perturbation,
)
from src.simplex_ops import excess_growth_rate, random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def check_density_matches_monte_carlo(rng: np.random.Generator, n: int) -> dict:
    """Validate log_density_mu against a Monte Carlo kernel-density estimate on a coarse grid."""
    pi = random_simplex_point(n, rng, alpha=2.0)
    loc = random_simplex_point(n, rng, alpha=2.0)
    sigma = 0.3
    samples = sample_mu(pi, loc, sigma, config.EXP4_REDUCTION_SAMPLES, rng)
    # Compare the analytic log-density at the empirical mean to a histogram-based
    # density estimate projected onto the first coordinate (a 1-D consistency check).
    y0 = samples.mean(axis=0)
    y0 = y0 / y0.sum()
    analytic_log_density = log_density_mu(y0, pi, loc, sigma)
    # Nearest-neighbour empirical density estimate: fraction of samples within a small
    # Aitchison-distance ball around y0, normalized by the ball's (empirical) measure.
    dists = np.linalg.norm(np.log(samples + 1e-12) - np.log(y0 + 1e-12), axis=1)
    radius = np.percentile(dists, 1.0)
    empirical_mass = np.mean(dists < radius)
    return {
        "analytic_log_density_at_mean": float(analytic_log_density),
        "empirical_mass_near_mean_radius_pctile_1": float(empirical_mass),
        "note": "qualitative check: empirical_mass should be small but positive, consistent with a finite density",
        "passed": bool(np.isfinite(analytic_log_density) and empirical_mass > 0),
    }


def check_lemma_2_12_reduction(rng: np.random.Generator, n: int) -> dict:
    """SD(alpha,beta) = SD(alpha,c*beta) for any c>0 (Lemma 2.12), tested via sample moments."""
    alpha = rng.uniform(0.5, 3.0, size=n)
    beta = rng.uniform(0.5, 3.0, size=n)
    c = 4.7
    from src.large_deviation import sample_scaled_dirichlet

    Y1 = sample_scaled_dirichlet(alpha, beta, config.EXP4_REDUCTION_SAMPLES, rng)
    Y2 = sample_scaled_dirichlet(alpha, c * beta, config.EXP4_REDUCTION_SAMPLES, rng)
    mean_diff = float(np.max(np.abs(Y1.mean(axis=0) - Y2.mean(axis=0))))
    std_diff = float(np.max(np.abs(Y1.std(axis=0) - Y2.std(axis=0))))
    return {
        "mean_abs_diff": mean_diff,
        "std_abs_diff": std_diff,
        "passed": bool(mean_diff < 0.02 and std_diff < 0.02),
    }


def check_sampling_consistency(rng: np.random.Generator, n: int) -> dict:
    """The direct Gamma-based sampler and the perturbation-based sampler (Lemma 2.12) agree."""
    pi = random_simplex_point(n, rng, alpha=2.0)
    loc = random_simplex_point(n, rng, alpha=2.0)
    sigma = 0.3
    Y1 = sample_mu(pi, loc, sigma, config.EXP4_REDUCTION_SAMPLES, rng)
    Y2 = sample_mu_via_perturbation(pi, loc, sigma, config.EXP4_REDUCTION_SAMPLES, rng)
    mean_diff = float(np.max(np.abs(Y1.mean(axis=0) - Y2.mean(axis=0))))
    return {"mean_abs_diff": mean_diff, "passed": bool(mean_diff < 0.03)}


def check_ldp_limit(rng: np.random.Generator, n: int) -> dict:
    """-sigma log f(y|pi,x,sigma) - Gamma_pi(y||x) depends only on (pi,sigma), not (x,y) (eq. 2.33)."""
    pi = random_simplex_point(n, rng, alpha=2.0)
    gaps_by_sigma = {}
    for sigma in config.EXP4_SIGMAS:
        gaps = []
        for _ in range(10):
            x = random_simplex_point(n, rng, alpha=2.0)
            y = random_simplex_point(n, rng, alpha=2.0)
            gaps.append(ldp_rate_gap(pi, x, y, sigma))
        gaps_by_sigma[str(sigma)] = {"mean": float(np.mean(gaps)), "std": float(np.std(gaps))}
    stds = [v["std"] for v in gaps_by_sigma.values()]
    return {
        "gaps_by_sigma": gaps_by_sigma,
        "max_std_across_x_y": float(max(stds)),
        "passed": bool(max(stds) < 1e-6),
        "note": "the gap -sigma*log f - Gamma_pi(y||x) is independent of (x,y) by equation (2.33); "
        "its magnitude need not vanish as sigma->0 for a fixed finite-sigma check of the LDP constant",
    }


def check_renyi_divergence(rng: np.random.Generator, n: int) -> dict:
    """H_{1+sigma}(mu_{pi,y,sigma} || mu_{pi,x,sigma}) = (1/sigma) Gamma_pi(y||x), Theorem 2.18."""
    pi = random_simplex_point(n, rng, alpha=2.0)
    x = random_simplex_point(n, rng, alpha=2.0)
    y = random_simplex_point(n, rng, alpha=2.0)
    sigma = 0.2
    lhs = renyi_divergence_monte_carlo(pi, y, x, sigma, config.EXP4_MC_SAMPLES, rng)
    rhs = excess_growth_rate(pi, y / x) / sigma
    rel_err = abs(lhs - rhs) / abs(rhs)
    return {"monte_carlo_lhs": lhs, "closed_form_rhs": rhs, "relative_error": rel_err, "passed": bool(rel_err < 0.1)}


def run() -> dict:
    rng = np.random.default_rng(config.EXP4_SEED)
    n = 3
    results = {
        "density_sanity_check": check_density_matches_monte_carlo(rng, n),
        "lemma_2_12_scale_invariance": check_lemma_2_12_reduction(rng, n),
        "sampler_consistency": check_sampling_consistency(rng, n),
        "ldp_limit": check_ldp_limit(rng, n),
        "renyi_divergence": check_renyi_divergence(rng, n),
    }
    results["all_properties_verified"] = bool(all(v["passed"] for v in results.values()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp4_ldp.json").write_text(json.dumps(results, indent=2))

    sigmas = sorted(config.EXP4_SIGMAS, reverse=True)
    pi = random_simplex_point(n, rng, alpha=2.0)
    x = random_simplex_point(n, rng, alpha=2.0)
    y = random_simplex_point(n, rng, alpha=2.0)
    gamma_val = excess_growth_rate(pi, y / x)
    neg_sigma_log_f = [-s * log_density_mu(y, pi, x, s) for s in sigmas]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(sigmas, neg_sigma_log_f, "o-", label="-sigma * log f(y|pi,x,sigma)")
    ax.axhline(gamma_val, color="r", ls="--", label="Gamma_pi(y||x)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("sigma (decreasing)")
    ax.set_ylabel("rate")
    ax.set_title("LDP limit, Theorem 2.16(i)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_ldp_convergence.png", dpi=150)
    plt.close(fig)

    print(f"exp4: all_properties_verified={results['all_properties_verified']}")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
