"""Experiment 3: Campbell's measure of average code length and Shannon
entropy (Section 2.3).

Reproduces the identity L_rho(pi,ell) - S(pi,ell) = (1/(rho log D)) Gamma(pi,R)
with R_i = D^{rho ell_i} (equation 2.22), the Shannon limit rho->0, and the
max-length limit rho->infinity. Results are written to
``results/exp3_campbell.json`` and a convergence plot to
``results/exp3_campbell_limits.png``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.information_theory import campbell_gap_via_gamma, campbell_measure, shannon_code_length
from src.simplex_ops import random_simplex_point

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def check_identity(pi: np.ndarray, ell: np.ndarray, rhos: np.ndarray, D: float) -> dict:
    max_abs_diff = 0.0
    for rho in rhos:
        L_rho = campbell_measure(pi, ell, D, rho)
        S = shannon_code_length(pi, ell)
        lhs = L_rho - S
        rhs = campbell_gap_via_gamma(pi, ell, D, rho)
        max_abs_diff = max(max_abs_diff, abs(lhs - rhs))
    return {"max_abs_diff": max_abs_diff, "passed": bool(max_abs_diff < 1e-9)}


def check_nonnegativity(pi: np.ndarray, ell: np.ndarray, rhos: np.ndarray, D: float) -> dict:
    min_gap = np.inf
    for rho in rhos:
        gap = campbell_measure(pi, ell, D, rho) - shannon_code_length(pi, ell)
        min_gap = min(min_gap, gap)
    return {"min_gap": float(min_gap), "passed": bool(min_gap >= -1e-9)}


def check_shannon_limit(pi: np.ndarray, ell: np.ndarray, D: float) -> dict:
    rho = config.EXP3_RHO_VALUES_LOG10
    small_rhos = np.logspace(-1, -8, 15)
    S = shannon_code_length(pi, ell)
    diffs = [abs(campbell_measure(pi, ell, D, r) - S) for r in small_rhos]
    return {
        "rhos": small_rhos.tolist(),
        "abs_diff_to_shannon": diffs,
        "converges": bool(diffs[-1] < diffs[0] and diffs[-1] < 1e-4),
    }


def check_max_limit(pi: np.ndarray, ell: np.ndarray, D: float) -> dict:
    large_rhos = np.logspace(1, 5, 15)
    max_ell = float(np.max(ell))
    diffs = [abs(campbell_measure(pi, ell, D, r) - max_ell) for r in large_rhos]
    return {
        "rhos": large_rhos.tolist(),
        "abs_diff_to_max_ell": diffs,
        "converges": bool(diffs[-1] < diffs[0] and diffs[-1] < 1e-3),
    }


def run() -> dict:
    rng = np.random.default_rng(config.EXP3_SEED)
    n = config.EXP3_DIMENSION
    pi = random_simplex_point(n, rng)
    ell = np.array(config.EXP3_ELL, dtype=float)
    log10_min, log10_max, count = config.EXP3_RHO_VALUES_LOG10
    rhos = np.logspace(log10_min, log10_max, count)

    results = {"pi": pi.tolist(), "ell": ell.tolist()}
    for D in config.EXP3_D_VALUES:
        results[f"D={D}"] = {
            "identity": check_identity(pi, ell, rhos, D),
            "nonnegativity": check_nonnegativity(pi, ell, rhos, D),
            "shannon_limit": check_shannon_limit(pi, ell, D),
            "max_limit": check_max_limit(pi, ell, D),
        }

    all_passed = all(
        results[f"D={D}"]["identity"]["passed"]
        and results[f"D={D}"]["nonnegativity"]["passed"]
        and results[f"D={D}"]["shannon_limit"]["converges"]
        and results[f"D={D}"]["max_limit"]["converges"]
        for D in config.EXP3_D_VALUES
    )
    results["all_properties_verified"] = bool(all_passed)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "exp3_campbell.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for D in config.EXP3_D_VALUES:
        L_vals = [campbell_measure(pi, ell, D, r) for r in rhos]
        axes[0].plot(rhos, L_vals, label=f"D={D}")
    axes[0].axhline(shannon_code_length(pi, ell), color="k", ls="--", label="Shannon S(pi,ell)")
    axes[0].axhline(float(np.max(ell)), color="grey", ls=":", label="max ell_i")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("rho")
    axes[0].set_ylabel("L_rho(pi, ell)")
    axes[0].set_title("Campbell's measure vs rho")
    axes[0].legend(fontsize=8)

    for D in config.EXP3_D_VALUES:
        gaps = [campbell_measure(pi, ell, D, r) - shannon_code_length(pi, ell) for r in rhos]
        axes[1].plot(rhos, gaps, label=f"D={D}")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("rho")
    axes[1].set_ylabel("L_rho - S  (>= 0)")
    axes[1].set_title("Campbell-Shannon gap, equation (2.22)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_campbell_limits.png", dpi=150)
    plt.close(fig)

    print(f"exp3: all_properties_verified={all_passed}")
    print(json.dumps({k: v for k, v in results.items() if k not in ("pi", "ell")}, indent=2))
    return results


if __name__ == "__main__":
    run()
