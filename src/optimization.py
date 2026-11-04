"""Optimization of the (expected) excess growth rate (Section 4).

Custom implementation of the deterministic two-asset solution of Theorem 4.2,
the variational consequence of Proposition 4.4, the constrained problem of
Proposition C.4, and the expected-objective maximization of Section 4.2
(Theorem 4.6) together with the classical growth-optimal portfolio. These
closed-form and first-order-condition results are specific to the paper.
scipy.optimize.minimize (SLSQP) is used only as the numerical optimizer over
the simplex, which is the natural tool for the constrained concave program
of Sections 4.1-4.2; the paper does not prescribe a particular numerical
solver.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import logsumexp

from src.simplex_ops import as_array, excess_growth_rate_log


def gamma_objective(pi: np.ndarray, r: np.ndarray) -> float:
    return excess_growth_rate_log(pi, r)


def numeric_deterministic_argmax(r: np.ndarray, n_restarts: int = 8, seed: int = 0) -> tuple[np.ndarray, float]:
    """Numerically maximize gamma(pi, r) over pi in Delta_n via SLSQP (equation (4.3))."""
    r = as_array(r)
    n = len(r)
    rng = np.random.default_rng(seed)
    best_pi, best_val = None, -np.inf
    bounds = [(0.0, 1.0)] * n
    constraints = {"type": "eq", "fun": lambda p: p.sum() - 1.0}
    starts = [np.ones(n) / n] + [rng.dirichlet(np.ones(n)) for _ in range(n_restarts - 1)]
    for x0 in starts:
        res = minimize(lambda p: -gamma_objective(p, r), x0, method="SLSQP", bounds=bounds, constraints=constraints)
        if res.success and -res.fun > best_val:
            best_val = -res.fun
            best_pi = res.x
    best_pi = np.clip(best_pi, 0, None)
    best_pi /= best_pi.sum()
    return best_pi, best_val


def theorem_4_2_solution(r: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form maximizer and maximum value of gamma(pi, r), Theorem 4.2.

    Requires r to have n>=2 distinct coordinates; the optimizer is supported
    on the indices attaining max(r) and min(r).
    """
    r = as_array(r)
    n = len(r)
    if len(set(np.round(r, 12))) != n:
        raise ValueError("Theorem 4.2 requires n distinct coordinates of r")
    i_star = int(np.argmax(r))
    j_star = int(np.argmin(r))
    r_max, r_min = r[i_star], r[j_star]

    max_value = (
        np.log((np.exp(r_max) - np.exp(r_min)) / (r_max - r_min))
        - (np.exp(r_max) * r_min - np.exp(r_min) * r_max) / (np.exp(r_max) - np.exp(r_min))
        - 1.0
    )
    pi_i_star = (
        np.exp(r_max) - np.exp(r_min) - (r_max - r_min) * np.exp(r_min)
    ) / ((r_max - r_min) * (np.exp(r_max) - np.exp(r_min)))
    pi = np.zeros(n)
    pi[i_star] = pi_i_star
    pi[j_star] += 1.0 - pi_i_star  # handles i_star == j_star impossible since r distinct
    return pi, float(max_value)


def proposition_4_4_solution(r: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form solution of equation (4.5): lambda * max_pi gamma(pi, r/lambda).

    Returns (pi*, q*, value) where q* = pi* (+)_{pi*} C[e^{r/lambda}].
    """
    from src.simplex_ops import perturb

    r = as_array(r)
    pi_star, gamma_max = theorem_4_2_solution(r / lam)
    value = lam * gamma_max
    q_star = perturb(pi_star, np.exp(r / lam))
    return pi_star, q_star, float(value)


def constrained_problem_c4(r: np.ndarray, eta: float, lam_grid: np.ndarray) -> tuple[float, float]:
    """Proposition C.4: sup{<q-pi,r> : H(q||pi)<=eta} via the perspective-duality infimum over lambda>0.

    Evaluates the dual objective lambda * gamma(pi*(r/lambda), r/lambda) + lambda*log(lambda) + lambda*(eta-1)
    on ``lam_grid`` and returns (best value, best lambda).
    """
    r = as_array(r)
    best_val, best_lam = np.inf, lam_grid[0]
    for lam in lam_grid:
        _, gamma_max = theorem_4_2_solution(r / lam)
        val = lam * gamma_max + lam * np.log(lam) + lam * (eta - 1.0)
        if val < best_val:
            best_val, best_lam = val, lam
    return float(best_val), float(best_lam)


# --- Expected excess growth rate (Section 4.2) ------------------------------

def monte_carlo_log_returns(mean: np.ndarray, cov: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Sample log-return scenarios r ~ N(mean, cov) (a simulation model satisfying Assumption 4.5)."""
    return rng.multivariate_normal(mean, cov, size=n_samples)


def expected_objective(pi: np.ndarray, r_samples: np.ndarray, m: np.ndarray) -> float:
    """J(pi) = E[log<pi,R>] - <pi,m>, Monte Carlo estimate, equation (4.1)."""
    pi = as_array(pi)
    log_port_return = logsumexp(r_samples, b=pi, axis=1)  # log(sum_i pi_i exp(r_i)) per sample
    return float(np.mean(log_port_return) - np.dot(pi, m))


def growth_optimal_objective(pi: np.ndarray, r_samples: np.ndarray) -> float:
    """E[log<pi,R>], the classical Kelly growth-rate objective (Remark 4.7), Monte Carlo estimate."""
    pi = as_array(pi)
    log_port_return = logsumexp(r_samples, b=pi, axis=1)
    return float(np.mean(log_port_return))


def _maximize_simplex(objective, n: int, n_restarts: int, seed: int):
    rng = np.random.default_rng(seed)
    bounds = [(0.0, 1.0)] * n
    lin_con = LinearConstraint(np.ones((1, n)), 1.0, 1.0)
    best_pi, best_val = None, -np.inf
    starts = [np.ones(n) / n] + [rng.dirichlet(np.ones(n)) for _ in range(n_restarts - 1)]
    for x0 in starts:
        res = minimize(lambda p: -objective(p), x0, method="SLSQP", bounds=bounds, constraints=[lin_con])
        if res.success and -res.fun > best_val:
            best_val, best_pi = -res.fun, res.x
    best_pi = np.clip(best_pi, 0, None)
    best_pi /= best_pi.sum()
    return best_pi, best_val


def maximize_expected_excess_growth(r_samples: np.ndarray, m: np.ndarray, n_restarts: int = 6, seed: int = 0) -> tuple[np.ndarray, float]:
    """Numerically maximize J(pi) over Delta_n (equation (4.2)) via SLSQP."""
    n = r_samples.shape[1]
    return _maximize_simplex(lambda p: expected_objective(p, r_samples, m), n, n_restarts, seed)


def maximize_growth_optimal(r_samples: np.ndarray, n_restarts: int = 6, seed: int = 1) -> tuple[np.ndarray, float]:
    """Numerically maximize the growth-optimal (Kelly) objective E[log<pi,R>] over Delta_n."""
    n = r_samples.shape[1]
    return _maximize_simplex(lambda p: growth_optimal_objective(p, r_samples), n, n_restarts, seed)


def first_order_condition_gap(pi_test: np.ndarray, pi_star: np.ndarray, r_samples: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Theorem 4.6: E[<pi,R>/<pi*,R>] <= 1 + <pi-pi*, m>. Returns (LHS, RHS)."""
    pi_test = as_array(pi_test)
    pi_star = as_array(pi_star)
    R_samples = np.exp(r_samples)
    port_test = R_samples @ pi_test
    port_star = R_samples @ pi_star
    lhs = float(np.mean(port_test / port_star))
    rhs = float(1.0 + np.dot(pi_test - pi_star, m))
    return lhs, rhs


def corollary_4_8_gap(pi_test: np.ndarray, pi_star: np.ndarray, r_samples: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Corollary 4.8: E[log(<pi,R>/<pi*,R>)] <= log(1 + <pi-pi*,m>). Returns (LHS, RHS)."""
    pi_test = as_array(pi_test)
    pi_star = as_array(pi_star)
    R_samples = np.exp(r_samples)
    port_test = R_samples @ pi_test
    port_star = R_samples @ pi_star
    lhs = float(np.mean(np.log(port_test / port_star)))
    rhs_inner = 1.0 + np.dot(pi_test - pi_star, m)
    rhs = float(np.log(rhs_inner)) if rhs_inner > 0 else float("-inf")
    return lhs, rhs


def superdifferential_residual(pi_star: np.ndarray, r_samples: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Lemma C.6 residual: E[R/<pi*,R>] - m, which should be constant on supp(pi*) (equal to lambda)
    and <= that constant off the support."""
    pi_star = as_array(pi_star)
    R_samples = np.exp(r_samples)
    port_star = R_samples @ pi_star
    residual = np.mean(R_samples / port_star[:, None], axis=0) - m
    return residual
