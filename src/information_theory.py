"""Helmholtz free energy, Gibbs variational principle and Campbell's measure.

Custom implementation of Section 2.2 (equations (2.16)-(2.20)) and Section 2.3
(equations (2.21)-(2.22)) of Campbell and Wong. These quantities (Helmholtz
free energy, Gibbs distribution, Campbell's measure of average code length)
are not provided by any standard quantitative-finance or statistics library,
so they are implemented directly from the paper's formulas. scipy.optimize is
used only as an independent numerical check of the closed-form variational
solutions.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.simplex_ops import (
    as_array,
    excess_growth_rate_log,
    relative_entropy,
    shannon_entropy,
    support_mask,
)


def helmholtz_free_energy(pi: np.ndarray, E: np.ndarray, beta: float) -> float:
    """A(pi, E, beta) = -(1/beta) log( sum_j pi_j exp(-beta E_j) ), equation (2.17)."""
    pi = as_array(pi)
    E = as_array(E)
    mask = support_mask(pi)
    log_Z = logsumexp(-beta * E[mask], b=pi[mask])
    return float(-log_Z / beta)


def average_energy(pi: np.ndarray, E: np.ndarray) -> float:
    """U(pi, E) = sum_j pi_j E_j."""
    pi = as_array(pi)
    E = as_array(E)
    mask = support_mask(pi)
    return float(np.sum(pi[mask] * E[mask]))


def gibbs_distribution(pi: np.ndarray, E: np.ndarray, beta: float) -> np.ndarray:
    """Gibbs distribution p*_i = pi_i exp(-beta E_i) / Z(pi,E,beta), equation (2.16)."""
    pi = as_array(pi)
    E = as_array(E)
    mask = support_mask(pi)
    log_unnorm = np.full_like(pi, -np.inf)
    log_unnorm[mask] = np.log(pi[mask]) - beta * E[mask]
    log_Z = logsumexp(log_unnorm[mask])
    p_star = np.zeros_like(pi)
    p_star[mask] = np.exp(log_unnorm[mask] - log_Z)
    return p_star


def gamma_from_energy(pi: np.ndarray, E: np.ndarray, beta: float) -> float:
    """Gamma(pi, R) with R = exp(-beta E), via gamma(pi, r) with r = -beta E."""
    pi = as_array(pi)
    E = as_array(E)
    return excess_growth_rate_log(pi, -beta * E)


def optimal_tilt(pi: np.ndarray, r: np.ndarray) -> np.ndarray:
    """p* = pi (+)_pi C[e^r], the maximizer of the variational representation (2.20).

    In coordinates p*_i = pi_i e^{r_i} / sum_j pi_j e^{r_j}, i.e. a softmax tilt of pi by r.
    """
    pi = as_array(pi)
    r = as_array(r)
    mask = support_mask(pi)
    log_unnorm = np.full_like(pi, -np.inf)
    log_unnorm[mask] = np.log(pi[mask]) + r[mask]
    log_Z = logsumexp(log_unnorm[mask])
    p_star = np.zeros_like(pi)
    p_star[mask] = np.exp(log_unnorm[mask] - log_Z)
    return p_star


def variational_objective(p: np.ndarray, pi: np.ndarray, r: np.ndarray) -> float:
    """<p - pi, r> - H(p || pi), the objective maximized in Proposition 2.8, equation (2.20)."""
    p = as_array(p)
    pi = as_array(pi)
    r = as_array(r)
    return float(np.dot(p - pi, r) - relative_entropy(p, pi))


def numeric_variational_sup(pi: np.ndarray, r: np.ndarray) -> tuple[float, np.ndarray]:
    """Numerically maximize <p-pi,r> - H(p||pi) over p in Delta_n with SLSQP.

    Used as an independent cross-check of the closed-form optimizer ``optimal_tilt``.
    """
    pi = as_array(pi)
    r = as_array(r)
    n = len(pi)
    support = support_mask(pi)

    def neg_objective(p_free: np.ndarray) -> float:
        p = np.zeros(n)
        p[support] = p_free
        return -variational_objective(p, pi, r)

    x0 = pi[support].copy()
    bounds = [(1e-10, 1.0)] * support.sum()
    constraints = {"type": "eq", "fun": lambda p_free: p_free.sum() - 1.0}
    res = minimize(neg_objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    p_opt = np.zeros(n)
    p_opt[support] = res.x
    return -res.fun, p_opt


def gibbs_variational_objective(p: np.ndarray, E: np.ndarray, beta: float, pi: np.ndarray) -> float:
    """<p,E> + (1/beta) H(p||pi), the objective minimized in Gibbs' principle (2.19)."""
    p = as_array(p)
    E = as_array(E)
    return float(np.dot(p, E) + relative_entropy(p, pi) / beta)


def numeric_gibbs_inf(pi: np.ndarray, E: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
    """Numerically minimize <p,E> + (1/beta)H(p||pi) over p in Delta_n with SLSQP."""
    pi = as_array(pi)
    E = as_array(E)
    n = len(pi)
    support = support_mask(pi)

    def objective(p_free: np.ndarray) -> float:
        p = np.zeros(n)
        p[support] = p_free
        return gibbs_variational_objective(p, E, beta, pi)

    x0 = pi[support].copy()
    bounds = [(1e-10, 1.0)] * support.sum()
    constraints = {"type": "eq", "fun": lambda p_free: p_free.sum() - 1.0}
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    p_opt = np.zeros(n)
    p_opt[support] = res.x
    return res.fun, p_opt


def campbell_measure(pi: np.ndarray, ell: np.ndarray, D: float, rho: float) -> float:
    """L_rho(pi, ell) = (1/rho) log_D( sum_i pi_i D^{rho ell_i} ), equation (2.21)."""
    pi = as_array(pi)
    ell = np.asarray(ell, dtype=float)
    log_D = np.log(D)
    mask = support_mask(pi)
    log_sum = logsumexp(rho * ell[mask] * log_D, b=pi[mask])
    return float(log_sum / (rho * log_D))


def shannon_code_length(pi: np.ndarray, ell: np.ndarray) -> float:
    """Shannon's expected code length S(pi, ell) = sum_i pi_i ell_i."""
    pi = as_array(pi)
    ell = np.asarray(ell, dtype=float)
    return float(np.sum(pi * ell))


def campbell_gap_via_gamma(pi: np.ndarray, ell: np.ndarray, D: float, rho: float) -> float:
    """(1/(rho log D)) Gamma(pi, R) with R_i = D^{rho ell_i}, equation (2.22)."""
    ell = np.asarray(ell, dtype=float)
    log_D = np.log(D)
    r = rho * ell * log_D
    gamma = excess_growth_rate_log(pi, r)
    return float(gamma / (rho * log_D))
