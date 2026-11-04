"""Characterization III: logarithmic divergence and perturbation invariance
(Section 3.3, Proposition 3.17, Theorem 3.19, Theorem 3.14, Remark 3.20).

Custom implementation of the logarithmic divergence L_phi, the cross-entropy
generator phi = -H^x(pi||.), the Aitchison perturbation-invariance test, the
Bregman divergence translation-invariance test (Theorem 3.14), and the
Fisher-Rao Taylor expansion (equation (3.26)). These are specific to the
paper's information-geometric argument and are implemented directly; no
standard library provides the logarithmic divergence of information
geometry.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.simplex_ops import as_array, excess_growth_rate_divergence, perturb


def cross_entropy(pi: np.ndarray, p: np.ndarray) -> float:
    """H^x(pi || p) = -sum_i pi_i log p_i, equation (3.18)."""
    pi = as_array(pi)
    p = as_array(p)
    return float(-np.sum(pi * np.log(p)))


def phi_cross_entropy(pi: np.ndarray) -> Callable[[np.ndarray], float]:
    """phi(p) = -H^x(pi||p) = sum_i pi_i log p_i, the generator of Proposition 3.17."""
    pi = as_array(pi)

    def phi(p: np.ndarray) -> float:
        p = as_array(p)
        return float(np.sum(pi * np.log(p)))

    return phi


def directional_derivative(phi: Callable[[np.ndarray], float], p: np.ndarray, direction: np.ndarray, h: float = 1e-6) -> float:
    """Central finite-difference directional derivative of phi at p along ``direction``."""
    p = as_array(p)
    direction = as_array(direction)
    return float((phi(p + h * direction) - phi(p - h * direction)) / (2 * h))


def logarithmic_divergence(phi: Callable[[np.ndarray], float], q: np.ndarray, p: np.ndarray, h: float = 1e-6) -> float:
    """L_phi(q||p) = log(1 + grad_{q-p} phi(p)) - (phi(q) - phi(p)), equation (3.17)."""
    q = as_array(q)
    p = as_array(p)
    grad_term = directional_derivative(phi, p, q - p, h)
    return float(np.log(1.0 + grad_term) - (phi(q) - phi(p)))


def logarithmic_divergence_cross_entropy_analytic(pi: np.ndarray, q: np.ndarray, p: np.ndarray) -> float:
    """Analytic L_phi(q||p) for phi=-H^x(pi||.): equals Gamma_pi(q||p), equation (3.19)."""
    return excess_growth_rate_divergence(pi, q, p)


def exponential_concavity_second_derivative(
    phi: Callable[[np.ndarray], float], p: np.ndarray, v: np.ndarray, h: float = 1e-4
) -> float:
    """Second finite difference of Phi=exp(phi) along a tangent direction v (sum(v)=0).

    Exponential concavity (Section 3.3) requires this to be <= 0.
    """
    p = as_array(p)
    v = as_array(v)
    phi_plus = np.exp(phi(p + h * v))
    phi_mid = np.exp(phi(p))
    phi_minus = np.exp(phi(p - h * v))
    return float((phi_plus - 2 * phi_mid + phi_minus) / h ** 2)


def perturbation_invariance_gap(phi: Callable[[np.ndarray], float], p: np.ndarray, q: np.ndarray, h_vec: np.ndarray, h: float = 1e-6) -> tuple[float, float]:
    """Check (3.22): L_phi(q(+)h || p(+)h) vs L_phi(q||p)."""
    p_pert = perturb(p, h_vec)
    q_pert = perturb(q, h_vec)
    lhs = logarithmic_divergence(phi, q_pert, p_pert, h)
    rhs = logarithmic_divergence(phi, q, p, h)
    return lhs, rhs


def portfolio_map(phi: Callable[[np.ndarray], float], p: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """pi_i(p) = p_i (1 + grad_{e_i - p} phi(p)), the portfolio map of Section 3.3."""
    p = as_array(p)
    n = len(p)
    out = np.zeros(n)
    for i in range(n):
        e_i = np.zeros(n)
        e_i[i] = 1.0
        grad = directional_derivative(phi, p, e_i - p, h)
        out[i] = p[i] * (1.0 + grad)
    return out


def bregman_divergence(phi: Callable[[np.ndarray], float], y: np.ndarray, x: np.ndarray, h: float = 1e-5) -> float:
    """B_phi(y||x) = phi(y) - phi(x) - grad_{y-x} phi(x), classical Bregman divergence."""
    y = as_array(y)
    x = as_array(x)
    grad_term = directional_derivative(phi, x, y - x, h)
    return float(phi(y) - phi(x) - grad_term)


def translation_invariance_gap(phi: Callable[[np.ndarray], float], y: np.ndarray, x: np.ndarray, z: np.ndarray, h: float = 1e-5) -> tuple[float, float]:
    """Theorem 3.14: check B_phi(y+z||x+z) == B_phi(y||x)."""
    lhs = bregman_divergence(phi, y + z, x + z, h)
    rhs = bregman_divergence(phi, y, x, h)
    return lhs, rhs


def quadratic_phi(A: np.ndarray) -> Callable[[np.ndarray], float]:
    """phi(x) = 0.5 x^T A x, a quadratic generator (should give a translation-invariant Bregman divergence)."""

    def phi(x: np.ndarray) -> float:
        x = as_array(x)
        return float(0.5 * x @ A @ x)

    return phi


def quartic_phi(x: np.ndarray) -> float:
    """phi(x) = sum x_i^4, a non-quadratic generator (Bregman divergence should fail translation invariance)."""
    x = as_array(x)
    return float(np.sum(x ** 4))


def fisher_rao_taylor_gap(pi: np.ndarray, p: np.ndarray, v: np.ndarray, t: float) -> tuple[float, float]:
    """Remark 3.20, equation (3.26): Gamma_p(p+tv || p) vs (t^2/2) sum_i pi_i v_i^2/p_i at pi=p.

    Here the reference weight in the divergence is taken equal to the base
    point p (as in the remark, "letting pi = p"), and v is tangent to the
    simplex (sum v = 0).
    """
    from src.simplex_ops import excess_growth_rate_divergence

    p = as_array(p)
    v = as_array(v)
    y = p + t * v
    exact = excess_growth_rate_divergence(p, y, p)
    approx = (t ** 2 / 2) * np.sum(v ** 2 / p)
    return exact, approx
