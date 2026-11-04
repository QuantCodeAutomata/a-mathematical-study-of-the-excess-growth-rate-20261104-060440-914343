"""Characterization II: excess growth rate as the unique numeraire-invariant
Jensen gap (Section 3.2, Theorem 3.12, equation (3.6)).

Custom implementation: a gap function g(pi,R) = phi(<pi,R>) - <pi,phi(R)> for
a scalar generator phi, with the four conditions (D1)-(D4), and the Cauchy
functional-equation step (page 25-26) used in the proof that phi = log is the
only generator (up to an affine transformation) giving a numeraire-invariant
gap. No existing library covers this paper-specific functional-equation
argument.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from src.simplex_ops import as_array, support_mask


def gap_function(phi: Callable[[np.ndarray], np.ndarray], pi: np.ndarray, R: np.ndarray) -> float:
    """g(pi, R) = phi(<pi,R>) - sum_i pi_i phi(R_i), equation (3.6)."""
    pi = as_array(pi)
    R = as_array(R)
    mask = support_mask(pi)
    weighted_sum = np.dot(pi[mask], R[mask])
    return float(phi(np.array([weighted_sum]))[0] - np.dot(pi[mask], phi(R[mask])))


def phi_log(x: np.ndarray) -> np.ndarray:
    return np.log(x)


def phi_square(x: np.ndarray) -> np.ndarray:
    return x ** 2


def phi_sqrt(x: np.ndarray) -> np.ndarray:
    return np.sqrt(x)


def condition_D2_vanishing(phi: Callable, n: int, value: float = 2.5) -> float:
    """(D2): g(pi, R) = 0 when R is constant on supp(pi)."""
    pi = np.ones(n) / n
    R = np.full(n, value)
    return gap_function(phi, pi, R)


def condition_D3_numeraire(phi: Callable, pi: np.ndarray, R: np.ndarray, alpha: float) -> tuple[float, float]:
    """(D3): numeraire invariance g(pi, alpha*R) == g(pi, R)."""
    g_R = gap_function(phi, pi, R)
    g_alphaR = gap_function(phi, pi, alpha * R)
    return g_R, g_alphaR


def constant_mean_set_affine_check(
    phi: Callable, R: np.ndarray, mean: float, pi_samples: list[np.ndarray]
) -> np.ndarray:
    """(D4): evaluate g(pi, R) on several pi in the constant-mean set C_{m,R} = {pi: <pi,R>=m}.

    Returns the array of g values; the caller checks that g is affine in pi
    on this set (constant for n=2, i.e. a line for general n) by comparing
    against a least-squares affine fit.
    """
    return np.array([gap_function(phi, pi, R) for pi in pi_samples])


def sample_constant_mean_simplex_points(R: np.ndarray, mean: float, n_points: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sample pi in Delta_n with <pi, R> = mean, via rejection on random simplex draws projected onto the hyperplane.

    For n=2 the constant-mean set is a single point; for n>=3 it is an
    (n-2)-dimensional convex slice of the simplex. We parameterize by solving
    for one coordinate so that the mean constraint holds exactly, then
    rejection-sample for membership in the simplex.
    """
    n = len(R)
    pts: list[np.ndarray] = []
    attempts = 0
    while len(pts) < n_points and attempts < n_points * 200:
        attempts += 1
        free = rng.dirichlet(np.ones(n - 1)) * rng.uniform(0.2, 0.95)
        # Solve for the last coordinate given the first n-1 free weights (which sum to <1).
        pi_partial = free
        used_mass = pi_partial.sum()
        remaining_mass = 1.0 - used_mass
        if remaining_mass <= 1e-8:
            continue
        # <pi,R> = mean with pi_n = remaining_mass is enforced by adjusting pi_partial via
        # a 1-D correction along the direction R[:-1]-R[-1]; project pi_partial accordingly.
        direction = R[:-1] - R[-1]
        current_mean = np.dot(pi_partial, R[:-1]) + remaining_mass * R[-1]
        denom = np.dot(direction, direction)
        if denom < 1e-12:
            continue
        t = (mean - current_mean) / denom
        pi_adj = pi_partial + t * direction
        pi_n = 1.0 - pi_adj.sum()
        pi_full = np.append(pi_adj, pi_n)
        if np.all(pi_full >= -1e-9) and np.all(pi_full <= 1 + 1e-9):
            pi_full = np.clip(pi_full, 0, 1)
            pi_full /= pi_full.sum()
            pts.append(pi_full)
    return pts


def k_alpha(h: Callable[[np.ndarray], np.ndarray], alpha: float, u: np.ndarray) -> np.ndarray:
    """k_alpha(u) = h(alpha*u) - h(u), the quantity shown affine in u under (D3) (page 25)."""
    return h(alpha * u) - h(u)


def cauchy_check(psi: Callable[[np.ndarray], np.ndarray], x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check Cauchy's equation psi(x+y) = psi(x) + psi(y) for a candidate psi."""
    return psi(x + y), psi(x) + psi(y)


def unweighted_exponential_mean(R: np.ndarray) -> float:
    """log-sum-exp mean log( (1/n) sum_i e^{R_i} ) used in Proposition 3.13 (difference scale invariance)."""
    R = as_array(R)
    n = len(R)
    from scipy.special import logsumexp

    return float(logsumexp(R) - np.log(n))


def difference_scale_invariance_check(R: np.ndarray, c: float) -> tuple[float, float]:
    """Proposition 3.13: M(R + c*1) == M(R) + c for the unweighted exponential mean M."""
    R = as_array(R)
    return unweighted_exponential_mean(R + c), unweighted_exponential_mean(R) + c
