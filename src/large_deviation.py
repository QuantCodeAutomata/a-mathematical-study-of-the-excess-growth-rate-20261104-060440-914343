"""Scaled Dirichlet distribution, large deviations and Renyi divergence.

Custom implementation of Section 2.4 (Definition 2.11, Lemma 2.12, Lemma 2.14,
Theorem 2.16, Theorem 2.18) of Campbell and Wong. The scaled Dirichlet family
and its role as an excess-growth-rate large-deviation rate function and
Renyi-divergence kernel are specific to this paper; no standard library
implements them, so sampling and densities are coded directly from the
paper's equations. numpy.random.gamma supplies the underlying Gamma draws and
scipy.special.gammaln/logsumexp are used for numerically stable log-densities.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from src.simplex_ops import as_array, closure, excess_growth_rate, perturb, shannon_entropy


def sample_scaled_dirichlet(alpha: np.ndarray, beta: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Y ~ SD(alpha, beta): Y = C[X], X_i ~ Gamma(shape=alpha_i, scale=1/beta_i) (Def. 2.11)."""
    alpha = as_array(alpha)
    beta = as_array(beta)
    n = len(alpha)
    X = rng.gamma(shape=alpha, scale=1.0 / beta, size=(size, n))
    return X / X.sum(axis=1, keepdims=True)


def sample_dirichlet(alpha: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Z ~ D(alpha), the standard Dirichlet distribution (beta constant case)."""
    return rng.dirichlet(as_array(alpha), size=size)


def sample_mu(pi: np.ndarray, loc: np.ndarray, sigma: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from mu_{pi,loc,sigma} = SD(alpha=pi/sigma, beta=pi/loc), equation (2.28)."""
    pi = as_array(pi)
    loc = as_array(loc)
    alpha = pi / sigma
    beta = pi / loc
    return sample_scaled_dirichlet(alpha, beta, size, rng)


def sample_mu_via_perturbation(pi: np.ndarray, loc: np.ndarray, sigma: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample via Lemma 2.12: Y = C[loc/pi] (+) Z, Z ~ D(pi/sigma).

    An independent construction of the same law mu_{pi,loc,sigma}, used to
    cross-check the direct Gamma-based sampler ``sample_mu``.
    """
    pi = as_array(pi)
    loc = as_array(loc)
    beta_inv = closure(loc / pi)
    Z = sample_dirichlet(pi / sigma, size, rng)
    return np.array([perturb(beta_inv, z) for z in Z])


def log_density_mu(y: np.ndarray, pi: np.ndarray, loc: np.ndarray, sigma: float) -> float:
    """log f(y | pi, loc, sigma) with respect to the Aitchison measure, equation (2.30)."""
    y = as_array(y)
    pi = as_array(pi)
    loc = as_array(loc)
    n = len(pi)
    log_C = gammaln(1.0 / sigma) + 0.5 * np.log(n) - np.sum(gammaln(pi / sigma)) - shannon_entropy(pi) / sigma
    gamma_val = excess_growth_rate(pi, y / loc)
    return float(log_C - gamma_val / sigma)


def ldp_rate_gap(pi: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: float) -> float:
    """-sigma log f(y|pi,x,sigma) - Gamma_pi(y||x), which (2.33) shows is independent of x, y."""
    log_f = log_density_mu(y, pi, x, sigma)
    gamma_val = excess_growth_rate(pi, y / x)
    return float(-sigma * log_f - gamma_val)


def renyi_divergence_monte_carlo(
    pi: np.ndarray, y_loc: np.ndarray, x_loc: np.ndarray, sigma: float, size: int, rng: np.random.Generator
) -> float:
    """Monte Carlo estimate of H_{1+sigma}(mu_{pi,y,sigma} || mu_{pi,x,sigma}), definition (2.36).

    Writes the Renyi divergence as an importance-sampling expectation under
    mu_{pi,x,sigma}: H_{1+sigma} = (1/sigma) log E_{Z~mu_x}[(f_y(Z)/f_x(Z))^{1+sigma}].
    Because the normalizing constant of (2.30) depends only on (pi, sigma),
    it cancels in the ratio, so f_y(z)/f_x(z) = exp(-(Gamma_pi(z||y) - Gamma_pi(z||x))/sigma)
    and no density normalization constant needs to be evaluated.
    """
    pi = as_array(pi)
    y_loc = as_array(y_loc)
    x_loc = as_array(x_loc)
    samples = sample_mu(pi, x_loc, sigma, size, rng)
    # Vectorized excess growth rate Gamma(pi, R) = log(<pi,R>) - <pi, log R> applied to the
    # whole (size, n) batch at once (instead of a Python loop over `excess_growth_rate`):
    # this keeps the importance-sampling estimator fast enough to use a large enough `size`
    # to control the Monte Carlo variance of the (1+sigma)-power importance weight.
    log_samples = np.log(samples)
    R_y = samples / y_loc
    R_x = samples / x_loc
    gamma_y = np.log(R_y @ pi) - (log_samples - np.log(y_loc)) @ pi
    gamma_x = np.log(R_x @ pi) - (log_samples - np.log(x_loc)) @ pi
    log_ratio_power = -(1 + sigma) / sigma * (gamma_y - gamma_x)
    log_mean = logsumexp(log_ratio_power) - np.log(size)
    return float(log_mean / sigma)
