"""Core excess growth rate and Aitchison simplex geometry.

Custom implementation of Definition 1.1, equations (1.3)-(1.5), and the
simplicial operations of Section 2.1 (closure, perturbation, powering,
componentwise inverse) of Campbell and Wong, "A Mathematical Study of the
Excess Growth Rate". No existing quantitative library implements the
Aitchison-geometry operations on the simplex or the excess growth rate
functional itself, so these are implemented directly from the paper's
equations.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

ArrayLike = np.ndarray


def as_array(x) -> np.ndarray:
    """Cast input to a 1-D float numpy array."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError("expected a 1-D vector")
    return arr


def support_mask(x: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """Boolean support indicator supp(x) = {i : x_i > 0} (paper, p.1)."""
    x = as_array(x)
    return x > tol


def random_simplex_point(n: int, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    """Sample pi in the open simplex Delta_n^o via a symmetric Dirichlet(alpha)."""
    return rng.dirichlet(np.full(n, alpha))


def closure(x: ArrayLike, support: np.ndarray | None = None) -> np.ndarray:
    """Closure operator C[x] (or C_pi[x] when ``support`` is given).

    Implements (C_pi[x])_i = x_i / sum_{j in supp(pi)} x_j for i in supp(pi),
    and 0 otherwise (Section 2.1, equation (2.4)). When ``support`` is None,
    the support used is supp(x) itself, which is the convention for the
    unsubscripted closure C[x] of equation (2.5) applied to a strictly
    positive vector such as a Gamma sample.
    """
    x = as_array(x)
    mask = support_mask(x) if support is None else np.asarray(support, dtype=bool)
    out = np.zeros_like(x)
    total = x[mask].sum()
    if total <= 0:
        raise ValueError("closure requires a strictly positive total mass on the support")
    out[mask] = x[mask] / total
    return out


def perturb(x: ArrayLike, y: ArrayLike, support: np.ndarray | None = None) -> np.ndarray:
    """Perturbation x (+)_pi y := C_pi[x * y] (Hadamard product then closure).

    With ``support=None`` this reduces to the ordinary Aitchison perturbation
    (p (+) q)_i = p_i q_i / sum_j p_j q_j used in Section 3.3, equation (3.22).
    """
    x = as_array(x)
    y = as_array(y)
    xy = x * y
    if support is None:
        support = support_mask(xy)
    return closure(xy, support)


def inverse(x: ArrayLike, support: np.ndarray | None = None) -> np.ndarray:
    """Componentwise-inverse-then-closure operator C[x^{-1}] (Section 2.1)."""
    x = as_array(x)
    mask = support_mask(x) if support is None else np.asarray(support, dtype=bool)
    inv = np.zeros_like(x)
    inv[mask] = 1.0 / x[mask]
    return closure(inv, mask)


def subtract(x: ArrayLike, y: ArrayLike, support: np.ndarray | None = None) -> np.ndarray:
    """Simplicial subtraction x (-)_pi y := x (+)_pi (C[y^{-1}])."""
    return perturb(x, inverse(y, support), support)


def power(alpha: float, x: ArrayLike, support: np.ndarray | None = None) -> np.ndarray:
    """Powering operation alpha (.) x := C[(x_i^alpha)] (Section 2.1)."""
    x = as_array(x)
    mask = support_mask(x) if support is None else np.asarray(support, dtype=bool)
    powered = np.zeros_like(x)
    powered[mask] = x[mask] ** alpha
    return closure(powered, mask)


def shannon_entropy(pi: ArrayLike) -> float:
    """Shannon entropy H(pi) = -sum pi_i log pi_i, with 0 log 0 := 0."""
    pi = as_array(pi)
    mask = support_mask(pi)
    return float(-np.sum(pi[mask] * np.log(pi[mask])))


def relative_entropy(p: ArrayLike, q: ArrayLike) -> float:
    """Relative entropy H(p || q), equation (2.15). +inf if supp(p) not subset supp(q)."""
    p = as_array(p)
    q = as_array(q)
    supp_p = support_mask(p)
    supp_q = support_mask(q)
    if np.any(supp_p & ~supp_q):
        return float("inf")
    return float(np.sum(p[supp_p] * np.log(p[supp_p] / q[supp_p])))


def excess_growth_rate_log(pi: ArrayLike, r: ArrayLike) -> float:
    """gamma(pi, r) = log(sum pi_i e^{r_i}) - sum pi_i r_i, equation (1.4).

    Computed with scipy.special.logsumexp for numerical stability (the
    log-sum-exp with weights b=pi is exactly log(sum_i pi_i exp(r_i))).
    """
    pi = as_array(pi)
    r = as_array(r)
    mask = support_mask(pi)
    if mask.sum() == 0:
        return 0.0
    log_weighted_sum = logsumexp(r[mask], b=pi[mask])
    return float(log_weighted_sum - np.sum(pi[mask] * r[mask]))


def excess_growth_rate(pi: ArrayLike, R: ArrayLike) -> float:
    """Gamma(pi, R), equation (1.3). Requires supp(pi) subset supp(R)."""
    pi = as_array(pi)
    R = as_array(R)
    mask = support_mask(pi)
    if np.any(R[mask] <= 0):
        raise ValueError("supp(pi) must be a subset of supp(R): R_i>0 required where pi_i>0")
    return excess_growth_rate_log(pi, np.log(R))


def excess_growth_rate_divergence(pi: ArrayLike, Y: ArrayLike, X: ArrayLike) -> float:
    """Gamma_pi(Y || X), equation (1.5): the excess growth rate as a divergence."""
    Y = as_array(Y)
    X = as_array(X)
    return excess_growth_rate(pi, Y / X)


def variance_weighted(pi: ArrayLike, r: ArrayLike) -> float:
    """Var_pi(r) = sum pi_i r_i^2 - (sum pi_i r_i)^2 (Example 2.6)."""
    pi = as_array(pi)
    r = as_array(r)
    mean = np.sum(pi * r)
    return float(np.sum(pi * r ** 2) - mean ** 2)


def composite_weights(pi: ArrayLike, p_list: list[ArrayLike]) -> np.ndarray:
    """Flattened composite distribution (pi o p): (pi o p)_{i,j} = pi_i * p^i_j, equation (2.6)."""
    pi = as_array(pi)
    if len(p_list) != len(pi):
        raise ValueError("p_list must contain one sub-distribution per asset group")
    return np.concatenate([pi[i] * as_array(p_list[i]) for i in range(len(pi))])


def chain_rule_sides(
    pi: ArrayLike,
    p_list: list[ArrayLike],
    R_list: list[ArrayLike],
    a: ArrayLike | None = None,
) -> tuple[float, float]:
    """Both sides of the chain rule, equations (2.7)-(2.8).

    LHS: Gamma(pi o p, a o R); RHS: Gamma(pi, a * <p, R>) + sum_i pi_i Gamma(p^i, R^i),
    where a o R scales every return in group i by a_i (default a = 1, equation (2.7)).
    """
    pi = as_array(pi)
    n = len(pi)
    if a is None:
        a = np.ones(n)
    else:
        a = as_array(a)
    group_returns = np.array([np.dot(as_array(p_list[i]), as_array(R_list[i])) for i in range(n)])
    scaled_group_returns = a * group_returns

    composite_pi = composite_weights(pi, p_list)
    composite_R = np.concatenate([a[i] * as_array(R_list[i]) for i in range(n)])
    lhs = excess_growth_rate(composite_pi, composite_R)

    rhs = excess_growth_rate(pi, scaled_group_returns)
    rhs += sum(pi[i] * excess_growth_rate(as_array(p_list[i]), as_array(R_list[i])) for i in range(n))
    return lhs, rhs
