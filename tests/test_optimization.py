"""Unit tests for src/optimization.py on small synthetic fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from src.optimization import (
    first_order_condition_gap,
    gamma_objective,
    maximize_expected_excess_growth,
    maximize_growth_optimal,
    theorem_4_2_solution,
)


def test_theorem_4_2_raises_on_repeated_entries() -> None:
    r = np.array([0.1, 0.5, 0.5, 0.9])
    with pytest.raises(ValueError):
        theorem_4_2_solution(r)


def test_theorem_4_2_matches_brute_force_grid_search_n2() -> None:
    """For n=2, r=[0,1], grid-search the simplex (parametrized by pi_1 in [0,1])
    directly over gamma_objective and compare to the closed form of Theorem 4.2."""
    r = np.array([0.0, 1.0])
    grid = np.linspace(0.0, 1.0, 20001)
    vals = [gamma_objective(np.array([1 - p1, p1]), r) for p1 in grid]
    best_idx = int(np.argmax(vals))
    brute_pi1, brute_val = grid[best_idx], vals[best_idx]

    pi_closed, val_closed = theorem_4_2_solution(r)

    assert abs(brute_val - val_closed) < 1e-5
    assert abs(brute_pi1 - pi_closed[1]) < 1e-3


@pytest.mark.parametrize("r", [np.array([0.1, 0.3, 0.5, 0.7, 0.9]), np.array([-1.0, -0.3, 0.2, 0.6, 1.2])])
def test_theorem_4_2_value_strictly_positive_for_distinct_r(r: np.ndarray) -> None:
    _, value = theorem_4_2_solution(r)
    assert value > 0.0


def test_maximize_expected_excess_growth_recovers_deterministic_theorem_4_2() -> None:
    """Sanity check (not the main run): with a degenerate, single-scenario Monte Carlo
    sample (r_samples constant across draws, m = that constant r), the expected
    objective J(pi) reduces exactly to gamma(pi, r), so the numerical maximizer of J
    should recover the closed-form solution of Theorem 4.2."""
    r = np.array([0.1, 0.3])
    n_samples = 50
    r_samples = np.tile(r, (n_samples, 1))
    m = r.copy()

    pi_star, _ = maximize_expected_excess_growth(r_samples, m, n_restarts=4, seed=0)
    pi_closed, _ = theorem_4_2_solution(r)

    assert np.max(np.abs(pi_star - pi_closed)) < 1e-2


def test_maximize_growth_optimal_recovers_corner_solution() -> None:
    """Sanity check (not the main run): with a degenerate, risk-free (constant
    r_samples) scenario, the classical Kelly objective log(sum pi_i e^{r_i}) is
    convex in pi, so its maximum over the simplex is a vertex -- the asset with
    the highest log-return."""
    r = np.array([0.1, 0.3])
    n_samples = 50
    r_samples = np.tile(r, (n_samples, 1))

    pi_G, _ = maximize_growth_optimal(r_samples, n_restarts=4, seed=1)
    expected = np.zeros(2)
    expected[int(np.argmax(r))] = 1.0

    assert np.max(np.abs(pi_G - expected)) < 1e-2


def test_first_order_condition_gap_ordering_direction() -> None:
    """Theorem 4.6: with the exact (closed-form) deterministic optimum pi*, LHS <= RHS
    should hold for an arbitrary test portfolio, in the degenerate (zero-noise) case."""
    r = np.array([0.1, 0.3])
    n_samples = 50
    r_samples = np.tile(r, (n_samples, 1))
    m = r.copy()
    pi_star, _ = theorem_4_2_solution(r)

    for pi_test in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.5, 0.5])):
        lhs, rhs = first_order_condition_gap(pi_test, pi_star, r_samples, m)
        assert lhs <= rhs + 1e-6
