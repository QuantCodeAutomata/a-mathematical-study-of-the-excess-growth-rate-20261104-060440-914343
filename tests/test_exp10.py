"""Tests for the empirical excess growth rate pipeline of experiment 10
(Appendix A) in ``src/empirical_growth.py`` and ``exp/exp10.py``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.empirical_growth import (
    build_period_boundaries,
    compute_period_excess_growth,
    volatility_clustering_autocorrelation,
)


def _date_index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n)


def test_build_period_boundaries_counts_and_order():
    dates = _date_index(101)
    boundaries = build_period_boundaries(dates, period_length=20)
    assert len(boundaries) == 5  # 100 // 20, last partial block dropped
    assert boundaries[0] == (0, 20)
    assert boundaries[-1] == (80, 100)
    for (s0, e0), (s1, e1) in zip(boundaries, boundaries[1:]):
        assert e0 == s1  # non-overlapping, consecutive


def test_build_period_boundaries_rejects_nonpositive_length():
    with pytest.raises(ValueError):
        build_period_boundaries(_date_index(10), period_length=0)


def test_excess_growth_rate_zero_when_all_returns_equal():
    """Gamma(pi, R) = 0 when R is constant on supp(pi) (paper, Definition 1.1)."""
    dates = _date_index(41)
    n_assets = 4
    start_price = 100.0
    growth = 1.01
    prices = pd.DataFrame(
        np.outer(growth ** (np.arange(len(dates)) // 20), np.full(n_assets, start_price)),
        index=dates,
        columns=[f"A{i}" for i in range(n_assets)],
    )
    periods = compute_period_excess_growth(prices, period_length=20)
    assert len(periods) == 2
    assert np.allclose(periods["gamma"], 0.0, atol=1e-10)


def test_excess_growth_rate_nonnegative_for_dispersed_returns():
    """Gamma(pi, R) >= 0 by Jensen's inequality (concavity of log)."""
    rng = np.random.default_rng(0)
    dates = _date_index(201)
    n_assets = 6
    log_returns = rng.normal(0.0003, 0.01, size=(len(dates), n_assets))
    prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    prices = pd.DataFrame(prices, index=dates, columns=[f"A{i}" for i in range(n_assets)])
    periods = compute_period_excess_growth(prices, period_length=20)
    assert len(periods) > 0
    assert (periods["gamma"] >= -1e-10).all()
    assert periods["gamma"].max() > 0  # dispersed returns should yield a strictly positive gap


def test_cumulative_gamma_is_running_sum():
    rng = np.random.default_rng(1)
    dates = _date_index(161)
    n_assets = 5
    log_returns = rng.normal(0.0, 0.015, size=(len(dates), n_assets))
    prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    prices = pd.DataFrame(prices, index=dates, columns=[f"A{i}" for i in range(n_assets)])
    periods = compute_period_excess_growth(prices, period_length=20)
    assert np.allclose(periods["cumulative_gamma"].to_numpy(), np.cumsum(periods["gamma"].to_numpy()))


def test_missing_data_excludes_assets_without_a_full_period_price_pair():
    """A stock without a price at both period endpoints (IPO, delisting, gap)
    is excluded from that period's equal-weight portfolio rather than treated
    as a zero return; a period left with fewer than two priced constituents
    is dropped instead of producing a degenerate (always-zero) gamma."""
    dates = _date_index(41)
    prices = pd.DataFrame(
        {
            "A0": 100.0 * 1.01 ** (np.arange(len(dates)) // 20),
            "A1": 100.0 * 1.02 ** (np.arange(len(dates)) // 20),
            "A2": 100.0 * 1.015 ** (np.arange(len(dates)) // 20),
        },
        index=dates,
    )
    prices.loc[dates[:20], "A1"] = np.nan  # A1 has no price at the start of period 0
    periods = compute_period_excess_growth(prices, period_length=20)
    assert periods.iloc[0]["n_assets"] == 2  # only A0 and A2 priced throughout period 0
    assert periods.iloc[1]["n_assets"] == 3


def test_volatility_clustering_autocorrelation_range_and_length():
    gamma = pd.Series(np.abs(np.random.default_rng(2).normal(0, 1, 50)))
    autocorr = volatility_clustering_autocorrelation(gamma, max_lag=5)
    assert set(autocorr) == {1, 2, 3, 4, 5}
    for value in autocorr.values():
        assert -1.0 <= value <= 1.0


@pytest.mark.market_data
def test_exp10_pipeline_on_reduced_real_data(reduced_market_data):
    """The shared pipeline runs end-to-end on a small slice of real daily bars
    and produces a non-negative, non-empty per-period excess growth series."""
    bars = reduced_market_data
    prices = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    assert prices.shape[1] == 3
    periods = compute_period_excess_growth(prices, period_length=5)
    assert len(periods) > 0
    assert (periods["gamma"] >= -1e-9).all()
    assert periods["n_assets"].max() <= 3
