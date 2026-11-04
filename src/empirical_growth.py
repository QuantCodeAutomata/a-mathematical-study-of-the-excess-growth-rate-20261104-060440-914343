"""Empirical excess growth rate of an equally weighted equity universe.

Custom implementation of the period-by-period computation described in
Appendix A: for each non-overlapping period of ``period_length`` trading
days, the gross return R_i(t) = P_i(end)/P_i(start) of every constituent
with a price at both period endpoints is formed, the equal-weight vector
pi = e_bar_n = (1/n, ..., 1/n) is applied on the subset of constituents with
a valid price pair for that period (handling IPOs, delistings and other gaps
in a panel of daily close prices), and the excess growth rate Gamma(pi, R(t))
of equation (1.3) is evaluated with ``simplex_ops.excess_growth_rate``. No
existing quantitative library implements this bookkeeping over an evolving
panel, so it is implemented directly from the paper's equations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.simplex_ops import excess_growth_rate


def build_period_boundaries(dates: pd.DatetimeIndex, period_length: int) -> list[tuple[int, int]]:
    """Index pairs (start, end) of non-overlapping ``period_length``-day blocks.

    ``dates`` must be sorted ascending trading dates. Returns a list of
    (start_index, end_index) positions into ``dates`` such that each period
    spans ``period_length`` trading days (Appendix A: "consecutive 20-day
    periods"). The final partial block, if any, is dropped.
    """
    n = len(dates)
    if period_length < 1:
        raise ValueError("period_length must be a positive integer")
    boundaries = []
    start = 0
    while start + period_length < n:
        boundaries.append((start, start + period_length))
        start += period_length
    return boundaries


def compute_period_excess_growth(prices: pd.DataFrame, period_length: int) -> pd.DataFrame:
    """Per-period and cumulative excess growth rate of the equal-weight portfolio.

    Parameters
    ----------
    prices:
        Wide DataFrame indexed by trading date (ascending), one column per
        ticker, dividend-adjusted close prices with NaN where a ticker has no
        bar (not yet listed, delisted, or a non-trading gap).
    period_length:
        Number of trading days per non-overlapping period (``EXP10_PERIOD_LENGTH_DAYS``).

    Returns
    -------
    DataFrame with one row per period: ``period_start``, ``period_end``
    (calendar dates), ``n_assets`` (constituents with a valid price pair),
    ``gamma`` (Gamma(pi, R(t))), and ``cumulative_gamma`` (running sum).
    """
    prices = prices.sort_index()
    dates = prices.index
    boundaries = build_period_boundaries(dates, period_length)
    if not boundaries:
        raise ValueError("fewer trading dates than one period_length block")

    rows = []
    cumulative = 0.0
    for start_idx, end_idx in boundaries:
        start_date, end_date = dates[start_idx], dates[end_idx]
        start_prices = prices.iloc[start_idx]
        end_prices = prices.iloc[end_idx]
        valid = start_prices.notna() & end_prices.notna() & (start_prices > 0) & (end_prices > 0)
        n_assets = int(valid.sum())
        if n_assets < 2:
            continue
        gross_returns = (end_prices[valid] / start_prices[valid]).to_numpy(dtype=float)
        pi = np.full(n_assets, 1.0 / n_assets)
        gamma = excess_growth_rate(pi, gross_returns)
        cumulative += gamma
        rows.append({
            "period_start": start_date,
            "period_end": end_date,
            "n_assets": n_assets,
            "gamma": gamma,
            "cumulative_gamma": cumulative,
        })
    return pd.DataFrame(rows)


def volatility_clustering_autocorrelation(gamma: pd.Series, max_lag: int = 5) -> dict[int, float]:
    """Lag-1..max_lag autocorrelation of |gamma|, a volatility-clustering diagnostic.

    A positive autocorrelation of the absolute per-period excess growth rate
    indicates that periods of high relative volatility cluster in time, the
    qualitative property Appendix A reports for Figure 2.
    """
    abs_gamma = gamma.abs().to_numpy(dtype=float)
    out = {}
    for lag in range(1, max_lag + 1):
        if len(abs_gamma) <= lag:
            break
        out[lag] = float(np.corrcoef(abs_gamma[:-lag], abs_gamma[lag:])[0, 1])
    return out
