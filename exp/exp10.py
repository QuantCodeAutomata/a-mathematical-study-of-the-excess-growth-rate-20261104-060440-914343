"""Experiment 10: empirical excess growth rate of the US stock market (Appendix A).

Builds an equally weighted portfolio of the largest actively traded US common
stocks and computes the excess growth rate Gamma(pi, R(t)) = log(mean(R(t)))
- mean(log(R(t))) (equation 1.3, pi = e_bar_n) over consecutive non-overlapping
20-trading-day periods, tracking both the per-period series and its cumulative
sum, as in Figure 2. Prices are loaded once through the QuantX Dataloader
(``data/data_loader.py``); constituent ranking uses Massive's current ticker
market capitalization (``data/data_loader.fetch_market_caps``) since CRSP's
point-in-time ranking is not reproduced here (see results/RESULTS.md,
Deviations from the paper, for the consequences of this substitution).

Run with ``python -m exp.exp10``. ``--full`` selects the paper's sample
period and universe size (``EXP10_START_DATE_PAPER``/``EXP10_END_DATE_PAPER``/
``EXP10_UNIVERSE_SIZE_PAPER``); without it, the executed, time-bounded
configuration (``EXP10_*_RUN``) is used.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.data_loader import fetch_market_caps, load_ohlcv
from src import config
from src.empirical_growth import compute_period_excess_growth, volatility_clustering_autocorrelation

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("exp10")


def select_universe(candidates: list[str], universe_size: int, as_of_date: str) -> tuple[list[str], pd.DataFrame]:
    """Rank ``candidates`` by Massive market capitalization and keep the top ``universe_size``."""
    caps = fetch_market_caps(candidates, as_of_date=None)  # endpoint only serves current caps
    caps = caps.dropna(subset=["market_cap"]).sort_values("market_cap", ascending=False)
    logger.info("market caps resolved for %d/%d candidates", len(caps), len(candidates))
    selected = caps["ticker"].head(universe_size).tolist()
    if len(selected) < universe_size:
        logger.warning("only %d of %d requested constituents have a resolvable market cap", len(selected), universe_size)
    return selected, caps


def run(full: bool = False) -> dict:
    if full:
        start_date, end_date = config.EXP10_START_DATE_PAPER, config.EXP10_END_DATE_PAPER
        universe_size = config.EXP10_UNIVERSE_SIZE_PAPER
    else:
        start_date, end_date = config.EXP10_START_DATE_RUN, config.EXP10_END_DATE_RUN
        universe_size = config.EXP10_UNIVERSE_SIZE_RUN

    logger.info(
        "exp10 configuration: start=%s end=%s universe_size=%d (full=%s); full paper "
        "configuration (%d names, %s to %s) requires the CRSP US Stock Database and is "
        "not reproduced here; run with --full to select these dates and universe size "
        "against the candidate pool used in this repository.",
        start_date, end_date, universe_size, full,
        config.EXP10_UNIVERSE_SIZE_PAPER, config.EXP10_START_DATE_PAPER, config.EXP10_END_DATE_PAPER,
    )

    universe, caps = select_universe(config.EXP10_CANDIDATE_TICKERS, universe_size, end_date)
    logger.info("selected universe (%d names): %s", len(universe), universe)

    # Market data: QuantX Dataloader -- https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    bars, meta = load_ohlcv(universe, start_date, end_date, timeframe="1d", identity_date=end_date)

    non_massive = meta.get("non_massive_source", {})
    if non_massive:
        logger.info("tickers loaded from a non-Massive source: %s", non_massive)
    if meta.get("failed"):
        logger.warning("tickers that failed to load: %s", meta["failed"])

    prices = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    logger.info(
        "price panel: %d trading dates from %s to %s, %d tickers with at least one bar",
        len(prices), prices.index.min().date(), prices.index.max().date(), prices.shape[1],
    )

    periods = compute_period_excess_growth(prices, config.EXP10_PERIOD_LENGTH_DAYS)
    if periods.empty:
        raise RuntimeError("no non-overlapping period produced a valid excess growth rate")

    autocorr = volatility_clustering_autocorrelation(periods["gamma"], max_lag=5)

    summary = {
        "configuration": "full" if full else "run",
        "start_date_requested": start_date,
        "end_date_requested": end_date,
        "universe_size_requested": universe_size,
        "universe": universe,
        "universe_resolved": len(universe),
        "period_length_trading_days": config.EXP10_PERIOD_LENGTH_DAYS,
        "n_periods": len(periods),
        "date_range_realized": [str(periods["period_start"].min().date()), str(periods["period_end"].max().date())],
        "mean_gamma_per_period": float(periods["gamma"].mean()),
        "std_gamma_per_period": float(periods["gamma"].std()),
        "min_gamma_per_period": float(periods["gamma"].min()),
        "max_gamma_per_period": float(periods["gamma"].max()),
        "cumulative_gamma_final": float(periods["cumulative_gamma"].iloc[-1]),
        "gamma_nonnegative_fraction": float((periods["gamma"] >= -1e-10).mean()),
        "abs_gamma_autocorrelation": autocorr,
        "non_massive_source": non_massive,
        "failed_tickers": meta.get("failed", {}),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    periods.to_csv(RESULTS_DIR / "exp10_period_series.csv", index=False)
    (RESULTS_DIR / "exp10_empirical_growth.json").write_text(json.dumps(summary, indent=2, default=str))

    fig, ax1 = plt.subplots(figsize=(11, 5))
    dates = pd.to_datetime(periods["period_end"])
    ax1.plot(dates, periods["gamma"], color="tab:blue", linewidth=0.8, label="per-period Gamma(pi,R(t))")
    ax1.set_xlabel("date")
    ax1.set_ylabel("per-period excess growth rate", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(dates, periods["cumulative_gamma"], color="tab:red", linewidth=1.5, label="cumulative Gamma")
    ax2.set_ylabel("cumulative excess growth rate", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    fig.suptitle(f"Equally weighted excess growth rate, top {len(universe)} by market cap ({start_date} to {end_date})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp10_empirical_growth.png", dpi=150)
    plt.close(fig)

    logger.info("exp10 summary: %s", {k: v for k, v in summary.items() if k not in ("universe", "non_massive_source", "failed_tickers")})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use the paper's sample period and universe size")
    args = parser.parse_args()
    run(full=args.full)
