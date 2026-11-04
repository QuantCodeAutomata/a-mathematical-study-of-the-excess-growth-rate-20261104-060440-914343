"""Shared pytest configuration for the test suite."""
from __future__ import annotations

import os

import pytest


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", "market_data: tests that call the QuantX Dataloader API"
    )


@pytest.fixture(scope="session")
def reduced_market_data(request):
    """A small slice of real daily bars for the market_data tests of exp10.

    Three tickers, two years, loaded once per session through
    ``data/data_loader.load_ohlcv``, which caches the downloaded table under
    ``data/cache/`` (outside git) so repeated local test runs do not
    re-download it.
    """
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY is not set; skipping market_data test")

    from data.data_loader import load_ohlcv

    bars, meta = load_ohlcv(["AAPL", "MSFT", "JPM"], "2022-01-01", "2023-12-31", timeframe="1d")
    request.config.cache.set("exp10/last_meta_failed", meta.get("failed", {}))
    return bars
