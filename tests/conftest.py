from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nse_scanner.config import load_strategy


@pytest.fixture(scope="session")
def cfg():
    return load_strategy()


def make_frame(rows: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    """Build an OHLCV frame from (open, high, low, close, volume) tuples."""
    index = pd.date_range("2025-01-01 09:15", periods=len(rows), freq="15min", tz="Asia/Kolkata")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=index)


@pytest.fixture
def trending_frame() -> pd.DataFrame:
    """A synthetic uptrend with noise, long enough to warm up EMA200."""
    rng = np.random.default_rng(42)
    n = 600
    drift = np.linspace(100.0, 160.0, n)
    noise = rng.normal(0.0, 0.4, n).cumsum() * 0.1
    close = drift + noise
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.5, n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.5, n)
    volume = rng.uniform(80_000, 200_000, n)
    index = pd.date_range("2025-01-01 09:15", periods=n, freq="15min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )
