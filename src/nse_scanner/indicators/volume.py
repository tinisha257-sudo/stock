"""Volume participation measures."""

from __future__ import annotations

import pandas as pd

from nse_scanner.indicators.core import sma


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume relative to its trailing average (excluding the current bar)."""
    baseline = sma(volume, period).shift(1)
    return volume / baseline.replace(0.0, pd.NA)
