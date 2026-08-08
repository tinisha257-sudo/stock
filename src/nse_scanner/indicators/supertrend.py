"""ATR-based Supertrend."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nse_scanner.indicators.core import atr


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """Return a frame with ``supertrend`` line and boolean ``st_bullish``."""
    atr_series = atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + multiplier * atr_series
    lower_basic = hl2 - multiplier * atr_series

    n = len(close)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    direction = np.zeros(n, dtype=bool)
    line = np.full(n, np.nan)

    c = close.to_numpy(dtype=float)
    ub = upper_basic.to_numpy(dtype=float)
    lb = lower_basic.to_numpy(dtype=float)

    started = False
    for i in range(n):
        if np.isnan(ub[i]) or np.isnan(lb[i]):
            continue
        if not started:
            upper[i], lower[i] = ub[i], lb[i]
            direction[i] = c[i] >= lower[i]
            line[i] = lower[i] if direction[i] else upper[i]
            started = True
            continue
        prev_upper = upper[i - 1] if not np.isnan(upper[i - 1]) else ub[i]
        prev_lower = lower[i - 1] if not np.isnan(lower[i - 1]) else lb[i]
        upper[i] = ub[i] if (ub[i] < prev_upper or c[i - 1] > prev_upper) else prev_upper
        lower[i] = lb[i] if (lb[i] > prev_lower or c[i - 1] < prev_lower) else prev_lower
        if c[i] > upper[i]:
            direction[i] = True
        elif c[i] < lower[i]:
            direction[i] = False
        else:
            direction[i] = direction[i - 1]
        line[i] = lower[i] if direction[i] else upper[i]

    return pd.DataFrame(
        {"supertrend": line, "st_bullish": direction},
        index=close.index,
    )
