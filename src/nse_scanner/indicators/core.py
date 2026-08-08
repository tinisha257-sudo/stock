"""Core technical indicators implemented directly on pandas.

Hand-rolled rather than delegating to TA-Lib so the project has no C-extension
dependency. RSI, ATR and ADX use Wilder's smoothing, matching the values shown
by TradingView and other standard charting platforms.
"""

from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's RMA: an EMA with alpha = 1/period."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = wilder_smooth(gain, period)
    avg_loss = wilder_smooth(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    out = 100.0 - (100.0 / (1.0 + rs))
    # A zero average loss means unbroken gains, i.e. RSI 100; keep the
    # warm-up period NaN so callers can tell "not ready" from a real value.
    out = out.astype(float).fillna(100.0)
    return out.where(avg_loss.notna(), other=float("nan"))


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line, signal_line, macd_line - signal_line


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return wilder_smooth(true_range(high, low, close), period)


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (adx, plus_di, minus_di)."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(0.0, index=high.index).where(
        ~((up_move > down_move) & (up_move > 0)), up_move
    )
    minus_dm = pd.Series(0.0, index=high.index).where(
        ~((down_move > up_move) & (down_move > 0)), down_move
    )
    tr_smooth = wilder_smooth(true_range(high, low, close), period)
    plus_di = 100.0 * wilder_smooth(plus_dm, period) / tr_smooth
    minus_di = 100.0 * wilder_smooth(minus_dm, period) / tr_smooth
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, pd.NA)
    return wilder_smooth(dx.fillna(0.0), period), plus_di, minus_di
