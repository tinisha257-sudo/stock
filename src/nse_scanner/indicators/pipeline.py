"""Compute the full indicator set required by the strategy layers."""

from __future__ import annotations

import pandas as pd

from nse_scanner.config import StrategyConfig
from nse_scanner.indicators.core import adx, atr, ema, macd, rsi
from nse_scanner.indicators.supertrend import supertrend
from nse_scanner.indicators.volume import volume_ratio


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Return ``df`` with all indicator columns appended.

    The input is never mutated, and every indicator is causal: the value at bar
    ``i`` depends only on bars ``<= i``.
    """
    p = cfg.indicators
    out = df.copy()
    close, high, low, vol = out["close"], out["high"], out["low"], out["volume"]

    out["ema_fast"] = ema(close, p["ema_fast"])
    out["ema_mid"] = ema(close, p["ema_mid"])
    out["ema_slow"] = ema(close, p["ema_slow"])
    out["rsi"] = rsi(close, p["rsi_period"])

    macd_line, signal_line, hist = macd(close, p["macd_fast"], p["macd_slow"], p["macd_signal"])
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist

    adx_series, plus_di, minus_di = adx(high, low, close, p["adx_period"])
    out["adx"] = adx_series
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    out["atr"] = atr(high, low, close, p["atr_period"])
    st = supertrend(high, low, close, p["supertrend_period"], p["supertrend_multiplier"])
    out["supertrend"] = st["supertrend"]
    out["st_bullish"] = st["st_bullish"]
    out["volume_ratio"] = volume_ratio(vol, p["volume_avg_period"])
    return out


def warmup_bars(cfg: StrategyConfig) -> int:
    """Minimum bars needed before indicator values are trustworthy."""
    p = cfg.indicators
    return max(p["ema_slow"], p["macd_slow"] + p["macd_signal"], p["adx_period"] * 3) + 10
