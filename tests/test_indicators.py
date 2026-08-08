from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nse_scanner.indicators.core import adx, atr, ema, macd, rsi, true_range
from nse_scanner.indicators.pipeline import compute_indicators
from nse_scanner.indicators.supertrend import supertrend
from nse_scanner.indicators.volume import volume_ratio


def test_ema_matches_manual_recursion():
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = ema(series, 3)
    alpha = 2 / (3 + 1)
    manual = series.iloc[0]
    for value in series.iloc[1:]:
        manual = alpha * value + (1 - alpha) * manual
    assert result.iloc[:2].isna().all()
    assert result.iloc[-1] == pytest.approx(manual)


def test_rsi_bounds_and_all_up_moves():
    up = pd.Series(np.arange(1, 60, dtype=float))
    result = rsi(up, 14).dropna()
    assert (result <= 100.0).all() and (result >= 0.0).all()
    assert result.iloc[-1] > 99.0


def test_rsi_all_down_moves_is_low():
    down = pd.Series(np.arange(60, 1, -1, dtype=float))
    result = rsi(down, 14).dropna()
    assert result.iloc[-1] < 1.0


def test_true_range_uses_previous_close():
    high = pd.Series([10.0, 12.0])
    low = pd.Series([9.0, 11.0])
    close = pd.Series([9.5, 11.5])
    tr = true_range(high, low, close)
    assert tr.iloc[1] == 2.5  # 12 - 9.5 gap dominates the 1.0 bar range


def test_macd_signal_relationship():
    series = pd.Series(np.linspace(100, 200, 200))
    line, signal, hist = macd(series)
    valid = hist.dropna()
    assert np.allclose(valid, (line - signal).dropna())
    assert line.dropna().iloc[-1] > 0  # rising series => positive MACD


def test_atr_and_adx_are_non_negative(trending_frame):
    a = atr(trending_frame["high"], trending_frame["low"], trending_frame["close"], 14).dropna()
    adx_series, plus_di, minus_di = adx(
        trending_frame["high"], trending_frame["low"], trending_frame["close"], 14
    )
    assert (a > 0).all()
    assert (adx_series.dropna() >= 0).all()
    assert (plus_di.dropna() >= 0).all() and (minus_di.dropna() >= 0).all()


def test_adx_detects_strong_trend(trending_frame):
    adx_series, plus_di, minus_di = adx(
        trending_frame["high"], trending_frame["low"], trending_frame["close"], 14
    )
    assert plus_di.dropna().iloc[-1] > minus_di.dropna().iloc[-1]


def test_supertrend_is_bullish_in_uptrend(trending_frame):
    st = supertrend(trending_frame["high"], trending_frame["low"], trending_frame["close"])
    assert bool(st["st_bullish"].iloc[-1]) is True
    assert st["supertrend"].iloc[-1] < trending_frame["close"].iloc[-1]


def test_volume_ratio_excludes_current_bar():
    volume = pd.Series([100.0] * 20 + [300.0])
    ratio = volume_ratio(volume, 20)
    assert ratio.iloc[-1] == 3.0


def test_pipeline_adds_all_columns_and_is_causal(trending_frame, cfg):
    full = compute_indicators(trending_frame, cfg)
    for column in ["ema_fast", "ema_mid", "ema_slow", "rsi", "macd", "adx", "atr",
                   "supertrend", "st_bullish", "volume_ratio"]:
        assert column in full.columns

    # Truncating the frame must not change already-computed values.
    cut = 500
    partial = compute_indicators(trending_frame.iloc[:cut], cfg)
    for column in ["ema_fast", "rsi", "macd", "adx", "atr"]:
        np.testing.assert_allclose(
            partial[column].iloc[-1], full[column].iloc[cut - 1], rtol=1e-9
        )
