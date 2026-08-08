"""Candlestick pattern detection (requirement Slide 5).

Every detector is a pure function of the OHLC frame and a bar index, and each
is context-aware: a Hammer only counts after a downswing, a Shooting Star only
after an upswing. Patterns are confirmation signals, never standalone systems.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

Direction = str  # "bullish" | "bearish"


@dataclass(frozen=True)
class PatternHit:
    name: str
    direction: Direction
    index: int
    timestamp: pd.Timestamp


class _Bar:
    __slots__ = ("open", "high", "low", "close")

    def __init__(self, row: pd.Series) -> None:
        self.open = float(row["open"])
        self.high = float(row["high"])
        self.low = float(row["low"])
        self.close = float(row["close"])

    @property
    def body(self) -> float:
        return abs(self.close - self.open)

    @property
    def range(self) -> float:
        return max(self.high - self.low, 1e-9)

    @property
    def upper_shadow(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_shadow(self) -> float:
        return min(self.open, self.close) - self.low

    @property
    def bullish(self) -> bool:
        return self.close > self.open

    @property
    def bearish(self) -> bool:
        return self.close < self.open

    @property
    def midpoint(self) -> float:
        return (self.open + self.close) / 2.0


def _bars(df: pd.DataFrame, i: int, count: int) -> list[_Bar] | None:
    if i - count + 1 < 0:
        return None
    return [_Bar(df.iloc[j]) for j in range(i - count + 1, i + 1)]


def _downtrend(df: pd.DataFrame, i: int, lookback: int) -> bool:
    if i - lookback < 0:
        return False
    window = df["close"].iloc[i - lookback : i + 1]
    return float(window.iloc[-1]) < float(window.iloc[0])


def _uptrend(df: pd.DataFrame, i: int, lookback: int) -> bool:
    if i - lookback < 0:
        return False
    window = df["close"].iloc[i - lookback : i + 1]
    return float(window.iloc[-1]) > float(window.iloc[0])


def _is_doji(bar: _Bar, cfg: dict[str, Any]) -> bool:
    return bar.body <= cfg["doji_body_ratio"] * bar.range


# --------------------------------------------------------------------------- #
# Bullish patterns
# --------------------------------------------------------------------------- #


def bullish_engulfing(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 2)
    if bars is None:
        return False
    prev, cur = bars
    return (
        prev.bearish
        and cur.bullish
        and cur.close >= prev.open
        and cur.open <= prev.close
        and cur.body > prev.body
        and _downtrend(df, i - 1, cfg["trend_lookback"])
    )


def hammer(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        bar.body > 0
        and bar.lower_shadow >= cfg["long_shadow_ratio"] * bar.body
        and bar.upper_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _downtrend(df, i, cfg["trend_lookback"])
    )


def inverted_hammer(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        bar.body > 0
        and bar.upper_shadow >= cfg["long_shadow_ratio"] * bar.body
        and bar.lower_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _downtrend(df, i, cfg["trend_lookback"])
    )


def dragonfly_doji(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        _is_doji(bar, cfg)
        and bar.lower_shadow >= 0.6 * bar.range
        and bar.upper_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _downtrend(df, i, cfg["trend_lookback"])
    )


def morning_star(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 3)
    if bars is None:
        return False
    first, star, third = bars
    return (
        first.bearish
        and star.body <= 0.5 * first.body
        and third.bullish
        and third.close > first.midpoint
        and max(star.open, star.close) < first.close + 0.5 * first.body
        and _downtrend(df, i - 2, cfg["trend_lookback"])
    )


def piercing_pattern(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 2)
    if bars is None:
        return False
    prev, cur = bars
    return (
        prev.bearish
        and cur.bullish
        and cur.open < prev.low
        and prev.midpoint < cur.close < prev.open
        and _downtrend(df, i - 1, cfg["trend_lookback"])
    )


def three_white_soldiers(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 3)
    if bars is None:
        return False
    a, b, c = bars
    return (
        all(x.bullish for x in (a, b, c))
        and b.close > a.close
        and c.close > b.close
        and a.open < b.open < a.close
        and b.open < c.open < b.close
        and all(x.upper_shadow <= 0.4 * x.range for x in (a, b, c))
    )


# --------------------------------------------------------------------------- #
# Bearish patterns
# --------------------------------------------------------------------------- #


def bearish_engulfing(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 2)
    if bars is None:
        return False
    prev, cur = bars
    return (
        prev.bullish
        and cur.bearish
        and cur.open >= prev.close
        and cur.close <= prev.open
        and cur.body > prev.body
        and _uptrend(df, i - 1, cfg["trend_lookback"])
    )


def shooting_star(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        bar.body > 0
        and bar.upper_shadow >= cfg["long_shadow_ratio"] * bar.body
        and bar.lower_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _uptrend(df, i, cfg["trend_lookback"])
    )


def hanging_man(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        bar.body > 0
        and bar.lower_shadow >= cfg["long_shadow_ratio"] * bar.body
        and bar.upper_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _uptrend(df, i, cfg["trend_lookback"])
    )


def gravestone_doji(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bar = _Bar(df.iloc[i])
    return (
        _is_doji(bar, cfg)
        and bar.upper_shadow >= 0.6 * bar.range
        and bar.lower_shadow <= cfg["small_opposite_shadow"] * bar.range
        and _uptrend(df, i, cfg["trend_lookback"])
    )


def evening_star(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 3)
    if bars is None:
        return False
    first, star, third = bars
    return (
        first.bullish
        and star.body <= 0.5 * first.body
        and third.bearish
        and third.close < first.midpoint
        and min(star.open, star.close) > first.close - 0.5 * first.body
        and _uptrend(df, i - 2, cfg["trend_lookback"])
    )


def dark_cloud_cover(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 2)
    if bars is None:
        return False
    prev, cur = bars
    return (
        prev.bullish
        and cur.bearish
        and cur.open > prev.high
        and prev.open < cur.close < prev.midpoint
        and _uptrend(df, i - 1, cfg["trend_lookback"])
    )


def three_black_crows(df: pd.DataFrame, i: int, cfg: dict[str, Any]) -> bool:
    bars = _bars(df, i, 3)
    if bars is None:
        return False
    a, b, c = bars
    return (
        all(x.bearish for x in (a, b, c))
        and b.close < a.close
        and c.close < b.close
        and a.close < b.open < a.open
        and b.close < c.open < b.open
        and all(x.lower_shadow <= 0.4 * x.range for x in (a, b, c))
    )


Detector = Callable[[pd.DataFrame, int, dict[str, Any]], bool]

BULLISH_DETECTORS: dict[str, Detector] = {
    "Bullish Engulfing": bullish_engulfing,
    "Hammer": hammer,
    "Inverted Hammer": inverted_hammer,
    "Dragonfly Doji": dragonfly_doji,
    "Morning Star": morning_star,
    "Piercing Pattern": piercing_pattern,
    "Three White Soldiers": three_white_soldiers,
}

BEARISH_DETECTORS: dict[str, Detector] = {
    "Bearish Engulfing": bearish_engulfing,
    "Shooting Star": shooting_star,
    "Hanging Man": hanging_man,
    "Gravestone Doji": gravestone_doji,
    "Evening Star": evening_star,
    "Dark Cloud Cover": dark_cloud_cover,
    "Three Black Crows": three_black_crows,
}


def detect_candlestick_patterns(
    df: pd.DataFrame, i: int, cfg: dict[str, Any], direction: Direction | None = None
) -> list[PatternHit]:
    """Detect every candlestick pattern completing at bar ``i``."""
    if df.empty or i < 0 or i >= len(df):
        return []
    ts = df.index[i]
    hits: list[PatternHit] = []
    groups: list[tuple[Direction, dict[str, Detector]]] = []
    if direction in (None, "bullish"):
        groups.append(("bullish", BULLISH_DETECTORS))
    if direction in (None, "bearish"):
        groups.append(("bearish", BEARISH_DETECTORS))
    for dir_name, detectors in groups:
        for name, fn in detectors.items():
            if fn(df, i, cfg):
                hits.append(PatternHit(name=name, direction=dir_name, index=i, timestamp=ts))
    return hits
