"""Chart structure pattern detection (requirement Slide 6).

Detectors operate on the confirmed pivot sequence rather than raw bars, which
keeps them tolerant to noise. Each hit carries a confidence in [0, 1] and,
where meaningful, a breakout level and a measured-move target so the trade
plan can use them.

These detectors are deliberately conservative: chart pattern recognition is
inherently fuzzy, and the backtest ablation study decides whether the 10
points this layer contributes are actually earned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from nse_scanner.patterns.swings import Pivot, find_pivots


@dataclass(frozen=True)
class ChartPatternHit:
    name: str
    direction: str  # "bullish" | "bearish"
    confidence: float
    start_index: int
    end_index: int
    breakout_level: float | None = None
    target: float | None = None


def _close(a: float, b: float, tol: float) -> bool:
    ref = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / ref <= tol


def _highs(pivots: list[Pivot]) -> list[Pivot]:
    return [p for p in pivots if p.kind == "high"]


def _lows(pivots: list[Pivot]) -> list[Pivot]:
    return [p for p in pivots if p.kind == "low"]


def _slope(points: list[Pivot]) -> float:
    if len(points) < 2:
        return 0.0
    first, last = points[0], points[-1]
    span = max(last.index - first.index, 1)
    return (last.price - first.price) / span


# --------------------------------------------------------------------------- #
# Double / triple tops and bottoms
# --------------------------------------------------------------------------- #


def double_or_triple_bottom(pivots: list[Pivot], tol: float) -> ChartPatternHit | None:
    lows = _lows(pivots)[-3:]
    if len(lows) < 2:
        return None
    highs = _highs(pivots)
    if len(lows) >= 3 and _close(lows[0].price, lows[1].price, tol) and _close(
        lows[1].price, lows[2].price, tol
    ):
        name, used = "Triple Bottom", lows
    elif _close(lows[-2].price, lows[-1].price, tol):
        name, used = "Double Bottom", lows[-2:]
    else:
        return None
    between = [h for h in highs if used[0].index < h.index < used[-1].index]
    if not between:
        return None
    neckline = max(h.price for h in between)
    depth = neckline - min(p.price for p in used)
    if depth <= 0:
        return None
    return ChartPatternHit(
        name=name,
        direction="bullish",
        confidence=0.7 if name == "Double Bottom" else 0.8,
        start_index=used[0].index,
        end_index=used[-1].index,
        breakout_level=neckline,
        target=neckline + depth,
    )


def double_or_triple_top(pivots: list[Pivot], tol: float) -> ChartPatternHit | None:
    highs = _highs(pivots)[-3:]
    if len(highs) < 2:
        return None
    lows = _lows(pivots)
    if len(highs) >= 3 and _close(highs[0].price, highs[1].price, tol) and _close(
        highs[1].price, highs[2].price, tol
    ):
        name, used = "Triple Top", highs
    elif _close(highs[-2].price, highs[-1].price, tol):
        name, used = "Double Top", highs[-2:]
    else:
        return None
    between = [low for low in lows if used[0].index < low.index < used[-1].index]
    if not between:
        return None
    neckline = min(low.price for low in between)
    depth = max(p.price for p in used) - neckline
    if depth <= 0:
        return None
    return ChartPatternHit(
        name=name,
        direction="bearish",
        confidence=0.7 if name == "Double Top" else 0.8,
        start_index=used[0].index,
        end_index=used[-1].index,
        breakout_level=neckline,
        target=neckline - depth,
    )


# --------------------------------------------------------------------------- #
# Head & shoulders
# --------------------------------------------------------------------------- #


def head_and_shoulders(pivots: list[Pivot], tol: float) -> ChartPatternHit | None:
    highs = _highs(pivots)
    lows = _lows(pivots)
    if len(highs) < 3 or len(lows) < 2:
        return None
    left, head, right = highs[-3:]
    if not (head.price > left.price and head.price > right.price):
        return None
    if not _close(left.price, right.price, tol * 2):
        return None
    troughs = [low for low in lows if left.index < low.index < right.index]
    if len(troughs) < 2:
        return None
    neckline = min(t.price for t in troughs)
    depth = head.price - neckline
    if depth <= 0:
        return None
    return ChartPatternHit(
        name="Head & Shoulders",
        direction="bearish",
        confidence=0.75,
        start_index=left.index,
        end_index=right.index,
        breakout_level=neckline,
        target=neckline - depth,
    )


def inverse_head_and_shoulders(pivots: list[Pivot], tol: float) -> ChartPatternHit | None:
    lows = _lows(pivots)
    highs = _highs(pivots)
    if len(lows) < 3 or len(highs) < 2:
        return None
    left, head, right = lows[-3:]
    if not (head.price < left.price and head.price < right.price):
        return None
    if not _close(left.price, right.price, tol * 2):
        return None
    peaks = [h for h in highs if left.index < h.index < right.index]
    if len(peaks) < 2:
        return None
    neckline = max(p.price for p in peaks)
    depth = neckline - head.price
    if depth <= 0:
        return None
    return ChartPatternHit(
        name="Inverse Head & Shoulders",
        direction="bullish",
        confidence=0.75,
        start_index=left.index,
        end_index=right.index,
        breakout_level=neckline,
        target=neckline + depth,
    )


# --------------------------------------------------------------------------- #
# Triangles and wedges
# --------------------------------------------------------------------------- #


def triangles_and_wedges(pivots: list[Pivot], tol: float) -> ChartPatternHit | None:
    highs, lows = _highs(pivots)[-3:], _lows(pivots)[-3:]
    if len(highs) < 2 or len(lows) < 2:
        return None
    flat_highs = _close(highs[0].price, highs[-1].price, tol)
    flat_lows = _close(lows[0].price, lows[-1].price, tol)
    rising_lows = lows[-1].price > lows[0].price and not flat_lows
    falling_highs = highs[-1].price < highs[0].price and not flat_highs
    start = min(highs[0].index, lows[0].index)
    end = max(highs[-1].index, lows[-1].index)
    resistance = max(h.price for h in highs)
    support = min(low.price for low in lows)
    height = resistance - support

    if flat_highs and rising_lows:
        return ChartPatternHit(
            "Ascending Triangle", "bullish", 0.7, start, end, resistance, resistance + height
        )
    if flat_lows and falling_highs:
        return ChartPatternHit(
            "Descending Triangle", "bearish", 0.7, start, end, support, support - height
        )
    if rising_lows and falling_highs:
        # Symmetrical triangle: direction follows the dominant swing leg.
        direction = "bullish" if _slope(lows) > abs(_slope(highs)) else "bearish"
        level = resistance if direction == "bullish" else support
        target = level + height if direction == "bullish" else level - height
        return ChartPatternHit("Symmetrical Triangle", direction, 0.55, start, end, level, target)
    if _slope(highs) > 0 and _slope(lows) > 0 and _slope(lows) > _slope(highs):
        return ChartPatternHit(
            "Rising Wedge", "bearish", 0.65, start, end, support, support - height
        )
    if _slope(highs) < 0 and _slope(lows) < 0 and _slope(highs) < _slope(lows):
        return ChartPatternHit(
            "Falling Wedge", "bullish", 0.65, start, end, resistance, resistance + height
        )
    return None


# --------------------------------------------------------------------------- #
# Flags and pennants
# --------------------------------------------------------------------------- #


def flag_or_pennant(
    df: pd.DataFrame, pivots: list[Pivot], cfg: dict[str, Any]
) -> ChartPatternHit | None:
    """A sharp impulse (the pole) followed by a shallow counter-trend drift."""
    if len(pivots) < 3:
        return None
    tol = cfg["level_tolerance"]
    max_retrace = cfg["flag_max_retrace"]
    pole_start, pole_end = pivots[-3], pivots[-2]
    last = pivots[-1]
    pole = pole_end.price - pole_start.price
    if abs(pole) <= 0:
        return None
    retrace = abs(last.price - pole_end.price) / abs(pole)
    if retrace > max_retrace:
        return None
    consolidation_bars = last.index - pole_end.index
    pole_bars = max(pole_end.index - pole_start.index, 1)
    if consolidation_bars < 2 or consolidation_bars > 4 * pole_bars:
        return None
    highs, lows = _highs(pivots[-4:]), _lows(pivots[-4:])
    converging = (
        len(highs) >= 2
        and len(lows) >= 2
        and not _close(highs[0].price, highs[-1].price, tol)
        and not _close(lows[0].price, lows[-1].price, tol)
        and _slope(highs) < 0 < _slope(lows)
    )
    if pole > 0:
        name = "Bull Pennant" if converging else "Bull Flag"
        level = max(pole_end.price, last.price)
        return ChartPatternHit(
            name, "bullish", 0.6, pole_start.index, last.index, level, level + pole
        )
    name = "Bear Pennant" if converging else "Bear Flag"
    level = min(pole_end.price, last.price)
    return ChartPatternHit(
        name, "bearish", 0.6, pole_start.index, last.index, level, level + pole
    )


# --------------------------------------------------------------------------- #
# Rounded bottom / cup & handle
# --------------------------------------------------------------------------- #


def rounded_bottom_or_cup(
    df: pd.DataFrame, pivots: list[Pivot], cfg: dict[str, Any]
) -> ChartPatternHit | None:
    """A U-shaped base; a shallow pullback after the recovery makes it a Cup & Handle."""
    tol = cfg["level_tolerance"]
    lows = _lows(pivots)
    highs = _highs(pivots)
    if len(lows) < 3 or len(highs) < 2:
        return None
    recent_lows = lows[-3:]
    trough = min(recent_lows, key=lambda p: p.price)
    if trough is recent_lows[0] or trough is recent_lows[-1]:
        return None
    left_rim = max(
        (h for h in highs if h.index < trough.index), key=lambda p: p.price, default=None
    )
    right_rim = max(
        (h for h in highs if h.index > trough.index), key=lambda p: p.price, default=None
    )
    if left_rim is None or right_rim is None:
        return None
    if not _close(left_rim.price, right_rim.price, tol * 3):
        return None
    depth = max(left_rim.price, right_rim.price) - trough.price
    if depth <= 0:
        return None
    handle = [low for low in lows if low.index > right_rim.index]
    if handle and (right_rim.price - handle[-1].price) < 0.5 * depth:
        name, confidence, end = "Cup & Handle", 0.7, handle[-1].index
    else:
        name, confidence, end = "Rounded Bottom", 0.6, right_rim.index
    level = right_rim.price
    return ChartPatternHit(name, "bullish", confidence, left_rim.index, end, level, level + depth)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def detect_chart_patterns(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    swing_cfg: dict[str, Any],
    atr_value: float | None = None,
) -> list[ChartPatternHit]:
    """Detect chart structures ending near the last bar of ``df``."""
    max_bars = int(cfg["max_pattern_bars"])
    window = df.iloc[-max_bars:] if len(df) > max_bars else df
    if len(window) < int(cfg["min_pivots"]) * 2:
        return []

    min_move = 0.0
    if atr_value and atr_value > 0:
        min_move = float(swing_cfg["atr_noise_multiplier"]) * atr_value
    pivots = find_pivots(window, window=int(swing_cfg["fractal_window"]), min_move=min_move)
    if len(pivots) < int(cfg["min_pivots"]):
        return []

    tol = float(cfg["level_tolerance"])
    candidates = [
        double_or_triple_bottom(pivots, tol),
        double_or_triple_top(pivots, tol),
        head_and_shoulders(pivots, tol),
        inverse_head_and_shoulders(pivots, tol),
        triangles_and_wedges(pivots, tol),
        flag_or_pennant(window, pivots, cfg),
        rounded_bottom_or_cup(window, pivots, cfg),
    ]
    hits = [h for h in candidates if h is not None]
    return sorted(hits, key=lambda h: h.confidence, reverse=True)
