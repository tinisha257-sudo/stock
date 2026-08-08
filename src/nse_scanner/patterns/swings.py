"""Swing/pivot detection used as the basis for chart structure patterns.

A fractal pivot needs ``window`` bars on each side, so a pivot is only
confirmed ``window`` bars after it forms. Callers must respect that lag: at
bar ``i`` only pivots with ``index <= i - window`` are knowable, which the
detection here enforces by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Pivot:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: str  # "high" | "low"


def find_pivots(
    df: pd.DataFrame, window: int = 2, min_move: float = 0.0
) -> list[Pivot]:
    """Locate confirmed fractal pivot highs and lows.

    ``min_move`` filters out noise: a new pivot must differ from the previous
    pivot of the opposite kind by at least this absolute amount.
    """
    if len(df) < 2 * window + 1:
        return []
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    pivots: list[Pivot] = []

    for i in range(window, len(df) - window):
        left_h, right_h = highs[i - window : i], highs[i + 1 : i + 1 + window]
        left_l, right_l = lows[i - window : i], lows[i + 1 : i + 1 + window]
        if highs[i] > left_h.max() and highs[i] >= right_h.max():
            pivots.append(Pivot(i, df.index[i], float(highs[i]), "high"))
        elif lows[i] < left_l.min() and lows[i] <= right_l.min():
            pivots.append(Pivot(i, df.index[i], float(lows[i]), "low"))

    return _filter_alternating(pivots, min_move)


def _filter_alternating(pivots: list[Pivot], min_move: float) -> list[Pivot]:
    """Collapse consecutive same-kind pivots and drop moves below ``min_move``."""
    out: list[Pivot] = []
    for pivot in pivots:
        if not out:
            out.append(pivot)
            continue
        last = out[-1]
        if pivot.kind == last.kind:
            keep_new = (
                pivot.price > last.price if pivot.kind == "high" else pivot.price < last.price
            )
            if keep_new:
                out[-1] = pivot
            continue
        if min_move > 0 and abs(pivot.price - last.price) < min_move:
            continue
        out.append(pivot)
    return out


def last_swing_low(df: pd.DataFrame, i: int, lookback: int) -> float:
    start = max(0, i - lookback + 1)
    return float(df["low"].iloc[start : i + 1].min())


def last_swing_high(df: pd.DataFrame, i: int, lookback: int) -> float:
    start = max(0, i - lookback + 1)
    return float(df["high"].iloc[start : i + 1].max())
