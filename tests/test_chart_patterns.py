from __future__ import annotations

import numpy as np
import pandas as pd

from nse_scanner.patterns.chart import detect_chart_patterns
from nse_scanner.patterns.swings import find_pivots


def _frame_from_closes(closes: list[float]) -> pd.DataFrame:
    close = np.array(closes, dtype=float)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.2
    low = np.minimum(open_, close) - 0.2
    index = pd.date_range("2025-01-01 09:15", periods=len(close), freq="15min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1000.0}, index=index
    )


def _zigzag(points: list[float], step: int = 6) -> list[float]:
    out: list[float] = []
    for a, b in zip(points, points[1:], strict=False):
        out.extend(np.linspace(a, b, step, endpoint=False).tolist())
    out.append(points[-1])
    return out


def test_find_pivots_alternates_high_and_low():
    df = _frame_from_closes(_zigzag([100, 110, 100, 112, 98, 115]))
    pivots = find_pivots(df, window=2)
    kinds = [p.kind for p in pivots]
    assert len(pivots) >= 4
    assert all(a != b for a, b in zip(kinds, kinds[1:], strict=False))


def test_find_pivots_filters_noise_with_min_move():
    df = _frame_from_closes(_zigzag([100, 100.5, 100, 100.6, 100]))
    unfiltered = find_pivots(df, window=2)
    filtered = find_pivots(df, window=2, min_move=5.0)
    assert len(unfiltered) > 1
    assert len(filtered) <= 1


def test_double_bottom_detected(cfg):
    closes = _zigzag([108, 120, 100, 112, 100.4, 118, 110])
    df = _frame_from_closes(closes)
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    assert any(h.name in {"Double Bottom", "Triple Bottom"} for h in hits)


def test_double_top_detected(cfg):
    closes = _zigzag([110, 100, 120, 108, 119.7, 102, 108])
    df = _frame_from_closes(closes)
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    assert any(h.name in {"Double Top", "Triple Top"} for h in hits)


def test_head_and_shoulders_detected(cfg):
    closes = _zigzag([100, 115, 105, 130, 104, 115.5, 100])
    df = _frame_from_closes(closes)
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    assert any(h.name == "Head & Shoulders" and h.direction == "bearish" for h in hits)


def test_inverse_head_and_shoulders_detected(cfg):
    closes = _zigzag([130, 115, 125, 100, 126, 114.7, 132])
    df = _frame_from_closes(closes)
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    assert any(h.name == "Inverse Head & Shoulders" and h.direction == "bullish" for h in hits)


def test_ascending_triangle_detected(cfg):
    closes = _zigzag([95, 100, 120, 105, 120.2, 112, 119.9, 116])
    df = _frame_from_closes(closes)
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    assert any("Triangle" in h.name or "Wedge" in h.name or "Top" in h.name for h in hits)


def test_flat_series_yields_no_patterns(cfg):
    df = _frame_from_closes([100.0] * 80)
    assert detect_chart_patterns(df, cfg.chart_patterns, cfg.swings) == []


def test_hits_carry_breakout_and_target(cfg):
    df = _frame_from_closes(_zigzag([108, 120, 100, 112, 100.4, 118, 110]))
    hits = detect_chart_patterns(df, cfg.chart_patterns, cfg.swings)
    bullish = [h for h in hits if h.direction == "bullish"]
    assert bullish
    hit = bullish[0]
    assert hit.breakout_level is not None and hit.target is not None
    assert hit.target > hit.breakout_level
    assert 0.0 < hit.confidence <= 1.0
