from __future__ import annotations

import pandas as pd

from nse_scanner.indicators.pipeline import compute_indicators
from nse_scanner.patterns.candlestick import PatternHit
from nse_scanner.patterns.chart import ChartPatternHit
from nse_scanner.strategy.layers import evaluate_layers
from nse_scanner.strategy.scoring import score_setup
from nse_scanner.strategy.trade_plan import build_trade_plan


def _perfect_row() -> pd.Series:
    return pd.Series(
        {
            "ema_fast": 120.0,
            "ema_mid": 110.0,
            "ema_slow": 100.0,
            "st_bullish": True,
            "adx": 32.0,
            "rsi": 68.0,
            "macd": 1.2,
            "macd_signal": 0.8,
            "volume_ratio": 2.1,
        }
    )


def test_all_numeric_filters_pass(cfg):
    layers = evaluate_layers(_perfect_row(), cfg, "bullish")
    assert all(c.passed for c in layers.as_list())


def test_bearish_mirror_of_perfect_bull_row_fails(cfg):
    layers = evaluate_layers(_perfect_row(), cfg, "bearish")
    assert not layers.ema_stack.passed
    assert not layers.rsi.passed
    assert not layers.macd.passed
    assert not layers.supertrend.passed


def test_full_score_is_100(cfg):
    layers = evaluate_layers(_perfect_row(), cfg, "bullish")
    candles = [PatternHit("Bullish Engulfing", "bullish", 0, pd.Timestamp("2025-01-01"))]
    charts = [ChartPatternHit("Double Bottom", "bullish", 1.0, 0, 10, 100.0, 110.0)]
    result = score_setup(layers, candles, charts, cfg, "bullish")
    assert result.total == 100
    assert result.stars == 5


def test_weights_sum_to_100(cfg):
    assert sum(cfg.weights.values()) == 100


def test_chart_points_scale_with_confidence(cfg):
    layers = evaluate_layers(_perfect_row(), cfg, "bullish")
    low = score_setup(
        layers, [], [ChartPatternHit("Bull Flag", "bullish", 0.5, 0, 5, 100.0, 110.0)], cfg,
        "bullish",
    )
    high = score_setup(
        layers, [], [ChartPatternHit("Bull Flag", "bullish", 1.0, 0, 5, 100.0, 110.0)], cfg,
        "bullish",
    )
    assert high.total > low.total


def test_opposite_direction_patterns_earn_nothing(cfg):
    layers = evaluate_layers(_perfect_row(), cfg, "bullish")
    result = score_setup(
        layers,
        [PatternHit("Shooting Star", "bearish", 0, pd.Timestamp("2025-01-01"))],
        [ChartPatternHit("Double Top", "bearish", 1.0, 0, 5, 100.0, 90.0)],
        cfg,
        "bullish",
    )
    assert result.total == 80


def test_rating_bands(cfg):
    assert cfg.rate(96).stars == 5
    assert cfg.rate(85).stars == 4
    assert cfg.rate(72).stars == 3
    assert cfg.rate(50) is None


def test_trade_plan_uses_structural_stop(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    plan = build_trade_plan(df, len(df) - 1, "bullish", cfg)
    assert plan is not None
    assert plan.stop_loss < plan.entry
    assert plan.targets == sorted(plan.targets)
    assert plan.risk_reward > 0
    assert plan.risk_pct <= cfg.trade_plan["max_risk_pct"] + 1e-6


def test_trade_plan_targets_are_r_multiples(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    plan = build_trade_plan(df, len(df) - 1, "bullish", cfg)
    assert plan is not None
    for multiple, target in zip(
        cfg.trade_plan["target_r_multiples"], plan.targets, strict=True
    ):
        assert abs((target - plan.entry) - multiple * plan.risk_per_share) < 0.02


def test_bearish_plan_is_inverted(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    plan = build_trade_plan(df, len(df) - 1, "bearish", cfg)
    assert plan is not None
    assert plan.stop_loss > plan.entry
    assert all(t < plan.entry for t in plan.targets)
