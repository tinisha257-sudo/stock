"""Duplicate-alert protection: Slide 9 requires one alert per setup, not one per minute."""

from __future__ import annotations

import pandas as pd
import pytest

from nse_scanner.patterns.candlestick import PatternHit
from nse_scanner.strategy.confirmation import SignalGate
from nse_scanner.strategy.evaluator import Evaluation
from nse_scanner.strategy.layers import evaluate_layers
from nse_scanner.strategy.scoring import score_setup
from nse_scanner.strategy.trade_plan import TradePlan


def _row(broken: bool = False) -> pd.Series:
    if broken:
        return pd.Series(
            {
                "ema_fast": 100.0, "ema_mid": 110.0, "ema_slow": 120.0, "st_bullish": False,
                "adx": 12.0, "rsi": 41.0, "macd": -1.2, "macd_signal": 0.8, "volume_ratio": 0.4,
            }
        )
    return pd.Series(
        {
            "ema_fast": 120.0, "ema_mid": 110.0, "ema_slow": 100.0, "st_bullish": True,
            "adx": 32.0, "rsi": 68.0, "macd": 1.2, "macd_signal": 0.8, "volume_ratio": 2.1,
        }
    )


def _evaluation(cfg, ts: pd.Timestamp, candles=None, broken: bool = False) -> Evaluation:
    layers = evaluate_layers(_row(broken), cfg, "bullish")
    candles = candles or []
    score = score_setup(layers, candles, [], cfg, "bullish")
    plan = TradePlan("bullish", 100.0, 98.0, [102.0, 104.0, 106.0], 2.0, 2.0, 3.0)
    return Evaluation(
        symbol="TEST", timestamp=ts, index=0, direction="bullish", price=100.0,
        layers=layers, candles=candles, charts=[], score=score, plan=plan,
    )


@pytest.fixture
def gate(cfg):
    return SignalGate(cfg=cfg)


def test_first_qualifying_setup_alerts(gate, cfg):
    fire, reason = gate.should_alert(_evaluation(cfg, pd.Timestamp("2025-01-01 09:30")))
    assert fire and reason == "new setup"


def test_same_candle_re_evaluation_is_suppressed(gate, cfg):
    ts = pd.Timestamp("2025-01-01 09:30")
    gate.should_alert(_evaluation(cfg, ts))
    fire, reason = gate.should_alert(_evaluation(cfg, ts))
    assert not fire
    assert "same 15m candle" in reason


def test_unchanged_setup_on_later_candles_is_suppressed(gate, cfg):
    base = pd.Timestamp("2025-01-01 09:30")
    assert gate.should_alert(_evaluation(cfg, base))[0]
    for n in range(1, 5):
        fire, reason = gate.should_alert(_evaluation(cfg, base + pd.Timedelta(minutes=15 * n)))
        assert not fire
        assert reason == "duplicate of active setup"


def test_minute_polling_produces_exactly_one_alert(gate, cfg):
    """Simulate 60s polling across a 15-minute bar: only one alert may fire."""
    bar = pd.Timestamp("2025-01-01 09:30")
    fired = sum(gate.should_alert(_evaluation(cfg, bar))[0] for _ in range(15))
    assert fired == 1


def test_new_pattern_rearms_the_alert(gate, cfg):
    base = pd.Timestamp("2025-01-01 09:30")
    gate.should_alert(_evaluation(cfg, base))
    candles = [PatternHit("Bullish Engulfing", "bullish", 0, base)]
    fire, _ = gate.should_alert(
        _evaluation(cfg, base + pd.Timedelta(minutes=15), candles=candles)
    )
    assert fire


def test_setup_breaking_clears_state_and_allows_refire(gate, cfg):
    base = pd.Timestamp("2025-01-01 09:30")
    gate.should_alert(_evaluation(cfg, base))
    # Every filter fails -> score drops below threshold -> state cleared.
    broken = _evaluation(cfg, base + pd.Timedelta(minutes=15), broken=True)
    fire, _ = gate.should_alert(broken)
    assert not fire
    fire, reason = gate.should_alert(_evaluation(cfg, base + pd.Timedelta(minutes=30)))
    assert fire and reason == "new setup"


def test_cooldown_allows_realert_after_enough_bars(gate, cfg):
    base = pd.Timestamp("2025-01-01 09:30")
    gate.should_alert(_evaluation(cfg, base))
    cooldown = int(cfg.confirmation["cooldown_bars"])
    fired = []
    for n in range(1, cooldown + 2):
        fire, _ = gate.should_alert(_evaluation(cfg, base + pd.Timedelta(minutes=15 * n)))
        fired.append(fire)
    assert any(fired)
