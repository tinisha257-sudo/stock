from __future__ import annotations

import pandas as pd
import pytest

from nse_scanner.backtest.ablation import component_edge, score_band_edge
from nse_scanner.backtest.engine import run_backtest
from nse_scanner.backtest.metrics import compute_metrics
from nse_scanner.indicators.pipeline import compute_indicators
from nse_scanner.strategy.evaluator import evaluate


def test_evaluate_is_causal(trending_frame, cfg):
    """The evaluation at bar i must not change when future bars are appended."""
    df = compute_indicators(trending_frame, cfg)
    i = 400
    on_truncated = evaluate("TEST", df.iloc[: i + 1], cfg)
    on_full = evaluate("TEST", df, cfg, i=i)
    assert on_truncated is not None and on_full is not None
    assert on_truncated.score.total == on_full.score.total
    assert on_truncated.direction == on_full.direction
    assert on_truncated.timestamp == on_full.timestamp


def test_backtest_produces_resolved_trades(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    result = run_backtest("TEST", df, cfg, mode="intraday", min_score=50)
    assert result.evaluations > 0
    frame = result.to_dataframe()
    if frame.empty:
        pytest.skip("synthetic series generated no qualifying setups")
    assert frame["exit_reason"].isin(
        {"stop_loss", "breakeven_stop", "target", "session_close", "time_exit"}
    ).all()
    assert (frame["exit_ts"] > frame["entry_ts"]).all()


def test_backtest_entry_never_uses_future_bars(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    result = run_backtest("TEST", df, cfg, mode="intraday", min_score=50)
    for trade in result.trades:
        assert trade.entry_ts in df.index
        assert trade.exit_ts >= trade.entry_ts


def test_trades_do_not_overlap_by_default(trending_frame, cfg):
    df = compute_indicators(trending_frame, cfg)
    result = run_backtest("TEST", df, cfg, mode="intraday", min_score=50)
    if len(result.trades) < 2:
        pytest.skip("not enough trades to check overlap")
    for previous, current in zip(result.trades, result.trades[1:], strict=False):
        assert current.entry_ts > previous.exit_ts


def test_scale_out_books_partial_targets(trending_frame, cfg):
    """Scaling out must never realise more than the final-target return."""
    df = compute_indicators(trending_frame, cfg)
    scaled = run_backtest("TEST", df, cfg, mode="intraday", min_score=50)
    if not scaled.trades:
        pytest.skip("synthetic series generated no qualifying setups")
    for trade in scaled.trades:
        span = abs(trade.targets[-1] - trade.entry) / trade.entry * 100.0
        assert trade.pnl_pct <= span + 1e-6


def test_metrics_on_known_pnl():
    trades = pd.DataFrame(
        {
            "pnl_pct": [2.0, -1.0, 3.0, -1.0],
            "r_multiple": [2.0, -1.0, 3.0, -1.0],
            "bars_held": [5, 3, 8, 4],
        }
    )
    m = compute_metrics(trades)
    assert m.trades == 4
    assert m.wins == 2 and m.losses == 2
    assert m.win_rate == 50.0
    assert m.profit_factor == 2.5  # 5.0 gross profit / 2.0 gross loss
    assert m.expectancy_pct == 0.75


def test_metrics_handle_empty_input():
    m = compute_metrics(pd.DataFrame())
    assert m.trades == 0 and m.win_rate == 0


def test_max_drawdown_is_negative_when_equity_falls():
    trades = pd.DataFrame(
        {"pnl_pct": [10.0, -20.0, 5.0], "r_multiple": [1, -2, 0.5], "bars_held": [1, 1, 1]}
    )
    assert compute_metrics(trades).max_drawdown_pct < 0


def test_ablation_reports_component_verdicts():
    trades = pd.DataFrame(
        {
            "components": ["EMA Stack,ADX"] * 6 + ["RSI"] * 6,
            "candlesticks": [""] * 12,
            "chart_patterns": [""] * 12,
            "score": [85] * 12,
            "pnl_pct": [2.0] * 6 + [-1.0] * 6,
            "r_multiple": [1.0] * 6 + [-1.0] * 6,
            "bars_held": [5] * 12,
        }
    )
    edge = component_edge(trades)
    ema_row = edge[edge["component"] == "EMA Stack"].iloc[0]
    assert ema_row["verdict"] == "adds edge"


def test_score_band_breakdown():
    trades = pd.DataFrame(
        {
            "score": [72, 85, 96],
            "pnl_pct": [-1.0, 1.0, 2.0],
            "r_multiple": [-1.0, 1.0, 2.0],
            "bars_held": [3, 4, 5],
        }
    )
    bands = score_band_edge(trades)
    assert set(bands["score_band"]) == {"70-79", "80-89", "95-100"}
