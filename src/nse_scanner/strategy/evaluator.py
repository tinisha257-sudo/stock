"""The single evaluation entry point used by both the live scanner and the backtester.

Sharing one code path is what makes backtest results meaningful: the live loop
cannot accidentally use logic the backtest never validated, and vice versa.
``evaluate`` is strictly causal - it only ever reads ``df.iloc[:i + 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nse_scanner.config import StrategyConfig
from nse_scanner.patterns.candlestick import PatternHit, detect_candlestick_patterns
from nse_scanner.patterns.chart import ChartPatternHit, detect_chart_patterns
from nse_scanner.strategy.layers import LayerResult, evaluate_layers
from nse_scanner.strategy.scoring import ScoreResult, score_setup
from nse_scanner.strategy.trade_plan import TradePlan, build_trade_plan


@dataclass(frozen=True)
class Evaluation:
    symbol: str
    timestamp: pd.Timestamp
    index: int
    direction: str
    price: float
    layers: LayerResult
    candles: list[PatternHit]
    charts: list[ChartPatternHit]
    score: ScoreResult
    plan: TradePlan | None

    @property
    def actionable(self) -> bool:
        return self.plan is not None

    @property
    def setup_hash(self) -> str:
        """Identity of a setup, used to suppress duplicate alerts.

        Two evaluations share a hash when the same components and the same
        patterns are firing in the same direction and score band, so a setup
        that merely persists does not re-alert.
        """
        passed = "|".join(sorted(c.component for c in self.score.passed_components))
        candles = "|".join(sorted(c.name for c in self.candles if c.direction == self.direction))
        charts = "|".join(sorted(c.name for c in self.charts if c.direction == self.direction))
        band = self.score.stars
        return f"{self.symbol}:{self.direction}:{band}:{passed}:{candles}:{charts}"


def evaluate(
    symbol: str,
    df: pd.DataFrame,
    cfg: StrategyConfig,
    i: int | None = None,
    direction: str | None = None,
) -> Evaluation | None:
    """Score the setup at bar ``i`` (default: the last bar).

    Returns the better-scoring of the bullish and bearish evaluations, or
    ``None`` when there is not enough data.
    """
    if df.empty:
        return None
    i = len(df) - 1 if i is None else i
    if i < 0 or i >= len(df):
        return None

    visible = df.iloc[: i + 1]
    row = visible.iloc[-1]
    if pd.isna(row.get("ema_slow")) or pd.isna(row.get("adx")):
        return None

    atr_value = None if pd.isna(row.get("atr")) else float(row["atr"])
    charts = detect_chart_patterns(
        visible, cfg.chart_patterns, cfg.swings, atr_value=atr_value
    )
    candles = detect_candlestick_patterns(visible, len(visible) - 1, cfg.candlestick)

    directions = [direction] if direction else ["bullish", "bearish"]
    best: Evaluation | None = None
    for dir_name in directions:
        layers = evaluate_layers(row, cfg, dir_name)
        score = score_setup(layers, candles, charts, cfg, dir_name)
        plan = (
            build_trade_plan(visible, len(visible) - 1, dir_name, cfg)
            if score.total >= cfg.min_alert_score
            else None
        )
        evaluation = Evaluation(
            symbol=symbol,
            timestamp=visible.index[-1],
            index=i,
            direction=dir_name,
            price=float(row["close"]),
            layers=layers,
            candles=candles,
            charts=charts,
            score=score,
            plan=plan,
        )
        if best is None or evaluation.score.total > best.score.total:
            best = evaluation
    return best
