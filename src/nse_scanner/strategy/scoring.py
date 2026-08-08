"""The 100-point AI scoring model (requirement Slide 7).

The score is a measure of *setup quality*, not a probability of success. Only
backtesting and forward testing can establish an actual win rate, which is why
every weight lives in ``strategy.yaml`` and the backtest ablation study can
re-weight or remove any component that shows no statistical edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nse_scanner.config import StrategyConfig
from nse_scanner.patterns.candlestick import PatternHit
from nse_scanner.patterns.chart import ChartPatternHit
from nse_scanner.strategy.layers import LayerResult


@dataclass(frozen=True)
class ComponentScore:
    component: str
    weight: int
    earned: int
    detail: str


@dataclass(frozen=True)
class ScoreResult:
    total: int
    stars: int
    label: str
    components: list[ComponentScore] = field(default_factory=list)

    @property
    def star_string(self) -> str:
        return "★" * self.stars + "☆" * (5 - self.stars)

    @property
    def passed_components(self) -> list[ComponentScore]:
        return [c for c in self.components if c.earned > 0]


def score_setup(
    layers: LayerResult,
    candles: list[PatternHit],
    charts: list[ChartPatternHit],
    cfg: StrategyConfig,
    direction: str,
) -> ScoreResult:
    w = cfg.weights
    components: list[ComponentScore] = []

    for key, check in (
        ("ema_stack", layers.ema_stack),
        ("supertrend", layers.supertrend),
        ("adx", layers.adx),
        ("rsi", layers.rsi),
        ("macd", layers.macd),
        ("volume", layers.volume),
    ):
        weight = int(w[key])
        components.append(
            ComponentScore(
                component=check.name,
                weight=weight,
                earned=weight if check.passed else 0,
                detail=check.detail,
            )
        )

    matching_candles = [c for c in candles if c.direction == direction]
    candle_weight = int(w["candlestick"])
    components.append(
        ComponentScore(
            component="Candlestick Pattern",
            weight=candle_weight,
            earned=candle_weight if matching_candles else 0,
            detail=", ".join(c.name for c in matching_candles) or "none",
        )
    )

    matching_charts = [c for c in charts if c.direction == direction]
    chart_weight = int(w["chart_pattern"])
    # Chart patterns are fuzzy, so their points are scaled by detector confidence.
    best = max(matching_charts, key=lambda c: c.confidence, default=None)
    chart_earned = round(chart_weight * best.confidence) if best else 0
    components.append(
        ComponentScore(
            component="Chart Pattern",
            weight=chart_weight,
            earned=int(chart_earned),
            detail=f"{best.name} (conf {best.confidence:.2f})" if best else "none",
        )
    )

    total = sum(c.earned for c in components)
    rating = cfg.rate(total)
    return ScoreResult(
        total=total,
        stars=rating.stars if rating else 0,
        label=rating.label if rating else "Ignore / monitor",
        components=components,
    )
