"""Post-close BTST ranking (requirement Slide 12).

BTST candidates favour trend continuation, so beyond the raw AI score we
prefer setups where the trend, strength and participation components are all
intact and the close is near the day's high.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nse_scanner.strategy.evaluator import Evaluation


@dataclass(frozen=True)
class BTSTCandidate:
    evaluation: Evaluation
    rank_score: float
    close_position: float  # where the close sits within the session range, 0-1


def _close_position(df: pd.DataFrame, bars: int = 25) -> float:
    window = df.iloc[-bars:]
    high, low = float(window["high"].max()), float(window["low"].min())
    close = float(window["close"].iloc[-1])
    if high <= low:
        return 0.5
    return (close - low) / (high - low)


def rank_btst(
    evaluations: dict[str, tuple[Evaluation, pd.DataFrame]], top_n: int = 10
) -> list[BTSTCandidate]:
    candidates: list[BTSTCandidate] = []
    for evaluation, df in evaluations.values():
        if evaluation.direction != "bullish" or evaluation.plan is None:
            continue
        layers = evaluation.layers
        continuation = sum(
            1
            for check in (layers.ema_stack, layers.supertrend, layers.adx, layers.volume)
            if check.passed
        )
        position = _close_position(df)
        rank_score = evaluation.score.total + 5.0 * continuation + 10.0 * position
        candidates.append(
            BTSTCandidate(
                evaluation=evaluation,
                rank_score=round(rank_score, 2),
                close_position=round(position, 3),
            )
        )
    candidates.sort(key=lambda c: c.rank_score, reverse=True)
    return candidates[:top_n]
