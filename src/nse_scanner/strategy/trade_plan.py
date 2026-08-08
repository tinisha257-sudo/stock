"""Trade management layer: entry, structural stop loss, R-multiple targets.

The stop is derived from market structure (the most recent swing plus an ATR
buffer) rather than an arbitrary percentage, as the requirement specifies. It
is then clamped to a sane risk band so a stop that sits absurdly close to
entry cannot manufacture an inflated risk:reward.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nse_scanner.config import StrategyConfig
from nse_scanner.patterns.swings import last_swing_high, last_swing_low


@dataclass(frozen=True)
class TradePlan:
    direction: str
    entry: float
    stop_loss: float
    targets: list[float]
    risk_per_share: float
    risk_pct: float
    risk_reward: float  # against the final target

    def as_dict(self) -> dict[str, float | str | list[float]]:
        return {
            "direction": self.direction,
            "entry": self.entry,
            "stop_loss": self.stop_loss,
            "targets": self.targets,
            "risk_per_share": self.risk_per_share,
            "risk_pct": self.risk_pct,
            "risk_reward": self.risk_reward,
        }


def build_trade_plan(
    df: pd.DataFrame, i: int, direction: str, cfg: StrategyConfig
) -> TradePlan | None:
    tp = cfg.trade_plan
    row = df.iloc[i]
    bull = direction == "bullish"

    entry = float(row["high"]) if tp["entry_mode"] == "break_of_high" and bull else float(
        row["close"]
    )
    if tp["entry_mode"] == "break_of_high" and not bull:
        entry = float(row["low"])

    atr_value = float(row["atr"]) if not pd.isna(row.get("atr")) else 0.0
    buffer = float(tp["sl_atr_buffer"]) * atr_value
    lookback = int(tp["sl_swing_lookback"])

    if bull:
        structural = last_swing_low(df, i, lookback) - buffer
        stop = min(structural, entry * (1 - float(tp["min_risk_pct"]) / 100.0))
        max_stop = entry * (1 - float(tp["max_risk_pct"]) / 100.0)
        stop = max(stop, max_stop)
        risk = entry - stop
    else:
        structural = last_swing_high(df, i, lookback) + buffer
        stop = max(structural, entry * (1 + float(tp["min_risk_pct"]) / 100.0))
        max_stop = entry * (1 + float(tp["max_risk_pct"]) / 100.0)
        stop = min(stop, max_stop)
        risk = stop - entry

    if risk <= 0 or entry <= 0:
        return None

    multiples = [float(m) for m in tp["target_r_multiples"]]
    targets = [entry + m * risk if bull else entry - m * risk for m in multiples]
    reward = abs(targets[-1] - entry)

    return TradePlan(
        direction=direction,
        entry=round(entry, 2),
        stop_loss=round(stop, 2),
        targets=[round(t, 2) for t in targets],
        risk_per_share=round(risk, 2),
        risk_pct=round(100.0 * risk / entry, 2),
        risk_reward=round(reward / risk, 2),
    )
