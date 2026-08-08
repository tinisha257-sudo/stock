"""Performance metrics required by Slide 14."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class PerformanceMetrics:
    trades: int
    wins: int
    losses: int
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    expectancy_pct: float
    profit_factor: float
    total_return_pct: float
    max_drawdown_pct: float
    avg_r_multiple: float
    sharpe: float
    avg_bars_held: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float((100.0 * (equity - peak) / peak).min())


def compute_metrics(trades: pd.DataFrame) -> PerformanceMetrics:
    if trades is None or trades.empty:
        return PerformanceMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    pnl = trades["pnl_pct"].astype(float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())

    # Compounded equity curve of a fixed-fraction allocation per trade.
    equity = (1.0 + pnl.sort_index() / 100.0).cumprod()
    total_return = float((equity.iloc[-1] - 1.0) * 100.0)

    sharpe = 0.0
    if len(pnl) > 1 and pnl.std(ddof=1) > 0:
        sharpe = float(pnl.mean() / pnl.std(ddof=1) * math.sqrt(len(pnl)))

    return PerformanceMetrics(
        trades=int(len(pnl)),
        wins=int(len(wins)),
        losses=int(len(losses)),
        win_rate=round(100.0 * len(wins) / len(pnl), 2),
        avg_win_pct=round(float(wins.mean()) if len(wins) else 0.0, 3),
        avg_loss_pct=round(float(losses.mean()) if len(losses) else 0.0, 3),
        expectancy_pct=round(float(pnl.mean()), 3),
        profit_factor=round(gross_profit / gross_loss, 3) if gross_loss > 0 else float("inf"),
        total_return_pct=round(total_return, 2),
        max_drawdown_pct=round(_max_drawdown(equity), 2),
        avg_r_multiple=round(float(trades["r_multiple"].astype(float).mean()), 3),
        sharpe=round(sharpe, 3),
        avg_bars_held=round(float(trades["bars_held"].astype(float).mean()), 1),
    )


def metrics_by(trades: pd.DataFrame, column: str) -> pd.DataFrame:
    """Break performance down by any categorical column (direction, stars, mode)."""
    if trades is None or trades.empty or column not in trades:
        return pd.DataFrame()
    rows = []
    for key, group in trades.groupby(column):
        row = compute_metrics(group).as_dict()
        row[column] = key
        rows.append(row)
    out = pd.DataFrame(rows)
    cols = [column] + [c for c in out.columns if c != column]
    return out[cols]
