"""Bar-by-bar backtest replay with strict no-lookahead.

The engine walks bars forward and calls the *same* ``evaluate`` function the
live scanner uses, passing only ``df.iloc[:i + 1]``. Exits are then simulated
on subsequent bars. Costs (brokerage and slippage) are applied to every trade
so the reported numbers are net, not gross.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from nse_scanner.config import StrategyConfig
from nse_scanner.indicators.pipeline import warmup_bars
from nse_scanner.strategy.confirmation import SignalGate
from nse_scanner.strategy.evaluator import Evaluation, evaluate


@dataclass(frozen=True)
class Trade:
    symbol: str
    direction: str
    entry_ts: pd.Timestamp
    entry: float
    stop_loss: float
    targets: list[float]
    score: int
    stars: int
    components: list[str]
    candlesticks: list[str]
    chart_patterns: list[str]
    exit_ts: pd.Timestamp
    exit_price: float
    exit_reason: str
    pnl_pct: float
    r_multiple: float
    mfe_pct: float
    mae_pct: float
    bars_held: int
    mode: str


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    evaluations: int = 0
    signals: int = 0

    def to_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(
            [
                {
                    "symbol": t.symbol,
                    "direction": t.direction,
                    "entry_ts": t.entry_ts,
                    "entry": t.entry,
                    "stop_loss": t.stop_loss,
                    "score": t.score,
                    "stars": t.stars,
                    "components": ",".join(t.components),
                    "candlesticks": ",".join(t.candlesticks),
                    "chart_patterns": ",".join(t.chart_patterns),
                    "exit_ts": t.exit_ts,
                    "exit_price": t.exit_price,
                    "exit_reason": t.exit_reason,
                    "pnl_pct": t.pnl_pct,
                    "r_multiple": t.r_multiple,
                    "mfe_pct": t.mfe_pct,
                    "mae_pct": t.mae_pct,
                    "bars_held": t.bars_held,
                    "mode": t.mode,
                }
                for t in self.trades
            ]
        )


def _fractions(cfg: StrategyConfig, n_targets: int) -> list[float]:
    """Position fraction booked at each target, padded/truncated to fit."""
    bt = cfg.backtest
    if str(bt.get("exit_policy", "final_target")) != "scale_out":
        return [0.0] * (n_targets - 1) + [1.0]
    raw = [float(x) for x in bt.get("scale_out_fractions", [])][:n_targets]
    raw += [0.0] * (n_targets - len(raw))
    total = sum(raw)
    if total <= 0:
        return [0.0] * (n_targets - 1) + [1.0]
    return [x / total for x in raw]


def _simulate_exit(
    df: pd.DataFrame,
    entry_index: int,
    evaluation: Evaluation,
    cfg: StrategyConfig,
    mode: str,
) -> tuple[Trade, int] | None:
    plan = evaluation.plan
    if plan is None:
        return None
    bt = cfg.backtest
    bull = evaluation.direction == "bullish"
    entry = plan.entry
    risk = plan.risk_per_share
    max_bars = int(bt["max_holding_bars"] if mode == "intraday" else bt["btst_max_holding_bars"])
    intraday_cutoff = pd.to_datetime(bt["intraday_exit_time"]).time()
    fractions = _fractions(cfg, len(plan.targets))
    breakeven_after = int(bt.get("breakeven_after_target", 0))

    stop = plan.stop_loss
    filled = 0  # number of targets already booked
    booked_gross = 0.0  # weighted realised return, in fraction-of-entry terms
    remaining = 1.0
    best, worst = entry, entry
    exit_price, exit_reason, exit_ts, bars_held = None, "", df.index[-1], 0
    exit_index = min(entry_index + max_bars, len(df) - 1)

    def signed(price: float) -> float:
        return (price - entry) / entry if bull else (entry - price) / entry

    for offset in range(1, max_bars + 1):
        j = entry_index + offset
        if j >= len(df):
            break
        bar = df.iloc[j]
        high, low = float(bar["high"]), float(bar["low"])
        best = max(best, high) if bull else min(best, low)
        worst = min(worst, low) if bull else max(worst, high)
        bars_held = offset
        exit_index = j

        # A bar that spans both levels is resolved pessimistically as a stop.
        if (low <= stop) if bull else (high >= stop):
            booked_gross += remaining * signed(stop)
            exit_price = stop
            exit_reason = "breakeven_stop" if filled and stop == entry else "stop_loss"
            exit_ts = df.index[j]
            remaining = 0.0
            break

        while filled < len(plan.targets):
            level = plan.targets[filled]
            if not (high >= level if bull else low <= level):
                break
            part = min(fractions[filled], remaining)
            booked_gross += part * signed(level)
            remaining -= part
            filled += 1
            if breakeven_after and filled >= breakeven_after:
                stop = entry
        if remaining <= 1e-9:
            exit_price = plan.targets[filled - 1]
            exit_reason = "target"
            exit_ts = df.index[j]
            break

        if mode == "intraday" and df.index[j].time() >= intraday_cutoff:
            exit_price = float(bar["close"])
            booked_gross += remaining * signed(exit_price)
            remaining = 0.0
            exit_reason = "session_close"
            exit_ts = df.index[j]
            break

    if exit_price is None:
        j = exit_index
        exit_price = float(df.iloc[j]["close"])
        booked_gross += remaining * signed(exit_price)
        remaining = 0.0
        exit_reason = "time_exit"
        exit_ts = df.index[j]
        bars_held = j - entry_index

    cost_pct = 2 * (float(bt["slippage_pct"]) + float(bt["brokerage_pct"])) / 100.0
    pnl_pct = 100.0 * (booked_gross - cost_pct)
    r_multiple = (booked_gross * entry / risk) if risk else 0.0

    trade = Trade(
        symbol=evaluation.symbol,
        direction=evaluation.direction,
        entry_ts=evaluation.timestamp,
        entry=entry,
        stop_loss=plan.stop_loss,
        targets=plan.targets,
        score=evaluation.score.total,
        stars=evaluation.score.stars,
        components=[c.component for c in evaluation.score.passed_components],
        candlesticks=[c.name for c in evaluation.candles if c.direction == evaluation.direction],
        chart_patterns=[c.name for c in evaluation.charts if c.direction == evaluation.direction],
        exit_ts=exit_ts,
        exit_price=round(exit_price, 2),
        exit_reason=exit_reason,
        pnl_pct=round(pnl_pct, 3),
        r_multiple=round(r_multiple, 3),
        mfe_pct=round(100.0 * abs(best - entry) / entry, 3),
        mae_pct=round(100.0 * abs(worst - entry) / entry, 3),
        bars_held=bars_held,
        mode=mode,
    )
    return trade, exit_index


def run_backtest(
    symbol: str,
    df: pd.DataFrame,
    cfg: StrategyConfig,
    mode: str = "intraday",
    min_score: int | None = None,
) -> BacktestResult:
    """Replay ``df`` bar by bar, generating and resolving trades."""
    result = BacktestResult()
    if df.empty:
        return result
    gate = SignalGate(cfg=cfg)
    threshold = cfg.min_alert_score if min_score is None else min_score
    start = warmup_bars(cfg)
    allow_overlap = bool(cfg.backtest.get("allow_overlapping_trades", True))
    busy_until = -1

    for i in range(start, len(df) - 1):
        evaluation = evaluate(symbol, df, cfg, i=i)
        result.evaluations += 1
        if evaluation is None or evaluation.score.total < threshold:
            continue
        fire, _ = gate.should_alert(evaluation)
        if not fire:
            continue
        result.signals += 1
        if not allow_overlap and i <= busy_until:
            continue
        outcome = _simulate_exit(df, i, evaluation, cfg, mode)
        if outcome is not None:
            trade, exit_index = outcome
            result.trades.append(trade)
            busy_until = exit_index
    return result
