"""The continuous scanner: refresh every 60s, decide on 15-minute candles.

Per-symbol failures are isolated so one bad ticker can never stop the loop,
and the still-forming candle is dropped before evaluation so strategy logic
only ever sees completed bars.
"""

from __future__ import annotations

import logging
import time as time_module
from dataclasses import dataclass, field

import pandas as pd

from nse_scanner.alerts.formatter import format_signal
from nse_scanner.alerts.telegram import TelegramNotifier
from nse_scanner.config import AppConfig
from nse_scanner.data.base import DataProvider
from nse_scanner.data.resample import drop_forming_candle
from nse_scanner.data.store import DataEngine
from nse_scanner.indicators.pipeline import compute_indicators
from nse_scanner.journal.repository import TradeJournal
from nse_scanner.scanner.market_hours import is_market_open, now_ist
from nse_scanner.strategy.confirmation import SignalGate
from nse_scanner.strategy.evaluator import Evaluation, evaluate

log = logging.getLogger(__name__)


@dataclass
class Scanner:
    config: AppConfig
    provider: DataProvider
    notifier: TelegramNotifier
    journal: TradeJournal
    engine: DataEngine = field(init=False)
    gate: SignalGate = field(init=False)

    def __post_init__(self) -> None:
        self.engine = DataEngine(self.provider)
        self.gate = SignalGate(cfg=self.config.strategy)

    def evaluate_symbol(self, symbol: str, refresh: bool = True) -> Evaluation | None:
        df = self.engine.get(symbol, "15m", refresh=refresh)
        if df.empty:
            return None
        df = drop_forming_candle(df, pd.Timestamp(now_ist()))
        if df.empty:
            return None
        enriched = compute_indicators(df, self.config.strategy)
        return evaluate(symbol, enriched, self.config.strategy)

    def scan_once(self, symbols: list[str] | None = None) -> list[Evaluation]:
        """One full pass over the watchlist; returns the evaluations that alerted."""
        symbols = symbols or self.config.watchlist
        alerted: list[Evaluation] = []
        for symbol in symbols:
            try:
                evaluation = self.evaluate_symbol(symbol)
            except Exception:  # noqa: BLE001 - one bad symbol must not kill the scan
                log.exception("evaluation failed for %s", symbol)
                continue
            if evaluation is None:
                continue
            fire, reason = self.gate.should_alert(evaluation)
            if not fire:
                log.debug("%s suppressed: %s", symbol, reason)
                continue
            self.journal.record_signal(evaluation, mode="live")
            self.notifier.send(format_signal(evaluation))
            alerted.append(evaluation)
            log.info(
                "ALERT %s %s score=%s (%s)",
                symbol,
                evaluation.direction,
                evaluation.score.total,
                reason,
            )
        return alerted

    def run_forever(self, interval_seconds: int = 60, after_hours_seconds: int = 900) -> None:
        log.info("scanner started for %s symbols", len(self.config.watchlist))
        while True:
            open_now = is_market_open()
            try:
                self.scan_once()
            except Exception:  # noqa: BLE001 - the loop must survive anything
                log.exception("scan pass failed")
            time_module.sleep(interval_seconds if open_now else after_hours_seconds)
