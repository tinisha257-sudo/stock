"""Signal confirmation and duplicate-alert protection (requirement Slide 9).

The scanner evaluates every 60 seconds but strategy logic runs on 15-minute
candles. Two rules keep Telegram quiet:

1. An actionable alert fires only on a *newly closed* 15-minute candle, so an
   in-progress bar cannot trigger anything.
2. While the same setup remains active, it stays suppressed. It re-arms only
   when the setup breaks, the cooldown elapses, or a materially new event
   occurs (a score-band upgrade, or a different pattern set).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from nse_scanner.config import StrategyConfig
from nse_scanner.strategy.evaluator import Evaluation


@dataclass
class _State:
    setup_hash: str
    stars: int
    bar_timestamp: pd.Timestamp
    bar_count: int = 0


@dataclass
class SignalGate:
    """Decides whether an evaluation should produce an alert."""

    cfg: StrategyConfig
    _last_bar_seen: dict[str, pd.Timestamp] = field(default_factory=dict)
    _active: dict[str, _State] = field(default_factory=dict)

    def reset(self, symbol: str | None = None) -> None:
        if symbol is None:
            self._last_bar_seen.clear()
            self._active.clear()
        else:
            self._last_bar_seen.pop(symbol, None)
            self._active.pop(symbol, None)

    def _is_new_bar(self, evaluation: Evaluation) -> bool:
        last = self._last_bar_seen.get(evaluation.symbol)
        return last is None or evaluation.timestamp > last

    def should_alert(self, evaluation: Evaluation) -> tuple[bool, str]:
        """Return ``(fire, reason)`` for this evaluation."""
        conf = self.cfg.confirmation
        symbol = evaluation.symbol
        new_bar = self._is_new_bar(evaluation)

        if new_bar:
            self._last_bar_seen[symbol] = evaluation.timestamp
            active = self._active.get(symbol)
            if active is not None:
                active.bar_count += 1

        if conf["require_closed_candle"] and not new_bar:
            return False, "same 15m candle already evaluated"

        if evaluation.score.total < self.cfg.min_alert_score:
            self._active.pop(symbol, None)
            return False, f"score {evaluation.score.total} below {self.cfg.min_alert_score}"

        if evaluation.plan is None:
            return False, "no valid trade plan"

        active = self._active.get(symbol)
        if active is None:
            self._active[symbol] = _State(
                setup_hash=evaluation.setup_hash,
                stars=evaluation.score.stars,
                bar_timestamp=evaluation.timestamp,
            )
            return True, "new setup"

        if active.setup_hash == evaluation.setup_hash:
            if active.bar_count >= int(conf["cooldown_bars"]):
                active.bar_count = 0
                active.bar_timestamp = evaluation.timestamp
                return True, "cooldown elapsed, setup still active"
            return False, "duplicate of active setup"

        upgraded = evaluation.score.stars > active.stars
        if conf["rearm_on_score_band_change"] and upgraded:
            self._active[symbol] = _State(
                setup_hash=evaluation.setup_hash,
                stars=evaluation.score.stars,
                bar_timestamp=evaluation.timestamp,
            )
            return True, "score band upgraded"

        self._active[symbol] = _State(
            setup_hash=evaluation.setup_hash,
            stars=evaluation.score.stars,
            bar_timestamp=evaluation.timestamp,
        )
        return True, "qualifying setup changed"
