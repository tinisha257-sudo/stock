"""Trade journal: every generated signal is recorded with its outcome."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from nse_scanner.config import DATA_DIR
from nse_scanner.strategy.evaluator import Evaluation

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol        TEXT NOT NULL,
    signal_ts     TEXT NOT NULL,
    direction     TEXT NOT NULL,
    score         INTEGER NOT NULL,
    stars         INTEGER NOT NULL,
    label         TEXT NOT NULL,
    components    TEXT NOT NULL,
    candlesticks  TEXT NOT NULL,
    chart_patterns TEXT NOT NULL,
    entry         REAL,
    stop_loss     REAL,
    targets       TEXT,
    risk_pct      REAL,
    risk_reward   REAL,
    mode          TEXT NOT NULL DEFAULT 'live',
    setup_hash    TEXT NOT NULL,
    UNIQUE (symbol, signal_ts, direction, mode)
);

CREATE TABLE IF NOT EXISTS outcomes (
    signal_id     INTEGER PRIMARY KEY REFERENCES signals(id),
    exit_ts       TEXT,
    exit_price    REAL,
    exit_reason   TEXT,
    pnl_pct       REAL,
    r_multiple    REAL,
    mfe_pct       REAL,
    mae_pct       REAL,
    bars_held     INTEGER
);
"""


@dataclass(frozen=True)
class Outcome:
    exit_ts: pd.Timestamp | None
    exit_price: float | None
    exit_reason: str
    pnl_pct: float
    r_multiple: float
    mfe_pct: float
    mae_pct: float
    bars_held: int


class TradeJournal:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or DATA_DIR / "journal.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    def record_signal(self, evaluation: Evaluation, mode: str = "live") -> int:
        plan = evaluation.plan
        row = (
            evaluation.symbol,
            evaluation.timestamp.isoformat(),
            evaluation.direction,
            evaluation.score.total,
            evaluation.score.stars,
            evaluation.score.label,
            json.dumps(
                {c.component: {"earned": c.earned, "detail": c.detail}
                 for c in evaluation.score.components}
            ),
            json.dumps([c.name for c in evaluation.candles if c.direction == evaluation.direction]),
            json.dumps([c.name for c in evaluation.charts if c.direction == evaluation.direction]),
            plan.entry if plan else None,
            plan.stop_loss if plan else None,
            json.dumps(plan.targets) if plan else None,
            plan.risk_pct if plan else None,
            plan.risk_reward if plan else None,
            mode,
            evaluation.setup_hash,
        )
        with closing(sqlite3.connect(self.path)) as conn:
            cur = conn.execute(
                "INSERT OR REPLACE INTO signals "
                "(symbol, signal_ts, direction, score, stars, label, components, candlesticks, "
                " chart_patterns, entry, stop_loss, targets, risk_pct, risk_reward, mode, "
                " setup_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                row,
            )
            conn.commit()
            return int(cur.lastrowid)

    def record_outcome(self, signal_id: int, outcome: Outcome) -> None:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO outcomes "
                "(signal_id, exit_ts, exit_price, exit_reason, pnl_pct, r_multiple, "
                " mfe_pct, mae_pct, bars_held) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    signal_id,
                    outcome.exit_ts.isoformat() if outcome.exit_ts is not None else None,
                    outcome.exit_price,
                    outcome.exit_reason,
                    outcome.pnl_pct,
                    outcome.r_multiple,
                    outcome.mfe_pct,
                    outcome.mae_pct,
                    outcome.bars_held,
                ),
            )
            conn.commit()

    def to_dataframe(self, mode: str | None = None) -> pd.DataFrame:
        query = (
            "SELECT s.*, o.exit_ts, o.exit_price, o.exit_reason, o.pnl_pct, o.r_multiple, "
            "       o.mfe_pct, o.mae_pct, o.bars_held "
            "FROM signals s LEFT JOIN outcomes o ON o.signal_id = s.id"
        )
        params: list = []
        if mode:
            query += " WHERE s.mode = ?"
            params.append(mode)
        query += " ORDER BY s.signal_ts"
        with closing(sqlite3.connect(self.path)) as conn:
            return pd.read_sql_query(query, conn, params=params)
