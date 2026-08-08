"""Configuration loading for strategy parameters, watchlist and secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = Path(os.environ.get("NSE_SCANNER_DATA_DIR", PROJECT_ROOT / "data"))


@dataclass(frozen=True)
class Rating:
    minimum: int
    stars: int
    label: str


@dataclass(frozen=True)
class StrategyConfig:
    raw: dict[str, Any]

    @property
    def indicators(self) -> dict[str, Any]:
        return self.raw["indicators"]

    @property
    def thresholds(self) -> dict[str, Any]:
        return self.raw["thresholds"]

    @property
    def weights(self) -> dict[str, int]:
        return self.raw["weights"]

    @property
    def candlestick(self) -> dict[str, Any]:
        return self.raw["candlestick"]

    @property
    def swings(self) -> dict[str, Any]:
        return self.raw["swings"]

    @property
    def chart_patterns(self) -> dict[str, Any]:
        return self.raw["chart_patterns"]

    @property
    def trade_plan(self) -> dict[str, Any]:
        return self.raw["trade_plan"]

    @property
    def confirmation(self) -> dict[str, Any]:
        return self.raw["confirmation"]

    @property
    def backtest(self) -> dict[str, Any]:
        return self.raw["backtest"]

    @property
    def min_alert_score(self) -> int:
        return int(self.raw["min_alert_score"])

    @property
    def ratings(self) -> list[Rating]:
        return [
            Rating(minimum=int(r["min"]), stars=int(r["stars"]), label=str(r["label"]))
            for r in self.raw["ratings"]
        ]

    def rate(self, score: float) -> Rating | None:
        for rating in sorted(self.ratings, key=lambda r: r.minimum, reverse=True):
            if score >= rating.minimum:
                return rating
        return None


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str | None = None
    chat_id: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)


@dataclass(frozen=True)
class AppConfig:
    strategy: StrategyConfig
    watchlist: list[str] = field(default_factory=list)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)


def load_strategy(path: Path | None = None) -> StrategyConfig:
    path = path or CONFIG_DIR / "strategy.yaml"
    raw = yaml.safe_load(path.read_text())
    weights_total = sum(raw["weights"].values())
    if weights_total != 100:
        raise ValueError(f"strategy weights must sum to 100, got {weights_total}")
    return StrategyConfig(raw=raw)


def load_watchlist(path: Path | None = None) -> list[str]:
    path = path or CONFIG_DIR / "watchlist.yaml"
    raw = yaml.safe_load(path.read_text())
    return [str(s).strip().upper() for s in raw["symbols"]]


def load_telegram() -> TelegramConfig:
    return TelegramConfig(
        bot_token=os.environ.get("TELEGRAM_BOT_TOKEN"),
        chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
    )


@lru_cache(maxsize=1)
def load_config() -> AppConfig:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return AppConfig(
        strategy=load_strategy(),
        watchlist=load_watchlist(),
        telegram=load_telegram(),
    )
