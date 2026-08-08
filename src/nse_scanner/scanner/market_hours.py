"""NSE market session helpers (IST)."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
OPEN = time(9, 15)
CLOSE = time(15, 30)
BTST_WINDOW_START = time(15, 0)

# Extend as needed; a missing holiday only causes a wasted scan, never bad data.
HOLIDAYS_2025: set[date] = set()


def now_ist() -> datetime:
    return datetime.now(tz=IST)


def is_weekday(dt: datetime) -> bool:
    return dt.weekday() < 5


def is_trading_day(dt: datetime | None = None) -> bool:
    dt = dt or now_ist()
    return is_weekday(dt) and dt.date() not in HOLIDAYS_2025


def is_market_open(dt: datetime | None = None) -> bool:
    dt = dt or now_ist()
    return is_trading_day(dt) and OPEN <= dt.time() < CLOSE


def is_btst_window(dt: datetime | None = None) -> bool:
    dt = dt or now_ist()
    return is_trading_day(dt) and dt.time() >= BTST_WINDOW_START
