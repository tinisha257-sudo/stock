"""Strategy layers 1-2: trend, momentum, strength and participation.

Each check returns a boolean plus the underlying value so alerts and the CLI
can show *why* a condition passed, not merely that it did.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nse_scanner.config import StrategyConfig


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    value: float | None
    detail: str


@dataclass(frozen=True)
class LayerResult:
    ema_stack: Check
    supertrend: Check
    adx: Check
    rsi: Check
    macd: Check
    volume: Check

    def as_list(self) -> list[Check]:
        return [self.ema_stack, self.supertrend, self.adx, self.rsi, self.macd, self.volume]


def _f(row: pd.Series, key: str) -> float | None:
    value = row.get(key)
    if value is None or pd.isna(value):
        return None
    return float(value)


def evaluate_layers(row: pd.Series, cfg: StrategyConfig, direction: str) -> LayerResult:
    """Evaluate the numeric filters for a BUY (bullish) or SELL (bearish) setup."""
    th = cfg.thresholds
    bull = direction == "bullish"

    ema_fast, ema_mid, ema_slow = (
        _f(row, "ema_fast"),
        _f(row, "ema_mid"),
        _f(row, "ema_slow"),
    )
    if None in (ema_fast, ema_mid, ema_slow):
        stack_ok, stack_detail = False, "EMA not warmed up"
    elif bull:
        stack_ok = ema_fast > ema_mid > ema_slow
        stack_detail = f"EMA20 {ema_fast:.2f} / EMA50 {ema_mid:.2f} / EMA200 {ema_slow:.2f}"
    else:
        stack_ok = ema_fast < ema_mid < ema_slow
        stack_detail = f"EMA20 {ema_fast:.2f} / EMA50 {ema_mid:.2f} / EMA200 {ema_slow:.2f}"

    st_bullish = row.get("st_bullish")
    st_known = st_bullish is not None and not pd.isna(st_bullish)
    st_ok = bool(st_bullish) == bull if st_known else False
    st_detail = f"Supertrend {'BUY' if st_bullish else 'SELL'}"

    adx_value = _f(row, "adx")
    adx_ok = adx_value is not None and adx_value > float(th["adx_min"])

    rsi_value = _f(row, "rsi")
    if rsi_value is None:
        rsi_ok = False
    elif bull:
        rsi_ok = rsi_value > float(th["rsi_bull"])
    else:
        rsi_ok = rsi_value < float(th["rsi_bear"])

    macd_value, macd_signal = _f(row, "macd"), _f(row, "macd_signal")
    if macd_value is None or macd_signal is None:
        macd_ok = False
    else:
        macd_ok = macd_value > macd_signal if bull else macd_value < macd_signal

    vol_value = _f(row, "volume_ratio")
    vol_ok = vol_value is not None and vol_value >= float(th["volume_ratio_min"])

    return LayerResult(
        ema_stack=Check("EMA Stack", stack_ok, ema_fast, stack_detail),
        supertrend=Check("Supertrend", st_ok, None, st_detail),
        adx=Check(
            "ADX",
            adx_ok,
            adx_value,
            f"ADX {adx_value:.1f}" if adx_value is not None else "ADX n/a",
        ),
        rsi=Check(
            "RSI",
            rsi_ok,
            rsi_value,
            f"RSI {rsi_value:.1f}" if rsi_value is not None else "RSI n/a",
        ),
        macd=Check(
            "MACD",
            macd_ok,
            macd_value,
            (
                f"MACD {macd_value:.3f} vs Signal {macd_signal:.3f}"
                if macd_value is not None and macd_signal is not None
                else "MACD n/a"
            ),
        ),
        volume=Check(
            "Volume",
            vol_ok,
            vol_value,
            f"Vol x{vol_value:.2f}" if vol_value is not None else "Volume n/a",
        ),
    )
