from __future__ import annotations

import pandas as pd

from nse_scanner.alerts.formatter import format_signal
from nse_scanner.alerts.telegram import TelegramNotifier
from nse_scanner.config import TelegramConfig
from nse_scanner.data.base import normalize_frame
from nse_scanner.data.resample import drop_forming_candle, is_candle_closed, resample_to_15m
from nse_scanner.data.store import CandleStore, DataEngine
from nse_scanner.journal.repository import TradeJournal
from nse_scanner.strategy.evaluator import Evaluation
from nse_scanner.strategy.layers import evaluate_layers
from nse_scanner.strategy.scoring import score_setup
from nse_scanner.strategy.trade_plan import TradePlan


def _one_minute_session() -> pd.DataFrame:
    index = pd.date_range("2025-01-01 09:15", "2025-01-01 15:29", freq="1min", tz="Asia/Kolkata")
    return pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0}, index=index
    )


def test_resample_aligns_to_nse_session():
    bars = resample_to_15m(_one_minute_session())
    assert str(bars.index[0].time()) == "09:15:00"
    assert str(bars.index[1].time()) == "09:30:00"
    assert str(bars.index[-1].time()) == "15:15:00"
    assert len(bars) == 25


def test_resample_aggregates_correctly():
    bars = resample_to_15m(_one_minute_session())
    assert bars["volume"].iloc[0] == 150.0
    assert bars["high"].iloc[0] == 101.0
    assert bars["low"].iloc[0] == 99.0


def test_normalize_frame_sorts_and_localizes():
    index = pd.DatetimeIndex(["2025-01-02 10:00", "2025-01-01 10:00"])
    df = pd.DataFrame(
        {"Open": [1.0, 2.0], "High": [1, 2], "Low": [1, 2], "Close": [1, 2], "Volume": [1, 2]},
        index=index,
    )
    out = normalize_frame(df)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.is_monotonic_increasing
    assert str(out.index.tz) == "Asia/Kolkata"


def test_forming_candle_is_dropped():
    bars = resample_to_15m(_one_minute_session())
    mid_bar = bars.index[-1] + pd.Timedelta(minutes=7)
    assert not is_candle_closed(bars, mid_bar)
    assert len(drop_forming_candle(bars, mid_bar)) == len(bars) - 1

    after = bars.index[-1] + pd.Timedelta(minutes=15)
    assert is_candle_closed(bars, after)
    assert len(drop_forming_candle(bars, after)) == len(bars)


def test_candle_store_roundtrip(tmp_path):
    store = CandleStore(tmp_path / "candles.db")
    bars = resample_to_15m(_one_minute_session())
    assert store.write("TEST", "15m", bars) == len(bars)
    read_back = store.read("TEST", "15m")
    assert len(read_back) == len(bars)
    assert store.last_timestamp("TEST", "15m") == bars.index[-1]
    # Re-writing the same rows must not duplicate them.
    store.write("TEST", "15m", bars)
    assert len(store.read("TEST", "15m")) == len(bars)


class _StubProvider:
    name = "stub"

    def fetch_intraday(self, symbol, interval="15m", start=None, end=None):
        return resample_to_15m(_one_minute_session())

    def fetch_daily(self, symbol, start=None, end=None):
        return resample_to_15m(_one_minute_session())


def test_data_engine_caches(tmp_path):
    engine = DataEngine(_StubProvider(), CandleStore(tmp_path / "c.db"))
    first = engine.backfill("TEST", "15m", days=5)
    cached = engine.get("TEST", "15m", refresh=False)
    assert len(first) == len(cached) == 25


def _sample_evaluation(cfg) -> Evaluation:
    row = pd.Series(
        {
            "ema_fast": 120.0, "ema_mid": 110.0, "ema_slow": 100.0, "st_bullish": True,
            "adx": 32.0, "rsi": 68.0, "macd": 1.2, "macd_signal": 0.8, "volume_ratio": 2.1,
        }
    )
    layers = evaluate_layers(row, cfg, "bullish")
    score = score_setup(layers, [], [], cfg, "bullish")
    plan = TradePlan("bullish", 2500.0, 2470.0, [2530.0, 2560.0, 2590.0], 30.0, 1.2, 3.0)
    return Evaluation(
        symbol="RELIANCE", timestamp=pd.Timestamp("2025-01-01 09:30", tz="Asia/Kolkata"),
        index=10, direction="bullish", price=2500.0, layers=layers, candles=[], charts=[],
        score=score, plan=plan,
    )


def test_alert_format_contains_required_sections(cfg):
    text = format_signal(_sample_evaluation(cfg))
    for expected in ["AI BUY SIGNAL", "RELIANCE", "15 MIN", "AI Score", "Trend:", "Momentum:",
                     "Strength:", "Trade Plan", "Risk:Reward"]:
        assert expected in text


def test_dry_run_notifier_never_calls_network():
    notifier = TelegramNotifier(TelegramConfig(), dry_run=True)
    assert notifier.send("hello") is True
    assert notifier.failed == []


def test_journal_records_signal_and_reads_back(tmp_path, cfg):
    journal = TradeJournal(tmp_path / "journal.db")
    signal_id = journal.record_signal(_sample_evaluation(cfg), mode="test")
    assert signal_id > 0
    df = journal.to_dataframe(mode="test")
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "RELIANCE"
    assert df.iloc[0]["risk_reward"] == 3.0
