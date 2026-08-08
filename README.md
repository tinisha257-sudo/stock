# NSE AI Trading Scanner

A 15-minute NSE intraday / BTST scanner: it pulls candles, computes indicators,
detects candlestick and chart patterns, scores each setup out of 100, builds a
trade plan (entry / stop / 1R-2R-3R targets), pushes Telegram alerts, journals
every signal, and backtests the whole thing with the *same* evaluation code the
live scanner uses.

## Honest status

The engine is complete and tested, **but the strategy as configured loses
money** on the only history currently available (59 days of 15-minute candles
from yfinance, net of 0.05% slippage + 0.03% brokerage per side, one position
per symbol at a time, scaling out at 1R/2R/3R with breakeven after T1):

| run | trades | win rate | profit factor | expectancy | max DD |
|---|---|---|---|---|---|
| intraday, 90 symbols | 1914 | 37.8% | 0.58 | -0.20% | -98.0% |
| intraday, 10 large caps | 218 | 38.1% | 0.67 | -0.13% | -30.8% |
| BTST, 10 large caps | 146 | 45.9% | 0.81 | -0.13% | -26.6% |

Do not trade this live. Two things must happen first: a real 200-day 15-minute
data source (yfinance caps intraday history at ~60 days), and a strategy
revision driven by the ablation table in the generated report. That table
already says the uncomfortable part out loud — across 1914 trades only the
chart-pattern and EMA-stack filters add expectancy, the 80-89 score band does
*not* outperform the 70-79 band, and most trades die at the session close
rather than at a target.

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Usage

```bash
nse-scanner explain RELIANCE                  # score one symbol right now
nse-scanner scan RELIANCE TCS INFY --dry-run  # one pass, print alerts
nse-scanner scan --loop                       # continuous, whole watchlist
nse-scanner backtest RELIANCE --days 59 --mode intraday --out reports/run1
nse-scanner journal                           # recorded signals
nse-scanner alert-test --dry-run              # Telegram connectivity
```

`--provider kite` swaps yfinance for Kite Connect (`KITE_API_KEY`,
`KITE_ACCESS_TOKEN`). Telegram is dry-run unless `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_CHAT_ID` are set.

## How it works

```
provider -> SQLite candle cache -> 15m session-aligned resample -> drop forming candle
         -> indicators (EMA20/50/200, RSI, MACD, ADX, Supertrend, ATR, volume ratio)
         -> candlestick (14) + chart (12) pattern engines
         -> 8-component score out of 100 -> trade plan -> dedupe gate -> alert + journal
```

`strategy/evaluator.py` is the single entry point for both live scanning and
backtesting, and it only ever sees `df.iloc[:i + 1]`, which is what makes the
backtest lookahead-free.

## Configuration

Everything tunable lives in `config/strategy.yaml`: indicator periods,
thresholds, the eight scoring weights (which must sum to 100), pattern
tolerances, trade-plan rules, alert de-duplication, and backtest cost and exit
assumptions. `config/watchlist.yaml` holds the ~90 symbol universe.

## Not built yet

F&O / options sizing is deliberately deferred until the underlying stock signal
shows positive expectancy in backtest and forward test.
