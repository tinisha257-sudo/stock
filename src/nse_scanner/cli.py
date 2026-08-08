"""Command line interface: scan, backtest, journal and alert testing."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from nse_scanner.alerts.formatter import format_signal
from nse_scanner.alerts.telegram import TelegramNotifier
from nse_scanner.backtest.engine import run_backtest
from nse_scanner.backtest.metrics import compute_metrics
from nse_scanner.backtest.report import build_report
from nse_scanner.config import PROJECT_ROOT, load_config
from nse_scanner.data.provider_factory import get_provider
from nse_scanner.data.resample import drop_forming_candle
from nse_scanner.data.store import DataEngine
from nse_scanner.indicators.pipeline import compute_indicators
from nse_scanner.journal.repository import TradeJournal
from nse_scanner.scanner.loop import Scanner
from nse_scanner.scanner.market_hours import now_ist
from nse_scanner.strategy.evaluator import evaluate


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def _load_frame(symbol: str, provider_name: str | None, days: int, cfg) -> pd.DataFrame:
    engine = DataEngine(get_provider(provider_name))
    df = engine.backfill(symbol, "15m", days=days)
    if df.empty:
        return df
    df = drop_forming_candle(df, pd.Timestamp(now_ist()))
    return compute_indicators(df, cfg.strategy)


def cmd_scan(args: argparse.Namespace) -> int:
    cfg = load_config()
    symbols = [s.upper() for s in args.symbols] if args.symbols else cfg.watchlist
    scanner = Scanner(
        config=cfg,
        provider=get_provider(args.provider),
        notifier=TelegramNotifier(cfg.telegram, dry_run=args.dry_run),
        journal=TradeJournal(),
    )
    if args.loop:
        scanner.run_forever(interval_seconds=args.interval)
        return 0

    alerted = scanner.scan_once(symbols)
    if not alerted:
        print("No qualifying setups.")
        return 0
    for evaluation in alerted:
        print(format_signal(evaluation))
        print("-" * 60)
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    cfg = load_config()
    symbol = args.symbol.upper()
    df = _load_frame(symbol, args.provider, args.days, cfg)
    if df.empty:
        print(f"No data for {symbol}")
        return 1
    index = len(df) - 1
    if args.at:
        target = pd.Timestamp(args.at).tz_localize("Asia/Kolkata")
        index = int(df.index.get_indexer([target], method="nearest")[0])

    evaluation = evaluate(symbol, df, cfg.strategy, i=index)
    if evaluation is None:
        print("Not enough warmed-up data to evaluate.")
        return 1

    print(f"{symbol} @ {evaluation.timestamp:%Y-%m-%d %H:%M}  close={evaluation.price:.2f}")
    print(f"Direction evaluated: {evaluation.direction}")
    print(f"AI Score: {evaluation.score.total}/100 {evaluation.score.star_string} "
          f"({evaluation.score.label})\n")
    for component in evaluation.score.components:
        mark = "PASS" if component.earned else "  - "
        print(f"  [{mark}] {component.component:<22} {component.earned:>3}/{component.weight:<3} "
              f"{component.detail}")
    if evaluation.plan:
        plan = evaluation.plan
        print(f"\n  Entry {plan.entry}  SL {plan.stop_loss} (risk {plan.risk_pct}%)  "
              f"Targets {plan.targets}  RR 1:{plan.risk_reward}")
    else:
        print("\n  No trade plan (score below alert threshold).")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    cfg = load_config()
    symbols = [s.upper() for s in args.symbols] if args.symbols else cfg.watchlist[: args.limit]
    all_trades: list[pd.DataFrame] = []
    total_signals = 0

    for symbol in symbols:
        try:
            df = _load_frame(symbol, args.provider, args.days, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"  {symbol}: data error ({exc})")
            continue
        if df.empty:
            print(f"  {symbol}: no data")
            continue
        result = run_backtest(symbol, df, cfg.strategy, mode=args.mode, min_score=args.min_score)
        total_signals += result.signals
        frame = result.to_dataframe()
        print(f"  {symbol}: {len(df)} bars, {result.signals} signals, {len(frame)} trades")
        if not frame.empty:
            all_trades.append(frame)

    if not all_trades:
        print("\nNo trades generated. Nothing to report.")
        return 0

    trades = pd.concat(all_trades, ignore_index=True).sort_values("entry_ts")
    metrics = compute_metrics(trades)
    print("\n=== Performance (net of costs) ===")
    for key, value in metrics.as_dict().items():
        print(f"  {key:<20} {value}")

    out_dir = Path(args.out or PROJECT_ROOT / "reports")
    report = build_report(
        trades, f"Backtest report - {args.mode} - {len(symbols)} symbols", out_dir / "backtest.md"
    )
    trades.to_csv(out_dir / "trades.csv", index=False)
    print(f"\nReport: {report}\nTrades: {out_dir / 'trades.csv'}")
    return 0


def cmd_journal(args: argparse.Namespace) -> int:
    df = TradeJournal().to_dataframe(mode=args.mode)
    if df.empty:
        print("Journal is empty.")
        return 0
    columns = ["signal_ts", "symbol", "direction", "score", "entry", "stop_loss", "risk_reward"]
    print(df[columns].tail(args.limit).to_string(index=False))
    return 0


def cmd_alert_test(args: argparse.Namespace) -> int:
    cfg = load_config()
    notifier = TelegramNotifier(cfg.telegram, dry_run=args.dry_run)
    if not cfg.telegram.enabled and not args.dry_run:
        print("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set; use --dry-run to preview.")
        return 1
    ok = notifier.send("<b>NSE AI Scanner</b>\nTelegram connectivity test - delivery is working.")
    print("sent" if ok else "failed")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nse-scanner", description="NSE AI Trading Scanner")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--provider", default=None, help="yfinance | kite")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan the watchlist")
    scan.add_argument("symbols", nargs="*")
    scan.add_argument("--loop", action="store_true", help="run continuously")
    scan.add_argument("--interval", type=int, default=60)
    scan.add_argument("--dry-run", action="store_true", default=True)
    scan.add_argument("--send", dest="dry_run", action="store_false", help="actually send alerts")
    scan.set_defaults(func=cmd_scan)

    explain = sub.add_parser("explain", help="show every check for one symbol")
    explain.add_argument("symbol")
    explain.add_argument("--at", help="timestamp, e.g. '2025-01-15 11:30'")
    explain.add_argument("--days", type=int, default=59)
    explain.set_defaults(func=cmd_explain)

    backtest = sub.add_parser("backtest", help="replay history and measure performance")
    backtest.add_argument("symbols", nargs="*")
    backtest.add_argument("--days", type=int, default=59)
    backtest.add_argument("--limit", type=int, default=10, help="watchlist symbols to use")
    backtest.add_argument("--mode", choices=["intraday", "btst"], default="intraday")
    backtest.add_argument("--min-score", type=int, default=None)
    backtest.add_argument("--out", default=None)
    backtest.set_defaults(func=cmd_backtest)

    journal = sub.add_parser("journal", help="show recorded signals")
    journal.add_argument("--mode", default=None)
    journal.add_argument("--limit", type=int, default=20)
    journal.set_defaults(func=cmd_journal)

    alert = sub.add_parser("alert-test", help="verify Telegram delivery")
    alert.add_argument("--dry-run", action="store_true")
    alert.set_defaults(func=cmd_alert_test)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
