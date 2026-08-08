"""Render a markdown backtest report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nse_scanner.backtest.ablation import component_edge, pattern_edge, score_band_edge
from nse_scanner.backtest.metrics import compute_metrics, metrics_by


def _table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    return df.to_markdown(index=False) + "\n"


def build_report(trades: pd.DataFrame, title: str, out_path: Path) -> Path:
    overall = compute_metrics(trades)
    sections = [
        f"# {title}",
        "",
        "> The 100-point score measures setup quality. The numbers below are the only",
        "> evidence of actual performance, and they are net of slippage and brokerage.",
        "",
        "## Overall performance",
        "",
        _table(pd.DataFrame([overall.as_dict()])),
        "## By direction",
        "",
        _table(metrics_by(trades, "direction")),
        "## By score band",
        "",
        _table(score_band_edge(trades)),
        "## Component ablation (does each filter earn its weight?)",
        "",
        _table(component_edge(trades)),
        "## Candlestick pattern edge",
        "",
        _table(pattern_edge(trades, "candlesticks")),
        "## Chart pattern edge",
        "",
        _table(pattern_edge(trades, "chart_patterns")),
        "## Exit reason distribution",
        "",
        _table(
            trades["exit_reason"].value_counts().rename_axis("exit_reason").reset_index(name="count")
            if trades is not None and not trades.empty
            else pd.DataFrame()
        ),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections))
    return out_path
