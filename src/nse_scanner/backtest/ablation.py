"""Ablation study: which filters and patterns actually add a statistical edge.

Slide 14 asks for exactly this. Rather than trusting the assumed weights, we
compare performance of trades where a given component fired against those
where it did not, and report the per-pattern edge so components with no proven
value can be re-weighted or dropped.
"""

from __future__ import annotations

import pandas as pd

from nse_scanner.backtest.metrics import compute_metrics

COMPONENTS = [
    "EMA Stack",
    "Supertrend",
    "ADX",
    "RSI",
    "MACD",
    "Volume",
    "Candlestick Pattern",
    "Chart Pattern",
]


def _contains(series: pd.Series, token: str) -> pd.Series:
    return series.fillna("").str.contains(token, regex=False)


def component_edge(trades: pd.DataFrame, min_samples: int = 5) -> pd.DataFrame:
    """Compare with/without performance for each scoring component."""
    if trades is None or trades.empty:
        return pd.DataFrame()
    rows = []
    for component in COMPONENTS:
        mask = _contains(trades["components"], component)
        present, absent = trades[mask], trades[~mask]
        if len(present) < min_samples or len(absent) < min_samples:
            rows.append(
                {
                    "component": component,
                    "n_with": len(present),
                    "n_without": len(absent),
                    "verdict": "insufficient sample",
                }
            )
            continue
        with_m, without_m = compute_metrics(present), compute_metrics(absent)
        delta = with_m.expectancy_pct - without_m.expectancy_pct
        rows.append(
            {
                "component": component,
                "n_with": with_m.trades,
                "n_without": without_m.trades,
                "win_rate_with": with_m.win_rate,
                "win_rate_without": without_m.win_rate,
                "expectancy_with": with_m.expectancy_pct,
                "expectancy_without": without_m.expectancy_pct,
                "expectancy_delta": round(delta, 3),
                "profit_factor_with": with_m.profit_factor,
                "verdict": "adds edge" if delta > 0 else "no edge",
            }
        )
    return pd.DataFrame(rows)


def pattern_edge(trades: pd.DataFrame, column: str, min_samples: int = 3) -> pd.DataFrame:
    """Per-pattern performance for candlestick or chart pattern columns."""
    if trades is None or trades.empty or column not in trades:
        return pd.DataFrame()
    names: set[str] = set()
    for value in trades[column].fillna(""):
        names.update(n for n in str(value).split(",") if n)
    rows = []
    for name in sorted(names):
        subset = trades[_contains(trades[column], name)]
        if len(subset) < min_samples:
            continue
        m = compute_metrics(subset)
        rows.append(
            {
                "pattern": name,
                "trades": m.trades,
                "win_rate": m.win_rate,
                "expectancy_pct": m.expectancy_pct,
                "profit_factor": m.profit_factor,
                "avg_r": m.avg_r_multiple,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("expectancy_pct", ascending=False) if not out.empty else out


def score_band_edge(trades: pd.DataFrame) -> pd.DataFrame:
    """Does a higher AI score actually correspond to better outcomes?"""
    if trades is None or trades.empty:
        return pd.DataFrame()
    bands = pd.cut(
        trades["score"].astype(int),
        bins=[0, 69, 79, 89, 94, 100],
        labels=["<70", "70-79", "80-89", "90-94", "95-100"],
    )
    rows = []
    for band, group in trades.groupby(bands, observed=True):
        m = compute_metrics(group)
        row = m.as_dict()
        row["score_band"] = str(band)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    cols = ["score_band"] + [c for c in out.columns if c != "score_band"]
    return out[cols]
