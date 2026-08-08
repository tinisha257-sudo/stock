"""Render an evaluation as the Telegram message shown on Slide 10."""

from __future__ import annotations

import html

from nse_scanner.strategy.evaluator import Evaluation


def _component(evaluation: Evaluation, name: str) -> str | None:
    for c in evaluation.score.components:
        if c.component == name and c.earned > 0:
            return c.detail
    return None


def format_signal(evaluation: Evaluation, timeframe: str = "15 MIN") -> str:
    bull = evaluation.direction == "bullish"
    emoji = "🟢" if bull else "🔴"
    action = "BUY" if bull else "SELL"
    score = evaluation.score
    layers = evaluation.layers

    lines = [
        f"{emoji} <b>AI {action} SIGNAL</b>",
        "",
        f"<b>Stock:</b> {html.escape(evaluation.symbol)}   |   <b>Timeframe:</b> {timeframe}",
        f"<b>AI Score:</b> {score.total}/100 {score.star_string}  ({html.escape(score.label)})",
        f"<b>Price:</b> {evaluation.price:.2f}   |   "
        f"<b>Time:</b> {evaluation.timestamp:%Y-%m-%d %H:%M}",
        "",
    ]

    def passing(*checks) -> list[str]:
        return [c.detail for c in checks if c.passed]

    trend_bits = passing(layers.ema_stack, layers.supertrend)
    momentum_bits = passing(layers.rsi, layers.macd)
    strength_bits = passing(layers.adx, layers.volume)

    if trend_bits:
        lines.append(f"<b>Trend:</b> {html.escape(' + '.join(trend_bits))}")
    if momentum_bits:
        lines.append(f"<b>Momentum:</b> {html.escape(' + '.join(momentum_bits))}")
    if strength_bits:
        lines.append(f"<b>Strength:</b> {html.escape(' + '.join(strength_bits))}")

    price_action = [
        b
        for b in (
            _component(evaluation, "Candlestick Pattern"),
            _component(evaluation, "Chart Pattern"),
        )
        if b
    ]
    if price_action:
        lines.append(f"<b>Price Action:</b> {html.escape(' + '.join(price_action))}")

    plan = evaluation.plan
    if plan is not None:
        target_line = "  |  ".join(
            f"T{n}: {t:.2f}" for n, t in enumerate(plan.targets, start=1)
        )
        lines += [
            "",
            "<b>Trade Plan</b>",
            f"Entry: {plan.entry:.2f}   |   Stop Loss: {plan.stop_loss:.2f} "
            f"(risk {plan.risk_pct:.2f}%)",
            target_line,
            f"Risk:Reward = 1:{plan.risk_reward:.2f}",
        ]

    lines += [
        "",
        "<i>Score reflects setup quality, not a guaranteed success probability.</i>",
    ]
    return "\n".join(lines)
