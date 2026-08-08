"""Telegram delivery with retry, backoff and a dry-run mode."""

from __future__ import annotations

import logging
import time

import httpx

from nse_scanner.config import TelegramConfig

log = logging.getLogger(__name__)

API = "https://api.telegram.org/bot{token}/sendMessage"


class TelegramNotifier:
    def __init__(
        self,
        cfg: TelegramConfig,
        dry_run: bool = False,
        max_retries: int = 3,
        timeout: float = 10.0,
    ) -> None:
        self.cfg = cfg
        self.dry_run = dry_run or not cfg.enabled
        self.max_retries = max_retries
        self.timeout = timeout
        self.failed: list[str] = []

    def send(self, text: str) -> bool:
        if self.dry_run:
            log.info("[dry-run telegram]\n%s", text)
            return True
        url = API.format(token=self.cfg.bot_token)
        payload = {
            "chat_id": self.cfg.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = httpx.post(url, json=payload, timeout=self.timeout)
                if response.status_code == 429:
                    retry_after = float(response.json().get("parameters", {}).get("retry_after", 5))
                    time.sleep(retry_after)
                    continue
                response.raise_for_status()
                return True
            except Exception as exc:  # noqa: BLE001 - delivery must never crash the scanner
                log.warning(
                    "telegram send failed (attempt %s/%s): %s", attempt, self.max_retries, exc
                )
                time.sleep(delay)
                delay *= 2
        self.failed.append(text)
        log.error("telegram delivery gave up; message queued in dead letter list")
        return False
