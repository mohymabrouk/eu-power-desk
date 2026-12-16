"""Shared helpers: paths, time zones, .env access, a polite HTTP fetcher, logging, atomic writes."""

from __future__ import annotations

import logging
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
UTC = timezone.utc
BERLIN = ZoneInfo("Europe/Berlin")
USER_AGENT = "eu-power-desk-research/0.1"
# Decision times per stage, Berlin wall clock on D-1. FCR 07:30 vs 07:45 is still open (docs disagree).
DECISIONS = {"FCR": (7, 30), "DA": (11, 30)}
_SECRETS = (
    re.compile(r"(securityToken=)[^&\s]+"),  # ENTSO-E key in URLs
    re.compile(r"(/bot)\d+:[A-Za-z0-9_-]+"),  # Telegram bot token in API URLs
    re.compile(r"()\b\d{6,}:[A-Za-z0-9_-]{30,}"),  # a bare Telegram bot token
)


def env(name: str) -> str:
    """Value of `name` from the environment, else from ROOT/.env. Raises if missing or empty."""
    value = os.environ.get(name, "")
    if not value and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
            key, sep, val = line.partition("=")
            if sep and key.strip() == name and not line.lstrip().startswith("#"):
                value = val.strip().strip('"').strip("'")
    if not value:
        raise RuntimeError(f"{name} is not set (add it to .env)")
    return value


def redact(text: str) -> str:
    """Text with API keys and bot tokens masked; use on every URL or error message before logging it."""
    for pattern in _SECRETS:
        text = pattern.sub(r"\1***", text)
    return text


def now_utc() -> datetime:
    return datetime.now(UTC)


def berlin_ts(d: date, hour: int, minute: int = 0) -> datetime:
    """Europe/Berlin wall-clock time `hour:minute` on day `d` (hour may be 24), as UTC."""
    day = d + timedelta(days=hour // 24)
    local = datetime(day.year, day.month, day.day, hour % 24, minute, tzinfo=BERLIN)
    return local.astimezone(UTC)


def stage_runs(delivery: date):
    """(stage, run_date, cycle, steps, decision_ts) of the ECMWF run each bid on `delivery` uses (3-hourly steps):
    FCR stage = 12z run of D-2, steps 33..60; DA stage = 00z run of D-1, steps 21..48. Used by ecmwf and weather."""
    d1 = delivery - timedelta(days=1)
    return [
        ("FCR", delivery - timedelta(days=2), 12, list(range(33, 61, 3)), berlin_ts(d1, *DECISIONS["FCR"])),
        ("DA", d1, 0, list(range(21, 49, 3)), berlin_ts(d1, *DECISIONS["DA"])),
    ]


def setup_logging(name: str) -> logging.Logger:
    # httpx logs every request URL at INFO, and a Telegram URL holds the bot token: keep those lines off
    # even if a library configures the root logger.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(DATA / "logs" / f"{name}.log", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


class Fetcher:
    """HTTP GET with a minimum gap between requests and retries with jittered backoff.

    Retries transport errors, 429 and 5xx. Returns the response for statuses in
    `ok` or `final`; raises for any other status. Secrets in URLs are redacted in messages.
    """

    def __init__(
        self,
        name: str,
        log: logging.Logger,
        min_interval: float,
        max_tries: int = 8,
        backoff_base: float = 1.0,
        backoff_cap: float = 60.0,
        timeout: float = 60.0,
    ) -> None:
        self.name = name
        self.log = log
        self.min_interval = min_interval
        self.max_tries = max_tries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.client = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=timeout, follow_redirects=True
        )
        self._last = 0.0
        self.n_requests = 0
        self.n_retries = 0
        self.status_counts: Counter[int] = Counter()

    def _pace(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.monotonic()

    def get(
        self,
        url: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        ok: tuple[int, ...] = (200, 206),
        final: tuple[int, ...] = (),
    ) -> httpx.Response:
        last_err = ""
        for attempt in range(1, self.max_tries + 1):
            self._pace()
            self.n_requests += 1
            retry_after = None
            try:
                r = self.client.get(url, params=params, headers=headers)
            except httpx.TransportError as e:
                last_err = redact(f"{type(e).__name__}: {e}")
            else:
                self.status_counts[r.status_code] += 1
                if r.status_code in ok or r.status_code in final:
                    return r
                if r.status_code != 429 and r.status_code < 500:
                    raise RuntimeError(
                        redact(f"{self.name}: HTTP {r.status_code} for {r.url}: {r.text[:200]}")
                    )
                last_err = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After")
            self.n_retries += 1
            delay = min(self.backoff_cap, self.backoff_base * 2 ** (attempt - 1))
            delay = delay / 2 + random.uniform(0, delay / 2)
            if retry_after and retry_after.isdigit():
                delay = max(delay, float(retry_after))
            self.log.warning(
                "%s: %s (try %d/%d), waiting %.0fs", self.name, last_err, attempt, self.max_tries, delay
            )
            time.sleep(delay)
        raise RuntimeError(
            redact(f"{self.name}: gave up after {self.max_tries} tries on {url} ({last_err})")
        )


def free_gb(path: Path = DATA) -> float:
    """Free space in GB on the disk that holds `path` (or its nearest existing parent folder)."""
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
