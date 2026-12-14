"""Day-ahead prices from Energy-Charts (Fraunhofer ISE): independent cross-check for ENTSO-E.

Writes
  data/raw/energy_charts/{zone}/{year}.json   raw API response, one per zone and year
  data/prices/energy_charts_da.parquet        one row per (zone, delivery period)

Run: uv run python -m eu_power_desk.energy_charts   (safe to re-run; past years are cached)

The API rate-limits hard (HTTP 429), so requests are spaced ~8 s apart.
Licence: each response carries a `license` field, stored on every row.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pandas as pd

from .common import BERLIN, DATA, Fetcher, berlin_ts, now_utc, setup_logging, write_bytes_atomic, write_parquet

API = "https://api.energy-charts.info/v2/price"
ZONES = ["DE-LU", "FR", "NL", "AT", "PL", "CZ", "HU", "SE3", "SE4", "NO2"]
START = date(2018, 10, 1)  # DE-LU bidding zone start
RAW = DATA / "raw" / "energy_charts"
OUT = DATA / "prices" / "energy_charts_da.parquet"


def fetch(f: Fetcher, today: date, log) -> dict[str, str]:
    status: dict[str, str] = {}
    for zone in ZONES:
        for year in range(START.year, today.year + 1):
            path = RAW / zone / f"{year}.json"
            if path.exists() and year < today.year:
                continue
            a = max(date(year, 1, 1), START)
            b = min(date(year, 12, 31), today + timedelta(days=1))
            r = f.get(API, params={"bzn": zone, "start": a.isoformat(), "end": b.isoformat()}, final=(400, 404))
            if r.status_code != 200:
                status[f"{zone} {year}"] = f"HTTP {r.status_code}: {r.text[:120]}"
                log.warning("%s %d: HTTP %d %s", zone, year, r.status_code, r.text[:120])
                continue
            n = len(r.json().get("data") or [])
            write_bytes_atomic(path, r.content)
            log.info("%s %d: %d rows", zone, year, n)
    return status


def parse_zone(zone: str) -> pd.DataFrame:
    frames = []
    for path in sorted((RAW / zone).glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        data = d.get("data") or []
        if not data:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "event_ts": pd.to_datetime([x["timestamp"] for x in data], utc=True),
                    "price_eur_mwh": pd.to_numeric(
                        pd.Series([x.get("values", {}).get("day_ahead_price") for x in data]), errors="coerce"
                    ),
                    "license": d.get("license"),
                }
            )
        )
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).drop_duplicates("event_ts").sort_values("event_ts").reset_index(drop=True)
    df.insert(0, "zone", zone)
    # Native resolution from the gap to the next row; gaps that are not 15/30/60 min inherit the previous value.
    step = (df["event_ts"].shift(-1) - df["event_ts"]).dt.total_seconds() / 60
    df["resolution_min"] = step.where(step.isin([15, 30, 60])).ffill().bfill().astype("int64")
    return df


def add_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    df["delivery_date"] = df["event_ts"].dt.tz_convert(BERLIN).dt.date
    # Backfill rule: SDAC prices are public no later than gate (12:00 Berlin, D-1) + 1 h.
    avail = {d: berlin_ts(d - timedelta(days=1), 13) for d in df["delivery_date"].unique()}
    df["available_ts"] = pd.to_datetime(df["delivery_date"].map(avail), utc=True)
    df["ingested_ts"] = pd.Timestamp(now_utc())
    df["source"] = "energy_charts_v2"
    return df


def day_count_check(df: pd.DataFrame) -> pd.DataFrame:
    """Rows per zone-day versus the calendar (23/24/25 hours on DST days)."""
    days = df.groupby(["zone", "delivery_date"]).agg(n=("event_ts", "size"), res=("resolution_min", "median"))
    hours = {
        d: (berlin_ts(d, 24) - berlin_ts(d, 0)).total_seconds() / 3600
        for d in days.index.get_level_values("delivery_date").unique()
    }
    days["expected"] = [hours[d] * 60 / r for (_, d), r in zip(days.index, days["res"])]
    return days[days["n"] != days["expected"]]


def main() -> None:
    log = setup_logging("energy_charts")
    f = Fetcher("energy-charts", log, min_interval=8.0, backoff_base=15.0, backoff_cap=180.0)
    today = datetime.now(BERLIN).date()
    status = fetch(f, today, log)
    frames = [parse_zone(z) for z in ZONES]
    df = add_timestamps(pd.concat([x for x in frames if not x.empty], ignore_index=True))
    write_parquet(df, OUT)
    bad = day_count_check(df)
    for zone, g in df.groupby("zone"):
        res = g.groupby("resolution_min")["event_ts"].agg(["min", "max"])
        log.info(
            "REPORT %-5s rows=%7d  %s -> %s  missing prices=%d  wrong-length days=%d  resolution eras=%s",
            zone, len(g), g["delivery_date"].min(), g["delivery_date"].max(),
            int(g["price_eur_mwh"].isna().sum()),
            int((bad.index.get_level_values("zone") == zone).sum()),
            {int(k): f"{v['min']:%Y-%m-%d}..{v['max']:%Y-%m-%d}" for k, v in res.iterrows()},
        )
    for zone in ZONES:
        if zone not in set(df["zone"]):
            log.info("REPORT %-5s no data", zone)
    log.info("REPORT licences: %s", sorted(df["license"].dropna().unique()))
    log.info("REPORT failed requests: %s", status or "none")
    if len(bad):
        log.info("REPORT first wrong-length days:\n%s", bad.head(15).to_string())
    log.info("DONE requests=%d retries=%d statuses=%s", f.n_requests, f.n_retries, dict(f.status_counts))


if __name__ == "__main__":
    main()
