"""ENTSO-E Transparency: day-ahead prices (A44) and day-ahead load forecasts (A65) for 10 zones.

Writes
  data/raw/entsoe/{price,load}/{zone}/{year}.xml.gz   raw API responses (gzip), one per zone and year
  data/entsoe/da_price_all.parquet                 every price series returned, one row per point
  data/entsoe/da_price.parquet                     SDAC day-ahead price only (see select_sdac)
  data/entsoe/load_fc.parquet                      day-ahead load forecasts, one row per point

Run: uv run python -m eu_power_desk.entsoe   (safe to re-run; past years are cached)

Licence: day-ahead prices are not on ENTSO-E's free re-use list, so they are private.
Load forecasts are on the list (CC BY 4.0).
"""

from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .common import BERLIN, DATA, Fetcher, berlin_ts, env, now_utc, setup_logging, write_bytes_atomic, write_parquet

API = "https://web-api.tp.entsoe.eu/api"
START = date(2018, 10, 1)  # DE-LU bidding zone start
RAW = DATA / "raw" / "entsoe"
OUT = DATA / "entsoe"
ZONES = {
    "DE-LU": "10Y1001A1001A82H",
    "FR": "10YFR-RTE------C",
    "NL": "10YNL----------L",
    "AT": "10YAT-APG------L",
    "PL": "10YPL-AREA-----S",
    "CZ": "10YCZ-CEPS-----N",
    "HU": "10YHU-MAVIR----U",
    "SE3": "10Y1001A1001A46L",
    "SE4": "10Y1001A1001A47J",
    "NO2": "10YNO-2--------T",
}
REQUEST = {
    "price": lambda eic: {"documentType": "A44", "in_Domain": eic, "out_Domain": eic},
    "load": lambda eic: {"documentType": "A65", "processType": "A01", "outBiddingZone_Domain": eic},
}
VALUE_TAG = {"price": "price.amount", "load": "quantity"}
RES_MIN = {"PT15M": 15, "PT30M": 30, "PT60M": 60}


def _tag(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1]


def _leaves(el: ET.Element) -> dict[str, str]:
    return {_tag(c): (c.text or "").strip() for c in el if len(c) == 0}


def _reason(xml_text: str) -> str:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return xml_text[:200]
    return " | ".join((e.text or "").strip() for e in root.iter() if _tag(e) == "text") or xml_text[:200]


def year_windows(today: date):
    last = today + timedelta(days=1)  # tomorrow's prices are public after ~13:00 Berlin
    for y in range(START.year, last.year + 1):
        yield y, max(date(y, 1, 1), START), min(date(y + 1, 1, 1), last + timedelta(days=1))


def fetch(f: Fetcher, kind: str, today: date, log) -> dict[str, str]:
    token = env("ENTSOE_API_KEY")
    problems: dict[str, str] = {}
    for zone, eic in ZONES.items():
        for y, a, b in year_windows(today):
            path = RAW / kind / zone / f"{y}.xml.gz"
            if path.exists() and b <= today - timedelta(days=7):
                continue
            params = {
                "securityToken": token,
                **REQUEST[kind](eic),
                "periodStart": berlin_ts(a, 0).strftime("%Y%m%d%H%M"),
                "periodEnd": berlin_ts(b, 0).strftime("%Y%m%d%H%M"),
            }
            r = f.get(API, params=params, final=(400,))
            if "Acknowledgement_MarketDocument" in r.text[:500]:
                problems[f"{kind} {zone} {y}"] = _reason(r.text)
                log.warning("%s %s %d: no data (HTTP %d): %s", kind, zone, y, r.status_code, _reason(r.text))
                continue
            write_bytes_atomic(path, gzip.compress(r.content))
            log.info("%s %s %d: %d series", kind, zone, y, r.text.count("TimeSeries>") // 2)
    return problems


def parse_file(path: Path, value_tag: str) -> pd.DataFrame:
    with (gzip.open(path) if path.suffix == ".gz" else open(path, "rb")) as fh:
        root = ET.parse(fh).getroot()
    doc = _leaves(root)
    frames = []
    for ts in (e for e in root.iter() if _tag(e) == "TimeSeries"):
        meta = _leaves(ts)
        curve = meta.get("curveType", "")
        for period in (p for p in ts if _tag(p) == "Period"):
            start = end = None
            res = 0
            points: dict[int, float] = {}
            for c in period:
                t = _tag(c)
                if t == "timeInterval":
                    iv = _leaves(c)
                    start, end = pd.Timestamp(iv["start"]), pd.Timestamp(iv["end"])
                elif t == "resolution":
                    res = RES_MIN[(c.text or "").strip()]
                elif t == "Point":
                    p = _leaves(c)
                    points[int(p["position"])] = float(p[value_tag])
            n = int((end - start) / pd.Timedelta(minutes=res))
            pos = pd.RangeIndex(1, n + 1)
            values = pd.Series(points, dtype="float64").reindex(pos)
            missing = values.isna().to_numpy()
            if curve == "A03":  # repeated values are omitted: carry the last one forward
                values = values.ffill()
            frames.append(
                pd.DataFrame(
                    {
                        "event_ts": start + (pos - 1) * pd.Timedelta(minutes=res),
                        "resolution_min": res,
                        "value": values.to_numpy(),
                        "a03_filled": missing & (curve == "A03"),
                        "curve_type": curve,
                        "classification_seq": meta.get("classificationSequence_AttributeInstanceComponent.position", ""),
                        "contract_type": meta.get("contract_MarketAgreement.type", ""),
                        "business_type": meta.get("businessType", ""),
                        "currency": meta.get("currency_Unit.name", ""),
                        "doc_mrid": doc.get("mRID", ""),
                        "revision_number": int(doc.get("revisionNumber") or 0),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def latest_revision(df: pd.DataFrame) -> pd.DataFrame:
    """One row per series and period (the highest revision), with the Berlin delivery date."""
    key = ["zone", "classification_seq", "contract_type", "resolution_min", "event_ts"]
    df = df.sort_values(key + ["revision_number"]).drop_duplicates(key, keep="last").reset_index(drop=True)
    df["delivery_date"] = df["event_ts"].dt.tz_convert(BERLIN).dt.date
    return df


def build(kind: str) -> pd.DataFrame:
    frames = []
    for zone, eic in ZONES.items():
        for path in sorted((RAW / kind / zone).glob("*.xml.gz")):
            df = parse_file(path, VALUE_TAG[kind])
            if not df.empty:
                frames.append(df.assign(zone=zone, eic=eic))
    df = latest_revision(pd.concat(frames, ignore_index=True))
    now = pd.Timestamp(now_utc())
    df["ingested_ts"] = now
    if kind == "price":
        df = df.rename(columns={"value": "price_eur_mwh"})
        # Backfill rule: SDAC prices are public no later than gate (12:00 Berlin, D-1) + 1 h.
        avail = {d: berlin_ts(d - timedelta(days=1), 13) for d in df["delivery_date"].unique()}
        df["available_ts"] = pd.to_datetime(df["delivery_date"].map(avail), utc=True)
    else:
        df = df.rename(columns={"value": "load_mw"})
        # The API serves the latest revision, so the true publication time is unknown.
        # available_ts = when we fetched it; the regulatory deadline (gate - 2 h) is kept separately.
        df["available_ts"] = now
        rule = {d: berlin_ts(d - timedelta(days=1), 10) for d in df["delivery_date"].unique()}
        df["available_ts_rule"] = pd.to_datetime(df["delivery_date"].map(rule), utc=True)
        df["pit_quality"] = "revised_backfill"
    first = ["zone", "eic", "delivery_date", "event_ts", "resolution_min"]
    return df[first + [c for c in df.columns if c not in first]]


SDAC_15MIN = date(2025, 10, 1)  # first delivery day of 15-min SDAC
# SDAC harmonised clearing-price limits by first delivery day (HMMCP methodology, CACM Art. 41; current text:
# ACER Decision 02/2026 of 2026-02-04, Annex I: reference +4000 / -500, max +500 EUR/MWh or min -100 EUR/MWh when
# 70 % of the limit is crossed in 2+ MTUs on 2+ days within 30 days, applied after a 28-day transition).
# +4000 from trading day 2022-05-10 (SDAC note 2022-04-11, after FR 2,987.78 on 2022-04-04);
# -600 from delivery day 2026-05-29 (SDAC note 2026-05-07, after 2026-04-26 and 2026-05-01). No later change found
# as of 2026-12-14. Pre-coupling local auctions (e.g. HU before 2021-06) are assumed to have used the same limits.
PRICE_MAX = {date(2018, 10, 1): 3000.0, date(2022, 5, 11): 4000.0}
PRICE_MIN = {date(2018, 10, 1): -500.0, date(2026, 5, 29): -600.0}


def price_limits(d: date) -> tuple[float, float]:
    """(minimum, maximum) SDAC clearing price in EUR/MWh for delivery day d."""
    lo = [v for start, v in sorted(PRICE_MIN.items()) if start <= d][-1]
    hi = [v for start, v in sorted(PRICE_MAX.items()) if start <= d][-1]
    return lo, hi
# (classificationSequence, contract type) of the SDAC series, checked against Energy-Charts on 2026-12-14:
# DE-LU and AT publish it as seq 1; every other zone publishes one unnumbered series.
SDAC = {("", "A01"), ("1", "A01")}
# Known non-SDAC series: seq 2 in DE-LU/AT (a separate 15-min auction, never matches Energy-Charts)
# and contract A07 (intraday auctions, CZ from 2026-12-02).
NOT_SDAC = {("2", "A01")}


def select_sdac(df: pd.DataFrame, log, start: date = START) -> pd.DataFrame:
    """One SDAC price per (zone, event_ts) in EUR, hourly before 2025-10-01 and 15-min after.

    Fails on series combinations it does not know, and on any day whose length is wrong.
    `start` is the first day of the requested window (for the missing-days report).
    """
    combos = set(zip(df["classification_seq"], df["contract_type"]))
    unknown = {c for c in combos if c not in SDAC | NOT_SDAC and c[1] != "A07"}
    if unknown:
        raise RuntimeError(f"unknown ENTSO-E price series (seq, contract): {sorted(unknown)}")
    df = df[[c in SDAC for c in zip(df["classification_seq"], df["contract_type"])]]

    non_eur = df["currency"] != "EUR"  # PL was published in PLN until delivery day 2019-11-19
    log.info("REPORT SDAC: dropped non-EUR rows: %s",
             df[non_eur].groupby(["zone", "currency"])["delivery_date"].agg(["min", "max", "nunique"]).to_dict("index")
             or "none")
    df = df[~non_eur]

    # Before 15-min SDAC, some zones published hourly prices as 4 equal quarter-hours: collapse them.
    pre = (df["delivery_date"] < SDAC_15MIN) & (df["resolution_min"] == 15)
    q = df[pre].assign(hour=df.loc[pre, "event_ts"].dt.floor("h"))
    spread = q.groupby(["zone", "hour"])["price_eur_mwh"].agg(lambda s: s.max() - s.min())
    if (spread > 1e-6).any():
        raise RuntimeError(f"15-min prices before {SDAC_15MIN} differ within an hour: {spread[spread > 1e-6].head()}")
    hourly = q[q["event_ts"] == q["hour"]].drop(columns="hour").assign(resolution_min=60, collapsed=True)
    df = pd.concat([df[~pre].assign(collapsed=False), hourly], ignore_index=True)
    dup = df.groupby(["zone", "event_ts"])["price_eur_mwh"].agg(["nunique", "size"])
    if (dup["nunique"] > 1).any():
        raise RuntimeError(f"two SDAC prices for the same period: {dup[dup['nunique'] > 1].head()}")
    df = df.sort_values(["zone", "event_ts", "collapsed"]).drop_duplicates(["zone", "event_ts"]).reset_index(drop=True)

    counts = day_counts(df)
    bad = counts[counts["n"] != counts["expected"]]
    if len(bad):
        raise RuntimeError(f"SDAC days with the wrong number of rows:\n{bad.head(10)}")
    log.info("REPORT SDAC: collapsed %d quarter-hour rows to hourly; %d rows kept", int(pre.sum()), len(df))
    for zone, g in df.groupby("zone"):
        cal = pd.date_range(start, g["delivery_date"].max(), freq="D").date
        gaps = sorted(str(d) for d in set(cal) - set(g["delivery_date"]))
        log.info("REPORT SDAC %-5s %s -> %s  days=%d  missing=%d %s", zone, g["delivery_date"].min(),
                 g["delivery_date"].max(), g["delivery_date"].nunique(), len(gaps), gaps[:5])
    return df.drop(columns="collapsed")


def day_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Rows per (zone, series, delivery day) against the calendar (23/24/25 h on DST days)."""
    g = df.groupby(["zone", "classification_seq", "contract_type", "resolution_min", "delivery_date"]).size()
    g = g.rename("n").reset_index()
    hours = {d: (berlin_ts(d, 24) - berlin_ts(d, 0)).total_seconds() / 3600 for d in g["delivery_date"].unique()}
    g["expected"] = g["delivery_date"].map(hours) * 60 / g["resolution_min"]
    return g


def report(kind: str, df: pd.DataFrame, problems: dict[str, str], log) -> None:
    value = "price_eur_mwh" if kind == "price" else "load_mw"
    counts = day_counts(df)
    bad = counts[counts["n"] != counts["expected"]]
    log.info("REPORT %s: %d rows, %d zones", kind, len(df), df["zone"].nunique())
    for zone, g in df.groupby("zone"):
        series = (
            g.groupby(["classification_seq", "resolution_min", "contract_type", "curve_type"])["delivery_date"]
            .agg(["min", "max", "nunique"])
        )
        cal = pd.date_range(START, g["delivery_date"].max(), freq="D").date
        missing_days = sorted(set(cal) - set(g["delivery_date"]))
        log.info(
            "REPORT %s %-5s %s -> %s  missing days=%d %s  wrong-length series-days=%d  NaN=%d  A03 filled=%d  range %.1f .. %.1f",
            kind, zone, g["delivery_date"].min(), g["delivery_date"].max(), len(missing_days),
            [str(d) for d in missing_days[:5]], int((bad["zone"] == zone).sum()), int(g[value].isna().sum()),
            int(g["a03_filled"].sum()), g[value].min(), g[value].max(),
        )
        for (seq, res, contract, curve), row in series.iterrows():
            log.info("REPORT     series seq=%-2s res=%-2d contract=%s curve=%s  %s -> %s  (%d days)",
                     seq or "-", res, contract or "-", curve, row["min"], row["max"], row["nunique"])
    if kind == "price":
        limits = df["delivery_date"].map({d: price_limits(d) for d in df["delivery_date"].unique()})
        lo, hi = limits.str[0], limits.str[1]
        out = df[(df[value] < lo) | (df[value] > hi)]
        log.info("REPORT price rows outside the SDAC clearing-price limits of their day: %d", len(out))
    if len(bad):
        log.info("REPORT first wrong-length series-days:\n%s", bad.head(15).to_string(index=False))
    log.info("REPORT %s requests without data: %s", kind, problems or "none")


def main() -> None:
    log = setup_logging("entsoe")
    f = Fetcher("entsoe", log, min_interval=0.25, backoff_base=5.0, timeout=180.0)
    today = datetime.now(BERLIN).date()
    for kind, name in (("price", "da_price_all"), ("load", "load_fc")):
        problems = fetch(f, kind, today, log)
        df = build(kind)
        write_parquet(df, OUT / f"{name}.parquet")
        report(kind, df, problems, log)
        if kind == "price":
            write_parquet(select_sdac(df, log), OUT / "da_price.parquet")
    log.info("DONE requests=%d retries=%d statuses=%s", f.n_requests, f.n_retries, dict(f.status_counts))


if __name__ == "__main__":
    main()
