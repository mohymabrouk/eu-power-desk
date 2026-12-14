"""FCR capacity auction (regelleistung.net): tender list and daily results from 2020-07-01.

Writes
  data/raw/fcr/tenders/YYYY-MM.json           raw tender list, one file per delivery month
  data/raw/fcr/results/YYYY/YYYY-MM-DD.xlsx   raw results file, one per delivery day
  data/fcr/fcr_tender.parquet                 one row per tender
  data/fcr/fcr_result.parquet                 one row per (delivery day, tender, 4-h block, country)
  data/fcr/fcr_de_price.parquet               German price per (delivery day, 4-h block), see german_price()

Run: uv run python -m eu_power_desk.fcr   (safe to re-run: existing files are skipped)

Private data: reproducing regelleistung.net content needs the German TSOs' written
permission. Never publish FCR prices.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from datetime import date, datetime, timedelta

import pandas as pd

from .common import BERLIN, DATA, Fetcher, berlin_ts, now_utc, setup_logging, write_bytes_atomic, write_parquet

BASE = "https://www.regelleistung.net/apps/crds/api/v2"
START = date(2020, 7, 1)  # first daily D-1 tender with 4-h blocks
RAW = DATA / "raw" / "fcr"
OUT = DATA / "fcr"
LIST_CAP = 100  # the tender list returns at most 100 items per request

COUNTRY_COL = re.compile(
    r"^(?P<country>[A-Z_]+?)_(?P<field>DEMAND_\[MW\]|SETTLEMENTCAPACITY_PRICE_\[EUR/MW\]"
    r"|DEFICIT\(-\)_SURPLUS\(\+\)_\[MW\])$"
)
FIELD = {
    "DEMAND_[MW]": "demand_mw",
    "SETTLEMENTCAPACITY_PRICE_[EUR/MW]": "settlement_price_eur_mw",
    "DEFICIT(-)_SURPLUS(+)_[MW]": "surplus_mw",
}
CROSSBORDER = "CROSSBORDER_SETTLEMENTCAPACITY_PRICE_[EUR/MW]"
# Files up to delivery day 2022-09-06 use country codes; later files use full names.
COUNTRY_ALIAS = {"AT": "AUSTRIA", "BE": "BELGIUM", "CH": "SWITZERLAND", "DE": "GERMANY", "DK": "DENMARK",
                 "FR": "FRANCE", "NL": "NETHERLANDS", "SI": "SLOVENIA"}
PRODUCT_HOURS = re.compile(r"_(\d{2})_(\d{2})$")


def month_windows(start: date, end: date):
    a = start.replace(day=1)
    while a <= end:
        nxt = (a.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield max(a, start), min(nxt - timedelta(days=1), end)
        a = nxt


def fetch_tenders(f: Fetcher, today: date, log) -> list[dict]:
    records: list[dict] = []
    for a, b in month_windows(START, today + timedelta(days=2)):
        path = RAW / "tenders" / f"{a:%Y-%m}.json"
        recent = b >= today - timedelta(days=7)
        if path.exists() and not recent:
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            r = f.get(f"{BASE}/tenders", params={"from": a.isoformat(), "to": b.isoformat(), "productTypes": "FCR"})
            data = r.json()
            write_bytes_atomic(path, r.content)
        if len(data) >= LIST_CAP:
            raise RuntimeError(f"tender list for {a:%Y-%m} hit the {LIST_CAP}-item cap; use smaller windows")
        records.extend(data)
    log.info("tender list: %d records", len(records))
    return records


def tenders_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records).drop_duplicates("tenderId")
    df = df[df["productType"] == "FCR"]
    out = pd.DataFrame(
        {
            "tender_id": df["tenderId"],
            "delivery_date": pd.to_datetime(df["periodFrom"]).dt.date,
            "period_to": pd.to_datetime(df["periodTo"]).dt.date,
            "tender_type": df["tenderType"],
            "market_design": df["marketDesign"],
            "iteration_number": df["iterationNumber"],
            "is_cancelled": df["isCancelled"].astype(bool),
            "price_unit": df["priceUnit"],
            "gate_open_ts_api": pd.to_datetime(df["gateOpenTime"], utc=True),
            "gate_closure_ts_api": pd.to_datetime(df["gateClosureTime"], utc=True),
            "allocation_deadline_ts_api": pd.to_datetime(df["allocationDeadline"], utc=True),
        }
    )
    out = out[out["delivery_date"] >= START].sort_values(["delivery_date", "tender_id"]).reset_index(drop=True)
    # Published rule: gate 08:00 Europe/Berlin on D-1; results due 30 min later.
    out["gate_closure_ts_rule"] = pd.to_datetime(
        [berlin_ts(d - timedelta(days=1), 8) for d in out["delivery_date"]], utc=True
    )
    out["allocation_deadline_ts_rule"] = out["gate_closure_ts_rule"] + pd.Timedelta(minutes=30)
    out["gate_api_matches_rule"] = out["gate_closure_ts_api"] == out["gate_closure_ts_rule"]
    return out


def download_results(f: Fetcher, tenders: pd.DataFrame, log) -> list[date]:
    daily = tenders[(tenders["tender_type"] == "DAILY") & ~tenders["is_cancelled"]]
    now = now_utc()
    due = sorted(
        d for d, deadline in zip(daily["delivery_date"], daily["allocation_deadline_ts_rule"])
        if deadline + pd.Timedelta(minutes=15) < now
    )
    todo = [d for d in due if not (RAW / "results" / f"{d:%Y}" / f"{d}.xlsx").exists()]
    log.info("results: %d delivery days due, %d already on disk, %d to download", len(due), len(due) - len(todo), len(todo))
    failed: list[date] = []
    t0 = time.monotonic()
    for i, d in enumerate(todo, 1):
        r = f.get(
            f"{BASE}/tenders/results/aggregated",
            params={"productType": "FCR", "market": "CAPACITY", "exportFormat": "xlsx", "deliveryDate": d.isoformat()},
        )
        if not r.content.startswith(b"PK"):  # xlsx files are zip archives
            log.warning("results %s: not an xlsx (%d bytes: %r)", d, len(r.content), r.content[:80])
            failed.append(d)
            continue
        write_bytes_atomic(RAW / "results" / f"{d:%Y}" / f"{d}.xlsx", r.content)
        if i % 100 == 0 or i == len(todo):
            rate = i / (time.monotonic() - t0)
            log.info("results: %d/%d downloaded, ~%.0f min left", i, len(todo), (len(todo) - i) / rate / 60)
    return failed


def parse_results_file(path, delivery_date: date) -> list[dict]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "Workbook contains no default style"
        df = pd.read_excel(path, sheet_name=0)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    countries: dict[str, dict[str, str]] = {}
    for col in df.columns:
        m = COUNTRY_COL.match(str(col))
        if m and m["country"] != "CROSSBORDER":
            country = COUNTRY_ALIAS.get(m["country"], m["country"])
            countries.setdefault(country, {})[FIELD[m["field"]]] = col
    rows = []
    for _, rec in df.iterrows():
        product = str(rec.get("PRODUCTNAME"))
        hours = PRODUCT_HOURS.search(product)
        start = berlin_ts(delivery_date, int(hours[1])) if hours else None
        end = berlin_ts(delivery_date, int(hours[2])) if hours else None
        file_date = pd.to_datetime(rec.get("DATE_FROM"), errors="coerce")
        for country, cols in countries.items():
            rows.append(
                {
                    "delivery_date": delivery_date,
                    "file_date_from": file_date.date() if pd.notna(file_date) else None,
                    "tender_number": rec.get("TENDER_NUMBER"),
                    "product_name": product,
                    "block_start_ts": start,
                    "block_end_ts": end,
                    "country": country,
                    "demand_mw": rec.get(cols.get("demand_mw")) if "demand_mw" in cols else None,
                    "settlement_price_eur_mw": rec.get(cols["settlement_price_eur_mw"])
                    if "settlement_price_eur_mw" in cols else None,
                    "surplus_mw": rec.get(cols.get("surplus_mw")) if "surplus_mw" in cols else None,
                    "crossborder_price_eur_mw": rec.get(CROSSBORDER),
                    "source_sha256": sha,
                }
            )
    return rows


def parse_all(tenders: pd.DataFrame, log) -> pd.DataFrame:
    files = sorted((RAW / "results").glob("*/*.xlsx"))
    rows: list[dict] = []
    for path in files:
        rows.extend(parse_results_file(path, date.fromisoformat(path.stem)))
    df = pd.DataFrame(rows)
    for col in ("demand_mw", "settlement_price_eur_mw", "surplus_mw", "crossborder_price_eur_mw"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["block_start_ts"] = pd.to_datetime(df["block_start_ts"], utc=True)
    df["block_end_ts"] = pd.to_datetime(df["block_end_ts"], utc=True)
    # Conservative availability: the later of the API's allocation deadline and the rule (08:30 Berlin D-1).
    avail = (
        tenders.assign(available_ts=tenders[["allocation_deadline_ts_api", "allocation_deadline_ts_rule"]].max(axis=1))
        .groupby("delivery_date")["available_ts"].max()
    )
    df["available_ts"] = df["delivery_date"].map(avail)
    df["ingested_ts"] = pd.Timestamp(now_utc())
    log.info("parsed %d files into %d rows", len(files), len(df))
    return df


def german_price(results: pd.DataFrame) -> pd.DataFrame:
    """German FCR price per (delivery day, 4-h block): the first auction (tender 1), or the second
    auction when tender 1 has no German price (only 2021-10-03, when no first auction ran)."""
    de = results[(results["country"] == "GERMANY") & results["settlement_price_eur_mw"].notna()]
    de = de.sort_values(["delivery_date", "block_start_ts", "tender_number"])
    return de.drop_duplicates(["delivery_date", "block_start_ts"]).reset_index(drop=True)


def report(tenders: pd.DataFrame, results: pd.DataFrame, failed: list[date], log) -> None:
    de = german_price(results)
    blocks = de.groupby("delivery_date").size()
    log.info("REPORT German price table: %d rows; days priced from the second auction: %s", len(de),
             sorted(str(d) for d in de.loc[de["tender_number"] != 1, "delivery_date"].unique()))
    days = set(pd.date_range(results["delivery_date"].min(), results["delivery_date"].max()).date)
    log.info("REPORT days with no German price: %s", sorted(str(d) for d in days - set(de["delivery_date"])))
    high = de[de["settlement_price_eur_mw"] > 1000]
    log.info("REPORT German prices above 1000 EUR/MW: %s",
             {str(d): float(p) for d, p in high.groupby("delivery_date")["settlement_price_eur_mw"].max().items()})
    log.info("REPORT tenders: %d, delivery days %s -> %s", len(tenders), tenders["delivery_date"].min(), tenders["delivery_date"].max())
    log.info("REPORT results: %d days on disk, %s -> %s", results["delivery_date"].nunique(),
             results["delivery_date"].min(), results["delivery_date"].max())
    log.info("REPORT download failures: %d %s", len(failed), [str(d) for d in failed[:10]])
    log.info("REPORT days without exactly 6 German blocks: %d %s", int((blocks != 6).sum()),
             [str(d) for d in blocks[blocks != 6].index[:10]])
    log.info("REPORT German price missing: %d rows; range %.2f .. %.2f EUR/MW",
             int(de["settlement_price_eur_mw"].isna().sum()), de["settlement_price_eur_mw"].min(), de["settlement_price_eur_mw"].max())
    mism = (results["file_date_from"].notna() & (results["file_date_from"] != results["delivery_date"])).sum()
    log.info("REPORT rows whose file DATE_FROM differs from the requested day: %d", int(mism))
    log.info("REPORT countries seen: %s", sorted(results["country"].unique()))
    by_year = tenders.groupby(pd.to_datetime(tenders["delivery_date"]).dt.year)["gate_api_matches_rule"].mean()
    log.info("REPORT share of tenders where API gate time == 08:00 Berlin rule, by year: %s",
             {int(k): round(float(v), 3) for k, v in by_year.items()})
    # DST days: block lengths must add up to the day length (23 h or 25 h).
    dst = de.assign(h=(de["block_end_ts"] - de["block_start_ts"]).dt.total_seconds() / 3600)
    day_h = dst.groupby("delivery_date")["h"].sum()
    log.info("REPORT days whose German blocks do not sum to 24 h (expected only on DST days): %s",
             {str(d): float(h) for d, h in day_h[day_h != 24].items()})


def main() -> None:
    log = setup_logging("fcr")
    f = Fetcher("regelleistung", log, min_interval=1.0)
    today = datetime.now(BERLIN).date()
    tenders = tenders_frame(fetch_tenders(f, today, log))
    write_parquet(tenders, OUT / "fcr_tender.parquet")
    failed = download_results(f, tenders, log)
    results = parse_all(tenders, log)
    write_parquet(results, OUT / "fcr_result.parquet")
    write_parquet(german_price(results), OUT / "fcr_de_price.parquet")
    report(tenders, results, failed, log)
    log.info("DONE requests=%d retries=%d statuses=%s", f.n_requests, f.n_retries, dict(f.status_counts))


if __name__ == "__main__":
    main()
