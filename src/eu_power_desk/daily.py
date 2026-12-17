"""Daily live jobs: log live data with the time we first saw it, issue stamped baseline forecasts, score them.

Jobs and their times (Berlin wall clock, systemd timers in deploy/systemd/; D = tomorrow, the delivery day):
  fcr       08:47, 10:47   regelleistung results (fcr.main, incremental); alert unless D's 6 German blocks are in
  forecast  14:22, 15:22 (first tries, for the day after tomorrow, once its D-1 prices are out) and
            09:47, 10:17, 10:47 (retries, for tomorrow): A0, A0_EPF and A3_NOCOV (Chronos-2 zero-shot, price
                           only) for the first day whose 11:30 decision is ahead, from prices known before that
                           decision, written to data/live/forecasts/D/, stamped (RFC 3161 + OTS); skipped once
                           an on-time stamp covers every zone
  load      10:17, 11:07   ENTSO-E A65 load forecasts for D (due 10:00; must be seen before 11:30 to count)
  prices    13:17 .. 15:02 every 15 min: ENTSO-E A44 prices for yesterday .. D; does nothing once D is in for
                           every zone; alert from 14:00 while D is incomplete
  score     15:32          CRPS of every on-time forecast whose prices are complete; OTS upgrades; heartbeat
                           (on-time record, latest token, CRPS, and what the store holds for D)
The timers serialise the jobs with one lock file, so two jobs never write the live store at once.

Weather forecast, next to the one above and independent of it (live_weather.py; own lock, own decision log):
  fit-wx       08:07           fetch the ECMWF runs still missing, train the month's A2_WX models if there are none yet
  forecast-wx  08:40 .. 11:20  every 10 min: A2_WX and its recalibrated version A2_WX_CAL for D, as soon as the 00z
                               run of D-1 is complete in the bucket; does nothing once D is issued on time. No run, no
                               weather forecast: the 14:22 forecast stands
  seed-wx      once, by hand   A2_WX's earlier out-of-sample forecasts, which the recalibration learns from
  forecast-c3  08:43 .. 11:23  every 10 min: A4_WX (Chronos-3 with weather, the headline model) for D from the same run,
                               after forecast-wx (same lock), with its own file, stamp and log (decision_log_c3.csv)
These jobs only read the live store; they write forecast_wx_*.csv / forecast_c3_*.csv files and their decision logs.

Battery bids for DE-LU, simulated, two strategies side by side (live_battery.py: fallbacks, files; own lock, own log):
  bid-fcr      05:17, 05:47, 06:17, 06:47   FCR MW for D from the 14:22 forecast, decision 07:30 on D-1
  bid-da       08:55 .. 11:25  every 10 min: day-ahead orders for D, decision 11:30. Waits for the weather forecast until
                               10:50, then takes the 14:22 one; at 11:25 a strategy still without a bid does not trade
  seed-bids    once, by hand   past forecasts, which the price scenarios of the stochastic strategy need
Both do nothing once each strategy has an on-time bid. They only read the live store; they write bids/D/*.json and
decision_log_bids.csv. The score job settles the bids (battery_pnl.csv) and adds their line to the heartbeat.

Point-in-time: live rows get available_ts = the time this machine first saw the value (pit_quality live_logged),
so a value fetched late is honestly late. Each fetch keeps its raw response under data/raw/entsoe_live/.
A forecast counts only with a verified RFC 3161 token dated before 11:30 on D-1 (decision_log.csv).
Forecast files hold ENTSO-E-derived values: they stay private; only hashes, tokens and scores may be published.

Alerts and the daily heartbeat go to Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID in .env), redacted.
A heartbeat that reached Telegram is recorded in data/logs/last_heartbeat.txt; on the server, deploy/alert.sh
alerts at 16:00 if it is missing and whenever a job's unit fails (even before Python starts).
Run: uv run python -m eu_power_desk.daily JOB [--day YYYY-MM-DD]
(forecast, fit-wx, seed-wx and seed-bids default to the first day whose 11:30 decision is still ahead; the others to
tomorrow)
"""

from __future__ import annotations

import argparse
import gzip
import json
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from . import a0, a3, entsoe, fcr, scoring, stamp
from .calendars import day_hours
from .common import (BERLIN, DATA, USER_AGENT, Fetcher, berlin_ts, env, now_utc, redact, setup_logging,
                     write_bytes_atomic, write_parquet)
from .features import LeakageError, decision_ts, target_index
from .scoring import QCOLS

LIVE = DATA / "live"
RAW_LIVE = DATA / "raw" / "entsoe_live"
BACKFILL_PRICES = DATA / "entsoe" / "da_price.parquet"
FCR_DE = DATA / "fcr" / "fcr_de_price.parquet"
HEARTBEAT_MARK = DATA / "logs" / "last_heartbeat.txt"
PRICE_COLS = ["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh", "available_ts"]
LIVE_MODELS = {m: a0.MODELS[m] for m in a0.REFERENCES}  # the two reported floors
CHRONOS = "A3_NOCOV"  # Chronos-2 zero-shot, price only: the variant that won on validation (no training, so no refits)
ALL_MODELS = [*LIVE_MODELS, CHRONOS]
MIN_MARGIN_S = 900  # alert when the first token is less than 15 min before the decision
PRICE_ALERT_FROM = (14, 0)  # Berlin; before this, missing prices for D are normal
FCR_BLOCKS = 6
HISTORY_DAYS = 70  # A0 needs D-7 plus 28 days of errors at lag 7 (35 days); the rest is slack
CHRONOS_DAYS = a3.CONTEXT // 96 + 2  # Chronos-2's context: 8192 quarter-hours = 85.3 days
WX_MODEL = "A2_WX"  # + "_CAL" recalibrated: the weather forecast (live_weather.py)
C3_MODEL, C3_LOG = "A4_WX", "decision_log_c3.csv"  # Chronos-3 with weather, the headline model
WX_ALERT_FROM = (11, 0)  # Berlin; before this, an ECMWF run that is not complete yet is normal
BID_LOG = "decision_log_bids.csv"
_pipeline = None


def chronos_pipeline():
    """Chronos-2, loaded once per process (pinned weights from the Hugging Face cache)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = a3.load_pipeline()
    return _pipeline


def berlin_now() -> datetime:
    return now_utc().astimezone(BERLIN)


def tomorrow() -> date:
    return berlin_now().date() + timedelta(days=1)


def next_forecast_day() -> date:
    """The first delivery day whose decision is still ahead: tomorrow until 11:30, then the day after."""
    d = tomorrow()
    return d if now_utc() < decision_ts(d) else d + timedelta(days=1)


# ---------------------------------------------------------------- Telegram

def notify(text: str, log) -> bool:
    """Send one Telegram message; never raises (a failed alert must not break a job)."""
    try:
        token, chat = env("TELEGRAM_BOT_TOKEN"), env("TELEGRAM_CHAT_ID")
    except RuntimeError:
        log.warning("Telegram not configured; message was: %s", text)
        return False
    try:
        r = httpx.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=20,
                       data={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": "true"},
                       headers={"User-Agent": USER_AGENT})
        if r.status_code == 200:
            log.info("Telegram: sent")
            return True
        log.warning("Telegram HTTP %d: %s", r.status_code, redact(r.text[:200]))
    except Exception as e:
        log.warning("Telegram: %s", redact(f"{type(e).__name__}: {e}"))
    return False


# ---------------------------------------------------------------- live store

def fetch_entsoe(kind: str, first: date, last: date, log) -> tuple[pd.DataFrame, dict[str, str]]:
    """ENTSO-E rows for Berlin days first..last, all zones; raw responses kept. Returns (rows, problems).

    available_ts = when that zone's response had fully arrived (the API can take minutes around 13:00)."""
    f = Fetcher("entsoe-live", log, min_interval=0.25, max_tries=5, backoff_base=5.0, timeout=60.0)
    token = env("ENTSOE_API_KEY")
    frames, problems = [], {}
    for zone, eic in entsoe.ZONES.items():
        params = {"securityToken": token, **entsoe.REQUEST[kind](eic),
                  "periodStart": berlin_ts(first, 0).strftime("%Y%m%d%H%M"),
                  "periodEnd": berlin_ts(last + timedelta(days=1), 0).strftime("%Y%m%d%H%M")}
        r = f.get(entsoe.API, params=params, final=(400,))
        seen = pd.Timestamp(now_utc())
        if "Acknowledgement_MarketDocument" in r.text[:500]:
            problems[zone] = entsoe._reason(r.text)[:200]
            continue
        path = RAW_LIVE / kind / zone / f"{seen:%Y%m%dT%H%M%S%fZ}.xml.gz"
        write_bytes_atomic(path, gzip.compress(r.content))
        df = entsoe.parse_file(path, entsoe.VALUE_TAG[kind])
        if not df.empty:
            frames.append(df.assign(zone=zone, eic=eic, available_ts=seen, ingested_ts=seen))
    if not frames:
        return pd.DataFrame(), problems
    return entsoe.latest_revision(pd.concat(frames, ignore_index=True)), problems


def append_new(path: Path, new: pd.DataFrame, key: list[str], value: str) -> pd.DataFrame:
    """Append-only store: add the rows of `new` whose value differs from the latest stored one for their key.

    Unchanged values keep their first-seen available_ts. Returns the rows added."""
    new = new.dropna(subset=[value])
    if path.exists():
        old = pd.read_parquet(path)
        latest = old.sort_values("available_ts").drop_duplicates(key, keep="last")[key + [value]]
        m = new.merge(latest, on=key, how="left", suffixes=("", "_stored"), validate="many_to_one")
        added = new[(m[f"{value}_stored"].isna() | (m[f"{value}_stored"] != m[value])).to_numpy()]
        if len(added):
            write_parquet(pd.concat([old, added], ignore_index=True), path)
    else:
        added = new
        write_parquet(new, path)
    return added


def asof_prices(cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """SDAC prices from the backfill and the live store, latest value known strictly before `cutoff`."""
    frames = [pd.read_parquet(p, columns=PRICE_COLS) for p in (BACKFILL_PRICES, LIVE / "price.parquet") if p.exists()]
    df = pd.concat(frames, ignore_index=True)
    if cutoff is not None:
        df = df[df["available_ts"] < cutoff]
    return df.sort_values("available_ts").drop_duplicates(["zone", "event_ts"], keep="last").reset_index(drop=True)


def expected_rows(d: date, resolution_min: int) -> int:
    return int(day_hours(d) * 60 / resolution_min)


def count_on(path: Path, d: date, column: str = "zone") -> int:
    """Distinct values of `column` stored in `path` for delivery day d (0 if the file doesn't exist yet)."""
    if not path.exists():
        return 0
    df = pd.read_parquet(path, columns=["delivery_date", column])
    return df.loc[df["delivery_date"] == d, column].nunique()


# ---------------------------------------------------------------- jobs (each returns its alert lines)

def prices_job(log) -> list[str]:
    today = berlin_now().date()
    d = today + timedelta(days=1)
    if count_on(LIVE / "price.parquet", d) == len(entsoe.ZONES):  # the timer retries every 15 min until then
        log.info("prices: %s already in for every zone, nothing to do", d)
        return []
    raw, problems = fetch_entsoe("price", today - timedelta(days=1), d, log)
    if raw.empty:
        return [f"prices: ENTSO-E returned nothing ({problems})"]
    df = entsoe.select_sdac(raw.rename(columns={"value": "price_eur_mwh"}), log, start=today - timedelta(days=1))
    df = df[PRICE_COLS + ["ingested_ts"]].assign(pit_quality="live_logged")
    added = append_new(LIVE / "price.parquet", df, ["zone", "event_ts"], "price_eur_mwh")
    have = set(df.loc[df["delivery_date"] == d, "zone"])
    missing = sorted(set(entsoe.ZONES) - have)
    log.info("REPORT prices: %d rows fetched, %d new or revised; %s complete for %d/10 zones; no data: %s",
             len(df), len(added), d, len(have), problems or "none")
    if missing and (berlin_now().hour, berlin_now().minute) >= PRICE_ALERT_FROM:
        return [f"prices: {d} still missing for {', '.join(missing)}"]
    return []


def load_job(d: date, log) -> list[str]:
    raw, problems = fetch_entsoe("load", d, d, log)
    if raw.empty:
        return [f"load: no load forecasts for {d} ({problems})"]
    df = raw[raw["delivery_date"] == d].rename(columns={"value": "load_mw"})
    df = df.assign(available_ts_rule=pd.Timestamp(berlin_ts(d - timedelta(days=1), 10)), pit_quality="live_logged")
    df = df[["zone", "delivery_date", "event_ts", "resolution_min", "load_mw", "available_ts", "available_ts_rule",
             "ingested_ts", "pit_quality"]]
    added = append_new(LIVE / "load.parquet", df, ["zone", "event_ts", "resolution_min"], "load_mw")
    n = df.groupby(["zone", "resolution_min"]).size()
    ok = {z for (z, res), k in n.items() if k == expected_rows(d, res)}
    incomplete = sorted(set(entsoe.ZONES) - ok)
    log.info("REPORT load %s: %d rows, %d new or revised; complete zones %d/10; incomplete %s; no data %s",
             d, len(df), len(added), len(ok), incomplete or "none", problems or "none")
    return [f"load: {d} incomplete for {', '.join(incomplete)}"] if incomplete else []


def fcr_job(d: date, log) -> list[str]:
    fcr.main()
    de = pd.read_parquet(FCR_DE)
    n = de.loc[de["delivery_date"] == d, "block_start_ts"].nunique()
    log.info("REPORT fcr %s: %d/%d German blocks", d, n, FCR_BLOCKS)
    return [] if n == FCR_BLOCKS else [f"fcr: {d} has {n}/{FCR_BLOCKS} German blocks"]


def read_log(name: str = "decision_log.csv") -> pd.DataFrame:
    path = LIVE / name
    if not path.exists():
        return pd.DataFrame(columns=["delivery_date", "stage", "strategy", "on_time", "file", "zones_complete", "created_ts"])
    dl = pd.read_csv(path, parse_dates=["first_gen_time", "deadline", "created_ts"])
    dl["delivery_date"] = pd.to_datetime(dl["delivery_date"]).dt.date
    return dl


def best_on_time(dl: pd.DataFrame) -> pd.DataFrame:
    """Per delivery day, the on-time forecast covering the most zones (the latest one on ties)."""
    ok = dl[dl["on_time"] == True]  # noqa: E712 (the column may be object)
    return ok.sort_values(["zones_complete", "created_ts"]).groupby("delivery_date").tail(1)


def append_csv(path: Path, rows: pd.DataFrame) -> None:
    old = pd.read_csv(path) if path.exists() else None
    out = rows if old is None else pd.concat([old, rows.astype(object)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


def issued(d: date, log_name: str) -> bool:
    """True if this decision log has an on-time forecast for d that covers every zone."""
    done = best_on_time(read_log(log_name))
    return bool(((done["delivery_date"] == d) & (done["zones_complete"] >= len(entsoe.ZONES))).any())


def stamp_file(path: Path, name: str, deadline: pd.Timestamp, log) -> tuple[dict, list[str]]:
    """Stamp a file. Returns (the decision-log columns about its stamp, alerts)."""
    s = stamp.stamp(path, log=log)
    first = s["first_gen_time"]
    margin = (deadline - pd.Timestamp(first)).total_seconds() if first is not None else None
    row = {
        "first_gen_time": first.isoformat() if first else "", "deadline": deadline.isoformat(),
        "margin_s": margin if margin is not None else "", "on_time": bool(margin is not None and margin > 0),
        "tsa_ok": "+".join(s["tsa_ok"]), "tsa_failed": "+".join(s["tsa_failed"]), "ots_calendars": s["ots_calendars"],
    }
    alerts = []
    if not row["on_time"]:
        alerts.append(f"{name}: MISSED, no verified token before {deadline.tz_convert(BERLIN):%H:%M} Berlin "
                      f"(tokens: {s['tsa_ok'] or 'none'}; failed: {s['tsa_failed']})")
    elif margin < MIN_MARGIN_S:
        alerts.append(f"{name}: on time but only {margin:.0f} s before the deadline")
    if s["ots_calendars"] < 2:
        alerts.append(f"{name}: OpenTimestamps accepted by {s['ots_calendars']} calendars")
    return {"sha256": s["sha256"], **row}, alerts


def issue(fc: pd.DataFrame, d: date, name: str, need: list[str], skipped: int, log_name: str, log,
          extra: dict | None = None) -> list[str]:
    """Write a forecast file, stamp it and append its row (plus `extra` columns) to a decision log. Returns alerts.

    A zone is complete when it has every model in `need`."""
    deadline = decision_ts(d)
    if (fc["inputs_available_max"] >= deadline).any():
        raise LeakageError(f"{name} {d} used an input published after the decision time")
    created = now_utc()
    path = LIVE / "forecasts" / str(d) / f"{name.replace('-', '_')}_{d}_{created:%Y%m%dT%H%M%SZ}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = fc.assign(**{c: fc[c].map(lambda t: t.isoformat()) for c in ("event_ts", "issued_ts", "inputs_available_max")})
    out.to_csv(path, index=False, float_format="%.4f", lineterminator="\n")
    stamped, alerts = stamp_file(path, f"{name} {d}", deadline, log)
    zones = fc[fc["model"].isin(need)].groupby("zone")["model"].nunique()
    complete = int((zones == len(need)).sum())
    row = {
        "delivery_date": str(d), "stage": "DA", "models": "+".join(sorted(fc["model"].unique())), "file": path.relative_to(LIVE).as_posix(),
        "sha256": stamped.pop("sha256"), "rows": len(fc), "zones_complete": complete, "skipped": skipped, **stamped,
        "inputs_available_max": fc["inputs_available_max"].max().isoformat() if len(fc) else "",
        "created_ts": created.isoformat(), **(extra or {}),
    }
    append_csv(LIVE / log_name, pd.DataFrame([row]))
    log.info("REPORT %s %s: %s", name, d, row)
    if complete < len(entsoe.ZONES):
        alerts.append(f"{name} {d}: {complete}/{len(entsoe.ZONES)} zones complete "
                      f"({skipped} model-zone forecasts skipped)")
    return alerts


def forecast_job(d: date, log, fetch: bool = True) -> list[str]:
    if issued(d, "decision_log.csv"):
        log.info("forecast %s: already issued on time for every zone, nothing to do", d)
        return []
    if fetch:  # pick up yesterday's prices if the 13:17 job missed them (they count as seen now)
        try:
            prices_job(log)
        except Exception as e:
            log.warning("forecast: price refresh failed, using stored prices: %s", redact(str(e))[:300])
    deadline = decision_ts(d)
    known = asof_prices(deadline)
    prices = known[known["delivery_date"] >= d - timedelta(days=HISTORY_DAYS)]
    fc, skipped = a0.run(prices, [d], models=LIVE_MODELS)
    alerts = []
    try:  # Chronos-2 must never cost the baselines their on-time stamp
        ctx = known[known["delivery_date"] >= d - timedelta(days=CHRONOS_DAYS)]
        fc3, skipped3 = a3.run(ctx, [d], chronos_pipeline(), model=CHRONOS, with_covariates=False)
        fc, skipped = pd.concat([fc, fc3], ignore_index=True), skipped + skipped3
    except Exception as e:
        log.error("forecast %s: %s failed:\n%s", d, CHRONOS, redact(traceback.format_exc()))
        alerts.append(f"forecast {d}: {CHRONOS} failed ({redact(f'{type(e).__name__}: {e}')[:200]}); baselines only")
    return alerts + issue(fc, d, "forecast", ALL_MODELS, len(skipped), "decision_log.csv", log)


# The weather jobs import live_weather themselves: a problem in it, LightGBM or recal.py cannot stop the other jobs.

def first_time(text: str, name: str = "wx_alerts.txt") -> bool:
    """forecast-wx tries every 10 minutes: each problem is reported once (the texts name the day or run they mean)."""
    path, text = LIVE / name, " ".join(text.split())
    if path.exists() and text in path.read_text(encoding="utf-8").splitlines():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return True


def wx_history(before: date) -> pd.DataFrame:
    """Raw A2_WX forecasts of days before `before`: the seed file, then the stamped live files (these win)."""
    seed = LIVE / "wx_history_seed.parquet"
    files = best_on_time(read_log("decision_log_wx.csv"))["file"].tail(100)  # recal.WINDOW is 91
    parts = [pd.read_parquet(seed)] if seed.exists() else []
    parts += [fc[fc["model"] == WX_MODEL] for fc in (read_forecast(LIVE / f) for f in files)]
    if not parts:
        raise RuntimeError("no calibration history: run seed-wx once")
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["zone", "event_ts"], keep="last")
    return df[df["delivery_date"] < before]


def seed_wx_job(d: date, log) -> list[str]:
    """Once: the calibration history before the first live day d. The end of A2_WX's validation forecasts, and the
    days from live_weather.LIVE_FROM to d-1 forecast afterwards. Marked in `origin`, never in a decision log."""
    from . import live_weather as lw, recal

    path = LIVE / "wx_history_seed.parquet"
    if path.exists():
        log.info("seed-wx: %s exists, nothing to do (delete it to build it again)", path.name)
        return []
    alerts = [f"seed-wx: run missing, {x}" for x in lw.catch_up(d - timedelta(days=1), log)]
    val = pd.read_parquet(lw.VALIDATION_FC, filters=[("model", "==", WX_MODEL)])
    val = val[val["delivery_date"] > val["delivery_date"].max() - timedelta(days=lw.SEED_DAYS)]
    back = lw.backfill(asof_prices(decision_ts(d)), d - timedelta(days=1))
    out = pd.concat([val.assign(origin="validation"), back.assign(origin="backfill")], ignore_index=True)
    write_parquet(out, path)
    n = out.groupby("zone")["delivery_date"].nunique().reindex(list(entsoe.ZONES), fill_value=0)
    alerts += [f"seed-wx: {z} has {k} history days, the calibration uses {recal.WINDOW}" for z, k in n.items()
               if k < recal.WINDOW]
    log.info("REPORT seed-wx: %s", out.groupby("origin")["delivery_date"].agg(["min", "max", "nunique"]).to_dict("index"))
    return alerts


def fit_wx_job(d: date, log) -> list[str]:
    """Fetch the runs the store misses, then train the month's models unless they exist."""
    from . import live_weather as lw

    alerts = [f"fit-wx: run missing, {x}" for x in lw.catch_up(d - timedelta(days=1), log)]
    meta, more = lw.month_model(d, asof_prices(decision_ts(d)), log)
    log.info("REPORT fit-wx: model for %s is the one of %s", d, meta and meta["refit_day"])
    return [a for a in alerts + more if first_time(a)]


def forecast_wx_job(d: date, log) -> list[str]:
    return one_attempt("forecast-wx", _forecast_wx, "decision_log_wx.csv", d, log)


def forecast_c3_job(d: date, log) -> list[str]:
    return one_attempt("forecast-c3", _forecast_c3, C3_LOG, d, log)


def one_attempt(name: str, attempt, log_name: str, d: date, log) -> list[str]:
    """One attempt at a weather forecast for d, if it is still missing and can still be on time. Errors become alerts
    (once each): the timer tries again."""
    if now_utc() >= decision_ts(d):
        log.info("%s %s: the decision time has passed, nothing to do", name, d)
        return []
    if issued(d, log_name):
        log.info("%s %s: already issued on time for every zone, nothing to do", name, d)
        return []
    try:
        alerts = attempt(d, log)
    except Exception as e:
        log.error("%s %s failed:\n%s", name, d, redact(traceback.format_exc()))
        alerts = [f"{name} {d}: FAILED ({redact(f'{type(e).__name__}: {e}')[:300]})"]
    for a in alerts:
        log.warning("%s: %s", name, a)
    return [a for a in alerts if first_time(a)]


def run_columns(run: dict) -> dict:
    """Which ECMWF run a forecast used, for its decision log."""
    return {"run_id": f"{run['run_date']:%Y%m%d}_{run['cycle']:02d}z", "run_published_ts": run["available_ts"].isoformat(),
            "run_fetched_ts": run["ingested_ts"].isoformat()}


def _forecast_c3(d: date, log) -> list[str]:
    from . import a4, live_weather as lw

    deadline = decision_ts(d)
    run = lw.get_run(d, "DA", log)
    if not run["complete"]:
        log.info("forecast-c3 %s: no complete 00z run yet (%s)", d, run["problem"])  # forecast-wx alerts if it stays so
        return []
    fc, skipped = lw.forecast_chronos(d, run, asof_prices(deadline), a4.load_pipeline())
    if now_utc() >= deadline:
        return [f"forecast-c3 {d}: MISSED, ready only after the decision time"]
    return issue(fc, d, "forecast-c3", [C3_MODEL], len(skipped), C3_LOG, log, run_columns(run))


def _forecast_wx(d: date, log) -> list[str]:
    from . import live_weather as lw

    deadline = decision_ts(d)
    prices = asof_prices(deadline)
    meta, alerts = lw.month_model(d, prices, log, time_left=deadline - pd.Timestamp(now_utc()))
    if meta is None:
        return alerts
    run = lw.get_run(d, "DA", log)
    if not run["complete"]:
        log.info("forecast-wx %s: no complete 00z run yet (%s)", d, run["problem"])
        if (berlin_now().hour, berlin_now().minute) >= WX_ALERT_FROM:
            alerts.append(f"forecast-wx {d}: the 00z run of {run['run_date']} is not complete ({run['problem']}); "
                          "without it the 14:22 forecast stands")
        return alerts
    fc, no_d1 = lw.forecast(d, run, meta, prices)
    if no_d1:
        alerts.append(f"forecast-wx {d}: issued without the prices of {d - timedelta(days=1)} for {', '.join(no_d1)}")
    zones = fc["zone"].nunique()
    try:  # the calibration must never cost the raw forecast its on-time stamp
        cal = lw.calibrate(fc, wx_history(d), prices)
        if cal["zone"].nunique() < zones:
            alerts.append(f"forecast-wx {d}: {WX_MODEL}_CAL for only {cal['zone'].nunique()}/{zones} zones")
        fc = pd.concat([fc, cal], ignore_index=True)
    except Exception as e:
        log.error("forecast-wx %s: calibration failed:\n%s", d, redact(traceback.format_exc()))
        alerts.append(f"forecast-wx {d}: {WX_MODEL}_CAL failed ({redact(f'{type(e).__name__}: {e}')[:200]}); "
                      "raw model only")
    if now_utc() >= deadline:
        return alerts + [f"forecast-wx {d}: MISSED, ready only after the decision time; the 14:22 forecast stands"]
    extra = {"pca_id": meta["pca_id"], "refit_day": meta["refit_day"], **run_columns(run)}
    return alerts + issue(fc, d, "forecast-wx", [WX_MODEL], len(entsoe.ZONES) - zones, "decision_log_wx.csv", log, extra)


# The battery bids, the same way: live_battery is imported inside, so a problem in it or in a solver stops only them.

def unchanged(file: str, sha256: str) -> Path:
    """Path of a logged file; raises if its content is not what was logged (and stamped)."""
    if stamp.sha256_file(LIVE / file) != sha256:
        raise RuntimeError(f"{file} changed after it was stamped")
    return LIVE / file


def on_time_bids(dl: pd.DataFrame) -> pd.DataFrame:
    """The bids that count: per delivery day, stage and strategy the first one with a token before its decision."""
    return dl[dl["on_time"] == True].drop_duplicates(["delivery_date", "stage", "strategy"])  # noqa: E712


def bid_forecast(model: str, d: date, zone: str):
    """(the zone's rows for d, {file, sha256}) of a live forecast, None without one. An on-time file goes first, then
    the newest; one whose own stamp failed will do, since the bid's stamp covers its hash."""
    dl = read_log("decision_log_wx.csv" if model.startswith(WX_MODEL) else "decision_log.csv")
    dl = dl[dl["delivery_date"] == d]
    for _, r in dl.assign(ok=dl["on_time"] == True).sort_values(["ok", "created_ts"]).iloc[::-1].iterrows():  # noqa: E712
        fc = read_forecast(unchanged(r["file"], r["sha256"]))
        fc = fc[(fc["model"] == model) & (fc["zone"] == zone)].sort_values("event_ts")
        if pd.DatetimeIndex(fc["event_ts"]).equals(target_index(d)):
            return fc, {"file": r["file"], "sha256": r["sha256"]}
    return None


def bid_history(model: str, before: date, zone: str) -> pd.DataFrame:
    """The zone's earlier forecasts of a model: the seed file, then the stamped live files (these win)."""
    seed = LIVE / "bids_history_seed.parquet"
    if not seed.exists():
        raise RuntimeError("no past forecasts: run seed-bids once")
    files = best_on_time(read_log("decision_log_wx.csv" if model.startswith(WX_MODEL) else "decision_log.csv"))["file"]
    df = pd.concat([pd.read_parquet(seed), *(read_forecast(LIVE / f) for f in files.tail(100))], ignore_index=True)
    df = df[(df["model"] == model) & (df["zone"] == zone) & (df["delivery_date"] < before)]
    return df.drop_duplicates("event_ts", keep="last")


def seed_bids_job(d: date, log) -> list[str]:
    """Once: the past forecasts before the first live day d (live_battery.seed). Never in a decision log."""
    from . import live_battery as lb
    from .stochastic import MIN_HISTORY

    path = LIVE / "bids_history_seed.parquet"
    if path.exists():
        log.info("seed-bids: %s exists, nothing to do (delete it to build it again)", path.name)
        return []
    prices = asof_prices(decision_ts(d))
    out = lb.seed(d, prices[prices["zone"] == lb.ZONE], wx_history(d), chronos_pipeline())
    write_parquet(out, path)
    n = out.groupby(["model", "origin"])["delivery_date"].nunique().unstack(fill_value=0)
    log.info("REPORT seed-bids: past days per model, up to %s:\n%s", out["delivery_date"].max(), n.to_string())
    return [f"seed-bids: only {k} past days of {m}, the scenarios need {MIN_HISTORY}" for m, k in n.sum(axis=1).items()
            if k < MIN_HISTORY]


def bid_job(stage: str, d: date, log) -> list[str]:
    """One attempt at both strategies' bids for a stage. Errors become alerts (once each): the timer tries again."""
    try:
        alerts = _bid(stage, d, log)
    except Exception as e:
        log.error("bid-%s %s failed:\n%s", stage.lower(), d, redact(traceback.format_exc()))
        alerts = [f"bid-{stage.lower()} {d}: FAILED ({redact(f'{type(e).__name__}: {e}')[:300]})"]
    for a in alerts:
        log.warning("bid-%s: %s", stage.lower(), a)
    return [a for a in alerts if first_time(a, "bid_alerts.txt")]


def _bid(stage: str, d: date, log) -> list[str]:
    from . import live_battery as lb

    name, deadline = f"bid-{stage.lower()} {d}", decision_ts(d, stage)
    have = on_time_bids(read_log(BID_LOG)).query("delivery_date == @d").set_index(["stage", "strategy"])
    todo = [s for s in lb.STRATEGIES if (stage, s) not in have.index]
    if not todo:
        log.info("%s: every strategy has an on-time bid, nothing to do", name)
        return upgrade_bids(d, log)
    if now_utc() >= deadline:
        return [f"{name}: MISSED, no bid with a token before {deadline.tz_convert(BERLIN):%H:%M} Berlin for {', '.join(todo)}"]
    if stage == "DA" and now_utc() < decision_ts(d, "FCR"):  # started by hand for a later day: the FCR MW are still open
        log.info("%s: the FCR stage is not over yet, nothing to do", name)
        return []
    models = lb.models_now(d, stage, now_utc())
    if models == lb.WEATHER and d not in set(read_log("decision_log_wx.csv")["delivery_date"]):
        log.info("%s: waiting for the weather forecast", name)
        return []
    try:
        pi = lb.battery.fcr_forecast(pd.read_parquet(FCR_DE), d)
    except Exception as e:  # stage 1 cannot bid without it, stage 2 does not need it
        log.error("%s: no FCR price expectation: %s", name, redact(f"{type(e).__name__}: {e}")[:300])
        pi = None

    def history(model: str):
        prices = asof_prices(deadline)
        return bid_history(model, d, lb.ZONE), prices[prices["zone"] == lb.ZONE]

    alerts, notes = [], {}  # notes: what went wrong -> the strategies it happened to
    for strategy in todo:
        path = LIVE / "bids" / str(d) / f"{stage}_{strategy}.json"
        try:
            if not path.exists():  # else a bid whose stamp failed: it is stamped again, never made again
                r, fcr_bid = None, None
                if stage == "DA" and ("FCR", strategy) in have.index:
                    fcr_bid = have.loc[("FCR", strategy), ["file", "sha256"]].to_dict()
                    r = lb.read_bid(json.loads(unchanged(**fcr_bid).read_text(encoding="utf-8"))).fcr.to_numpy()
                elif stage == "DA":
                    r = [0] * FCR_BLOCKS
                    notes.setdefault("no FCR bid on time, so the day-ahead bid is made without FCR", []).append(strategy)
                art, why = None, []
                if deadline - now_utc() > lb.NO_SOLVE:
                    art, why = lb.make(strategy, d, stage, models, lambda m: bid_forecast(m, d, lb.ZONE), history, pi, r, log)
                if art is None and deadline - now_utc() <= lb.LAST_CALL[stage]:
                    art, why = lb.no_trade(strategy, d, stage, r), [*why, "no bid in time, so no trade"]
                if why:
                    level = f"level {art['fallback_level']} ({art['forecast_model'] or 'no trade'})" if art else "no bid yet"
                    notes.setdefault(f"{level}: {'; '.join(why)}", []).append(strategy)
                if art is None:
                    continue
                write_bytes_atomic(path, lb.to_bytes({**art, "fcr_bid": fcr_bid}))
            alerts += issue_bid(path, name, deadline, log)
        except Exception as e:  # one strategy's problem must not cost the other its bid
            log.error("%s %s failed:\n%s", name, strategy, redact(traceback.format_exc()))
            notes.setdefault(f"FAILED ({redact(f'{type(e).__name__}: {e}')[:300]})", []).append(strategy)
    return [f"{name} {', '.join(who)}: {text}" for text, who in notes.items()] + alerts


def issue_bid(path: Path, name: str, deadline: pd.Timestamp, log) -> list[str]:
    """Stamp a bid file and append its row to the bids' decision log. Returns alerts."""
    art = json.loads(path.read_text(encoding="utf-8"))
    if art["inputs_available_max"] and pd.Timestamp(art["inputs_available_max"]) >= deadline:
        raise LeakageError(f"{path.name} used an input published after the decision time")
    stamped, alerts = stamp_file(path, f"{name} {art['strategy']}", deadline, log)
    volume = {side: sum(o["mw"] for o in art["da_orders"] if o["side"] == side) / 4 for side in ("sell", "buy")}
    row = {k: art[k] for k in ("delivery_date", "stage", "strategy", "primary", "fallback_level", "forecast_model")}
    row |= {"file": path.relative_to(LIVE).as_posix(), "sha256": stamped.pop("sha256"),
            "fcr_mw": "-".join(str(b["mw"]) for b in art["fcr_mw"]), "orders": len(art["da_orders"]),
            "sell_mwh": round(volume["sell"], 3), "buy_mwh": round(volume["buy"], 3), **stamped,
            "inputs_available_max": art["inputs_available_max"] or "", "created_ts": art["created_ts"]}
    append_csv(LIVE / BID_LOG, pd.DataFrame([row]))
    log.info("REPORT %s: %s", name, row)
    return alerts


def upgrade_bids(d: date, log) -> list[str]:
    """Fetch the Bitcoin proofs of the bids before d. Here, not in the score job: a slow calendar server must not hold
    up the heartbeat."""
    alerts = []
    for ots in [p for p in sorted((LIVE / "bids").glob("*/*.json.ots")) if p.parent.name < str(d)][-28:]:  # four a day
        try:
            stamp.ots_upgrade(ots.with_suffix(""), log=log)
        except Exception as e:
            alerts.append(f"ots upgrade {ots.parent.name}/{ots.stem}: {redact(str(e))[:150]}")
    return alerts


def settle_bids(actual: pd.DataFrame, log) -> tuple[list[str], str]:
    """Settle every day with an on-time bid once its prices and FCR results are in; append to battery_pnl.csv. A late or
    missing stage counts as not bid: FCR without day-ahead orders, or nothing at all. Returns (alerts, heartbeat line)."""
    dl = read_log(BID_LOG)
    if dl.empty:
        return [], ""
    from . import live_battery as lb

    path = LIVE / "battery_pnl.csv"
    done = set(map(tuple, pd.read_csv(path)[["delivery_date", "strategy"]].to_numpy())) if path.exists() else set()
    prices, fcr_de = actual[actual["zone"] == lb.ZONE], pd.read_parquet(FCR_DE)
    alerts = []
    for d, of_day in on_time_bids(dl).groupby("delivery_date"):
        try:
            bids = {}
            for strategy, g in of_day.groupby("strategy"):
                g = g.set_index("stage")
                if (str(d), strategy) in done:
                    continue
                arts = {stage: json.loads(unchanged(r["file"], r["sha256"]).read_text(encoding="utf-8")) for stage, r in g.iterrows()}
                columns = {f"{x}_{stage.lower()}": g[x].get(stage, "") for x in ("fallback_level", "forecast_model", "file")
                           for stage in ("FCR", "DA")}
                bids[strategy] = lb.read_bid(arts.get("DA") or arts["FCR"]), {
                    "primary": strategy == lb.PRIMARY, "fcr_on_time": "FCR" in arts, "da_on_time": "DA" in arts, **columns,
                    "settled_ts": now_utc().isoformat()}
            if bids:
                rows, more = lb.settle_day(d, bids, prices[prices["delivery_date"] == d], fcr_de[fcr_de["delivery_date"] == d])
                alerts += [f"battery: {a}" for a in more]
                if len(rows):
                    append_csv(path, rows)
                    log.info("REPORT battery %s:\n%s", d, rows.drop(columns=["file_fcr", "file_da"]).T.to_string())
                else:
                    log.info("battery %s: prices or FCR results not complete yet", d)
        except Exception as e:  # a day with a problem must not hold up the others
            log.error("battery %s not settled:\n%s", d, redact(traceback.format_exc()))
            alerts.append(f"battery: {d} not settled ({redact(f'{type(e).__name__}: {e}')[:200]})")
    return alerts, bids_heartbeat(dl, path, [lb.PRIMARY, *(s for s in lb.STRATEGIES if s != lb.PRIMARY)])


def bids_heartbeat(dl: pd.DataFrame, pnl_path: Path, strategies: list[str]) -> str:
    """One heartbeat line for the battery bids: days with both stages on time, and the last settled day."""
    first = min(dl["delivery_date"])
    days = scoring.days_between(first, next_forecast_day() - timedelta(days=1))  # every day whose decisions are past
    ok = on_time_bids(dl)
    parts = []
    for s in strategies:
        g = ok[(ok["strategy"] == s) & ok["delivery_date"].isin(days)].groupby("delivery_date")
        both = g["stage"].nunique() == 2
        worse = int((g["fallback_level"].max()[both] > 0).sum())
        parts.append(f"{s} {int(both.sum())}/{len(days)} days on time" + (f" ({worse} with a fallback)" if worse else ""))
    text = f"battery bids since {first}: {', '.join(parts)}"
    if pnl_path.exists():
        pnl = pd.read_csv(pnl_path)
        last = pnl[pnl["delivery_date"] == pnl["delivery_date"].max()].set_index("strategy")
        text += f"; {last['delivery_date'].iloc[0]} (simulated): " + ", ".join(
            f"{s} {last.loc[s, 'pnl_eur_mw']:.0f} EUR/MW = {last.loc[s, 'pct_of_pf']:.0f}% of perfect foresight, "
            f"curtailed {last.loc[s, 'curtailed_mwh']:.1f} MWh" for s in strategies if s in last.index)
    return text


def read_forecast(path: Path) -> pd.DataFrame:
    fc = pd.read_csv(path)
    for c in ("event_ts", "issued_ts", "inputs_available_max"):
        fc[c] = pd.to_datetime(fc[c], utc=True)
    fc["delivery_date"] = pd.to_datetime(fc["delivery_date"]).dt.date
    return fc


def score_log(dl: pd.DataFrame, actual: pd.DataFrame, scores_path: Path, log) -> None:
    """Score one decision log's on-time forecasts whose prices are complete; append to scores.csv."""
    scored = set(pd.read_csv(scores_path)["file"]) if scores_path.exists() else set()
    new = []
    todo = best_on_time(dl)
    for _, r in todo[~todo["file"].isin(scored)].iterrows():
        fc = read_forecast(LIVE / r["file"])
        if stamp.sha256_file(LIVE / r["file"]) != r["sha256"]:
            raise RuntimeError(f"{r['file']} changed after it was stamped")
        daily = scoring.daily_losses(scoring.score(fc, actual[actual["delivery_date"] == r["delivery_date"]]))
        if len(daily) < len(fc.groupby(["model", "zone"])) or not daily["complete"].all():
            log.info("score %s: prices not complete yet", r["delivery_date"])
            continue
        new.append(daily.assign(file=r["file"]))
    if new:
        append_csv(scores_path, pd.concat(new, ignore_index=True))


def score_job(log, upgrade: bool = True) -> tuple[list[str], str]:
    """Score the forecasts of all decision logs, settle the battery bids. Returns (alerts, heartbeat text)."""
    dl, actual, scores_path = read_log(), asof_prices(), LIVE / "scores.csv"
    score_log(dl, actual, scores_path, log)
    alerts, lines, bid_line = [], [], ""
    for what, name in (("weather forecast", "decision_log_wx.csv"), ("Chronos-3 forecast", C3_LOG)):
        try:  # none of them may cost the main record its scores or the heartbeat
            more = read_log(name)
            score_log(more, actual, scores_path, log)
            lines.append(wx_heartbeat(more, scores_path, what))
        except Exception as e:
            log.error("score: %s failed:\n%s", what, redact(traceback.format_exc()))
            alerts.append(f"score: {what} not scored ({redact(f'{type(e).__name__}: {e}')[:200]})")
    try:  # nor may the battery bids
        more, bid_line = settle_bids(actual, log)
        alerts += more
    except Exception as e:
        log.error("score: battery bids failed:\n%s", redact(traceback.format_exc()))
        alerts.append(f"score: battery bids not settled ({redact(f'{type(e).__name__}: {e}')[:200]})")
    if upgrade:
        for ots in sorted((LIVE / "forecasts").glob("*/*.csv.ots"))[-42:]:  # three files a day
            csv = ots.with_suffix("")
            try:
                stamp.ots_upgrade(csv, log=log)
            except Exception as e:
                alerts.append(f"ots upgrade {csv.name}: {redact(str(e))[:150]}")
    return alerts, "\n".join(x for x in (heartbeat(dl, scores_path), *lines, bid_line) if x)


def live_record(dl: pd.DataFrame) -> tuple[date, list[date], list[date]]:
    """(first live day, days due by now, days without an on-time forecast) of a decision log."""
    first = min(dl["delivery_date"])
    days = scoring.days_between(first, max(berlin_now().date() + timedelta(days=1), max(dl["delivery_date"])))
    on_time = set(dl.loc[dl["on_time"] == True, "delivery_date"])  # noqa: E712
    return first, days, [d for d in days if d not in on_time]


def latest_crps(dl: pd.DataFrame, scores_path: Path) -> str:
    """'CRPS <last scored day>, mean of zones: <model> <value>, ...' of a decision log's files; '' if none is scored."""
    sc = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame(columns=["file"])
    sc = sc[sc["file"].isin(dl["file"])]
    if sc.empty:
        return ""
    d = sc["delivery_date"].max()
    mean = sc[sc["delivery_date"] == d].groupby("model")["loss"].mean()
    return f"CRPS {d}, mean of zones: " + ", ".join(f"{m} {v:.2f}" for m, v in mean.items())


def wx_heartbeat(dl: pd.DataFrame, scores_path: Path, what: str) -> str:
    """One heartbeat line for a morning forecast; '' before its first day."""
    if dl.empty:
        return ""
    first, days, missed = live_record(dl)
    d = tomorrow()
    last = best_on_time(dl).query("delivery_date == @d")
    parts = [f"{what}s since {first}: {len(days) - len(missed)}/{len(days)} on time",
             f"{d}: margin {float(last['margin_s'].iloc[0]) / 60:.0f} min, {last['zones_complete'].iloc[0]}/10 zones"
             if len(last) else f"{d}: none on time",
             latest_crps(dl, scores_path)]
    return "; ".join(p for p in parts if p)


def heartbeat(dl: pd.DataFrame, scores_path: Path) -> str:
    today = berlin_now().date()
    lines = [f"eu_power_desk heartbeat {today}"]
    if len(dl):
        first, days, missed = live_record(dl)
        lines.append(f"live forecasts since {first}: {len(days) - len(missed)}/{len(days)} on time; "
                     f"missed in the first 14: {len([d for d in missed if d < first + timedelta(days=14)])}")
        last = dl[dl["delivery_date"] == max(dl["delivery_date"])].iloc[-1]
        if last["on_time"] == True:  # noqa: E712
            lines.append(f"{last['delivery_date']}: token {pd.Timestamp(last['first_gen_time']).tz_convert(BERLIN):%H:%M:%S} "
                         f"Berlin, margin {float(last['margin_s']) / 60:.0f} min, {last['zones_complete']}/10 zones")
    if crps := latest_crps(dl, scores_path):
        lines.append(crps)
    d = tomorrow()
    lines.append(f"{d} in the live store: prices {count_on(LIVE / 'price.parquet', d)}/10 zones, "
                 f"load forecasts {count_on(LIVE / 'load.parquet', d)}/10 zones, "
                 f"FCR {count_on(FCR_DE, d, 'block_start_ts')}/{FCR_BLOCKS} German blocks")
    return "\n".join(lines)


def mark_heartbeat() -> None:
    """Record the Berlin date of a heartbeat that reached Telegram (read by deploy/alert.sh --check-heartbeat)."""
    HEARTBEAT_MARK.parent.mkdir(parents=True, exist_ok=True)
    HEARTBEAT_MARK.write_text(berlin_now().date().isoformat() + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="daily live jobs")
    p.add_argument("job", choices=["prices", "load", "fcr", "forecast", "score", "fit-wx", "forecast-wx", "seed-wx",
                                   "forecast-c3", "bid-fcr", "bid-da", "seed-bids"])
    p.add_argument("--day", type=date.fromisoformat, help="delivery day (default: tomorrow, Berlin)")
    p.add_argument("--no-notify", action="store_true", help="log alerts instead of sending them")
    a = p.parse_args()
    log = setup_logging("daily")
    d = a.day or (next_forecast_day() if a.job in ("forecast", "fit-wx", "seed-wx", "seed-bids") else tomorrow())
    send = (lambda text: log.info("ALERT (not sent) %s", text)) if a.no_notify else (lambda text: notify(text, log))
    try:
        heartbeat_text = None
        if a.job == "prices":
            alerts = prices_job(log)
        elif a.job == "load":
            alerts = load_job(d, log)
        elif a.job == "fcr":
            alerts = fcr_job(d, log)
        elif a.job == "forecast":
            alerts = forecast_job(d, log)
        elif a.job == "forecast-wx":
            alerts = forecast_wx_job(d, log)
        elif a.job == "forecast-c3":
            alerts = forecast_c3_job(d, log)
        elif a.job == "fit-wx":
            alerts = fit_wx_job(d, log)
        elif a.job == "seed-wx":
            alerts = seed_wx_job(d, log)
        elif a.job in ("bid-fcr", "bid-da"):
            alerts = bid_job(a.job.removeprefix("bid-").upper(), d, log)
        elif a.job == "seed-bids":
            alerts = seed_bids_job(d, log)
        else:
            alerts, heartbeat_text = score_job(log)
    except Exception as e:
        log.error("%s failed:\n%s", a.job, redact(traceback.format_exc()))
        send(f"eu_power_desk {a.job} FAILED: {redact(f'{type(e).__name__}: {e}')[:500]}")
        raise SystemExit(1)
    for text in alerts:
        log.warning("ALERT %s", text)
        send(f"eu_power_desk {text}")
    if heartbeat_text:
        log.info("heartbeat:\n%s", heartbeat_text)
        if send(heartbeat_text):
            mark_heartbeat()


if __name__ == "__main__":
    main()
