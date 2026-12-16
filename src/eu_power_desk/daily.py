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

Point-in-time: live rows get available_ts = the time this machine first saw the value (pit_quality live_logged),
so a value fetched late is honestly late. Each fetch keeps its raw response under data/raw/entsoe_live/.
A forecast counts only with a verified RFC 3161 token dated before 11:30 on D-1 (decision_log.csv).
Forecast files hold ENTSO-E-derived values: they stay private; only hashes, tokens and scores may be published.

Alerts and the daily heartbeat go to Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID in .env), redacted.
A heartbeat that reached Telegram is recorded in data/logs/last_heartbeat.txt; on the server, deploy/alert.sh
alerts at 16:00 if it is missing and whenever a job's unit fails (even before Python starts).
Run: uv run python -m eu_power_desk.daily JOB [--day YYYY-MM-DD]
(forecast defaults to the first day whose 11:30 decision is still ahead; the other jobs to tomorrow)
"""

from __future__ import annotations

import argparse
import gzip
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from . import a0, a3, entsoe, fcr, scoring, stamp
from .calendars import day_hours
from .common import (BERLIN, DATA, USER_AGENT, Fetcher, berlin_ts, env, now_utc, redact, setup_logging,
                     write_bytes_atomic, write_parquet)
from .features import LeakageError, decision_ts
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


def read_log() -> pd.DataFrame:
    path = LIVE / "decision_log.csv"
    if not path.exists():
        return pd.DataFrame(columns=["delivery_date", "on_time", "file", "zones_complete", "created_ts"])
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


def forecast_job(d: date, log, fetch: bool = True) -> list[str]:
    done = best_on_time(read_log())
    if ((done["delivery_date"] == d) & (done["zones_complete"] >= len(entsoe.ZONES))).any():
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
    if (fc["inputs_available_max"] >= deadline).any():
        raise LeakageError(f"forecast {d} used a price published after the decision time")
    created = now_utc()
    path = LIVE / "forecasts" / str(d) / f"forecast_{d}_{created:%Y%m%dT%H%M%SZ}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = fc.assign(**{c: fc[c].map(lambda t: t.isoformat()) for c in ("event_ts", "issued_ts", "inputs_available_max")})
    out.to_csv(path, index=False, float_format="%.4f", lineterminator="\n")
    s = stamp.stamp(path, log=log)
    first = s["first_gen_time"]
    margin = (deadline - pd.Timestamp(first)).total_seconds() if first is not None else None
    zones = fc.groupby("zone")["model"].nunique()
    complete = int((zones == len(ALL_MODELS)).sum())
    row = {
        "delivery_date": str(d), "stage": "DA", "models": "+".join(sorted(fc["model"].unique())), "file": path.relative_to(LIVE).as_posix(),
        "sha256": s["sha256"], "rows": len(fc), "zones_complete": complete, "skipped": len(skipped),
        "first_gen_time": first.isoformat() if first else "", "deadline": deadline.isoformat(),
        "margin_s": margin if margin is not None else "", "on_time": bool(margin is not None and margin > 0),
        "tsa_ok": "+".join(s["tsa_ok"]), "tsa_failed": "+".join(s["tsa_failed"]), "ots_calendars": s["ots_calendars"],
        "inputs_available_max": fc["inputs_available_max"].max().isoformat() if len(fc) else "",
        "created_ts": created.isoformat(),
    }
    append_csv(LIVE / "decision_log.csv", pd.DataFrame([row]))
    log.info("REPORT forecast %s: %s", d, row)
    if not row["on_time"]:
        alerts.append(f"forecast {d}: MISSED, no verified token before {deadline.tz_convert(BERLIN):%H:%M} Berlin "
                      f"(tokens: {s['tsa_ok'] or 'none'}; failed: {s['tsa_failed']})")
    elif margin < MIN_MARGIN_S:
        alerts.append(f"forecast {d}: on time but only {margin:.0f} s before the deadline")
    if complete < len(entsoe.ZONES):
        alerts.append(f"forecast {d}: {complete}/{len(entsoe.ZONES)} zones complete "
                      f"({len(skipped)} model-zone forecasts skipped)")
    if s["ots_calendars"] < 2:
        alerts.append(f"forecast {d}: OpenTimestamps accepted by {s['ots_calendars']} calendars")
    return alerts


def read_forecast(path: Path) -> pd.DataFrame:
    fc = pd.read_csv(path)
    for c in ("event_ts", "issued_ts", "inputs_available_max"):
        fc[c] = pd.to_datetime(fc[c], utc=True)
    fc["delivery_date"] = pd.to_datetime(fc["delivery_date"]).dt.date
    return fc


def score_job(log, upgrade: bool = True) -> tuple[list[str], str]:
    """Score on-time forecasts whose prices are complete. Returns (alerts, heartbeat text)."""
    dl = read_log()
    scores_path = LIVE / "scores.csv"
    scored = set(pd.read_csv(scores_path)["file"]) if scores_path.exists() else set()
    actual = asof_prices()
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
    alerts = []
    if upgrade:
        for ots in sorted((LIVE / "forecasts").glob("*/*.csv.ots"))[-14:]:
            csv = ots.with_suffix("")
            try:
                stamp.ots_upgrade(csv, log=log)
            except Exception as e:
                alerts.append(f"ots upgrade {csv.name}: {redact(str(e))[:150]}")
    return alerts, heartbeat(dl, scores_path)


def heartbeat(dl: pd.DataFrame, scores_path: Path) -> str:
    today = berlin_now().date()
    lines = [f"eu_power_desk heartbeat {today}"]
    if len(dl):
        first = min(dl["delivery_date"])
        days = scoring.days_between(first, max(today + timedelta(days=1), max(dl["delivery_date"])))
        on_time = set(dl.loc[dl["on_time"] == True, "delivery_date"])  # noqa: E712
        missed = [d for d in days if d not in on_time]
        lines.append(f"live forecasts since {first}: {len(days) - len(missed)}/{len(days)} on time; "
                     f"missed in the first 14: {len([d for d in missed if d < first + timedelta(days=14)])}")
        last = dl[dl["delivery_date"] == max(dl["delivery_date"])].iloc[-1]
        if last["on_time"] == True:  # noqa: E712
            lines.append(f"{last['delivery_date']}: token {pd.Timestamp(last['first_gen_time']).tz_convert(BERLIN):%H:%M:%S} "
                         f"Berlin, margin {float(last['margin_s']) / 60:.0f} min, {last['zones_complete']}/10 zones")
    if scores_path.exists():
        sc = pd.read_csv(scores_path)
        d = sc["delivery_date"].max()
        mean = sc[sc["delivery_date"] == d].groupby("model")["loss"].mean()
        lines.append(f"CRPS {d}, mean of zones: " + ", ".join(f"{m} {v:.2f}" for m, v in mean.items()))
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
    p.add_argument("job", choices=["prices", "load", "fcr", "forecast", "score"])
    p.add_argument("--day", type=date.fromisoformat, help="delivery day (default: tomorrow, Berlin)")
    p.add_argument("--no-notify", action="store_true", help="log alerts instead of sending them")
    a = p.parse_args()
    log = setup_logging("daily")
    d = a.day or (next_forecast_day() if a.job == "forecast" else tomorrow())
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
