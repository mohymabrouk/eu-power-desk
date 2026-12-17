"""The morning weather forecasts: A2_WX (jobs fit-wx, forecast-wx and seed-wx of daily.py) and A4_WX (job forecast-c3).

The model of `a2.py --weather` (LightGBM quantiles on lagged prices, calendar and the zone weather of the 00z D-1 ECMWF
run), trained and applied outside the backtest. It is issued between the arrival of that run and 11:30 on D-1, next to
the 14:22 forecast, which stays the fallback. If the run does not arrive there is no weather forecast for D: the older
12z run is never used in its place.

Point in time
- A run is used only complete (60 checked messages). For the forecast its availability is the later of the bucket's
  timeCreated (the backtest's rule) and the time this machine had fetched it. Training rows follow the backtest's rule.
- Prices come from daily.asof_prices(decision), so nothing seen later enters, neither as input nor as label.
- The PCA is the stored one (data/weather/pca.parquet) and is never fitted here. A model works only with the PCA it was
  trained on; training stops if panel_weather.parquet was built with another one.
- The test window (scoring.TEST) is locked. Training rows are train + validation from features.load and delivery days
  from LIVE_FROM on; refuse_test_days checks every training set. Prices of late November enter only as lags.

Models: one refit for the first live day and one for every first of a month (a2's rule), in
data/models/a2_wx/<refit day>/: one gzipped JSON list of 21 LightGBM text models per zone, and meta.json (training days,
rows, label availability, PCA, parameters, hashes), written last: a folder without it is not a model.

A4_WX (Chronos-3 small with the zone weather, the headline model of the pre-registration) needs no fit, PCA model or
calibration: forecast_chronos gives it the inputs of its backtest, the last 85 days of prices and, for each of them, the
weather of the run that day's own decision had. This context may lie in the test window, as the prices A3_NOCOV reads
every day do: nothing is trained on it or chosen with it.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import a2, a3, features, scoring, weather
from .common import DATA, DECISIONS, Fetcher, now_utc, redact, stage_runs, write_bytes_atomic
from .features import decision_ts
from .scoring import QCOLS

MODEL, CHRONOS = "A2_WX", "A4_WX"
LIVE_FROM = scoring.TEST[1] + timedelta(days=1)  # first delivery day after the locked test window
MODELS = DATA / "models" / "a2_wx"
VALIDATION_FC = DATA / "forecasts" / "a2_weather_validation.parquet"
PARAMS = a2.PARAMS  # one thread per model
WORKERS = 5  # zones fitted at once: 10 zones take two rounds with 5 as with 6, and one core stays free
FIT_TIME = pd.Timedelta(minutes=12)  # a refit takes ~4 min on the server, the forecast ~2; with less left, don't start
SEED_DAYS = 100  # validation days in the calibration history: more than recal.WINDOW (91) on their own
NO_LOAD = pd.DataFrame({  # A2_WX has no load input, features.build wants the table
    "zone": pd.Series(dtype=str), "event_ts": pd.Series(dtype="datetime64[us, UTC]"),
    "resolution_min": pd.Series(dtype=int), "load_mw": pd.Series(dtype=float),
    "available_ts_rule": pd.Series(dtype="datetime64[us, UTC]"), "pit_quality": pd.Series(dtype=object)})


# ---------------------------------------------------------------- weather runs

def fetch(delivery: date, stage: str, log) -> str:
    """Download one run into the store ecmwf.py's backfill writes. Returns what is wrong with it ('' = nothing)."""
    from . import ecmwf  # needs eccodes: only where a run is really fetched

    _, run_date, cycle, steps, _ = next(r for r in stage_runs(delivery) if r[0] == stage)
    f = Fetcher("gcs", log, min_interval=0.25, max_tries=4, timeout=30.0)
    missing = ecmwf.missing_files(f, run_date, cycle, steps)
    if missing:
        return f"{len(missing)} of {2 * len(steps)} files not in the bucket"
    return "; ".join(ecmwf.store_run(f, stage, run_date, cycle, steps, log)[2])


def get_run(delivery: date, stage: str, log) -> dict:
    """weather.run_info of a run, fetched first unless it is on disk complete. If it cannot be completed now,
    complete is False and problem says why; nothing is marked as done, the next attempt fetches it again."""
    run = weather.run_info(DATA, delivery, stage)
    if run["complete"]:
        return run
    try:
        problem = fetch(delivery, stage, log)
    except Exception as e:  # bucket or network down: the timer tries again
        problem = redact(f"{type(e).__name__}: {e}")[:200]
    run = weather.run_info(DATA, delivery, stage)
    if problem:
        log.warning("%s run for %s: %s", stage, delivery, problem)
    return run if run["complete"] else {**run, "problem": problem or run["problem"]}


def catch_up(last: date, log) -> list[str]:
    """Fetch every run of both stages still missing for delivery days LIVE_FROM .. last (the next refits need the 00z
    runs, an FCR-stage model would need the 12z runs). Returns the runs that could not be completed."""
    bad = []
    for d in scoring.days_between(LIVE_FROM, last):
        for stage in DECISIONS:
            run = get_run(d, stage, log)
            if not run["complete"]:
                bad.append(f"{run['run_date']} {run['cycle']:02d}z: {run['problem']}")
    return bad


# ---------------------------------------------------------------- training rows

def refuse_test_days(df: pd.DataFrame, what: str) -> None:
    """The test window stays locked for this model, stamped pre-registration or not."""
    hit = df["delivery_date"].between(*scoring.TEST)
    if hit.any():
        raise RuntimeError(f"{what}: {int(hit.sum())} rows from the locked test window "
                           f"({df.loc[hit, 'delivery_date'].min()} .. {df.loc[hit, 'delivery_date'].max()})")


def live_panel(prices: pd.DataFrame, days: list[date], table: pd.DataFrame) -> pd.DataFrame:
    """Feature rows (DA stage, with weather) for delivery days outside the panel files."""
    recent = prices[prices["delivery_date"].between(days[0] - timedelta(days=max(features.PRICE_LAGS)), days[-1])]
    return features.add_weather(features.build(recent, NO_LOAD, days, stages=("DA",)), table)


def training_panel(prices: pd.DataFrame, last: date) -> tuple[pd.DataFrame, str]:
    """(train + validation rows and delivery days LIVE_FROM .. last, pca_id), all weather from the stored PCA."""
    hist = features.load(("train", "validation"), "DA", with_weather=True)
    refuse_test_days(hist, "weather panel")
    days = scoring.days_between(LIVE_FROM, last)
    check = weather.run_info(DATA, hist.loc[hist["nwp_run"] == "DA", "delivery_date"].max(), "DA")
    if not check["complete"]:
        raise RuntimeError(f"the {check['run_date']} run is needed to check the panel's PCA: {check['problem']}")
    runs = [r for r in (weather.run_info(DATA, d, "DA") for d in days) if r["complete"]]
    table, pca_id = weather.stored_slots(DATA, [check, *runs])

    # The panel file does not say which PCA it was built with: recompute its last day with the stored one.
    key = ["zone", "event_ts"]
    old = hist[hist["delivery_date"] == check["delivery_date"]].set_index(key)[weather.FEATURES]
    new = table.set_index(key)[weather.FEATURES].reindex(old.index)
    if not np.allclose(old, new, rtol=1e-4, atol=1e-3):
        raise RuntimeError(f"panel_weather.parquet does not match the stored PCA {pca_id}: run features.py again")

    return pd.concat([hist, live_panel(prices, days, table)], ignore_index=True) if days else hist, pca_id


# ---------------------------------------------------------------- monthly model

def _fit_zone(job) -> tuple[str, dict]:
    zone, train, path, params = job
    models = a2.fit(train, params, inputs=a2.WX_INPUTS)
    blob = gzip.compress(json.dumps([m.booster_.model_to_string() for m in models]).encode(), mtime=0)
    write_bytes_atomic(path, blob)
    return zone, {"rows": len(train), "first_day": str(train["delivery_date"].min()),
                  "last_day": str(train["delivery_date"].max()),
                  "label_available_max": train["label_ts"].max().isoformat(), "sha256": hashlib.sha256(blob).hexdigest()}


def fit_month(d: date, prices: pd.DataFrame, log) -> dict:
    """Train every zone for refit day d on the labels public before d's decision, save the models; returns meta."""
    started = now_utc()
    panel, pca_id = training_panel(prices, d - timedelta(days=1))
    panel = panel.merge(a2.label_availability(prices).rename("label_ts"), on=["zone", "delivery_date"], how="left")
    train = panel[panel["y"].notna() & (panel["label_ts"] < decision_ts(d))]
    refuse_test_days(train, "training labels")
    out = MODELS / str(d)
    (out / "meta.json").unlink(missing_ok=True)
    need = [*a2.WX_INPUTS, "y", "delivery_date", "label_ts"]
    jobs = [(z, g.sort_values(["delivery_date", "event_ts"])[need], out / f"{z}.json.gz", PARAMS)
            for z, g in train.groupby("zone")]
    if WORKERS == 1:
        zones = dict(map(_fit_zone, jobs))
    else:
        with ProcessPoolExecutor(max_workers=WORKERS) as ex:
            zones = dict(ex.map(_fit_zone, jobs))
    live = sorted(train.loc[train["delivery_date"] >= LIVE_FROM, "delivery_date"].unique())
    code = {m.__name__.split(".")[-1]: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (a2, features, weather)} | {"live_weather": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    meta = {"model": MODEL, "refit_day": str(d), "fitted_ts": now_utc().isoformat(), "pca_id": pca_id,
            "inputs": a2.WX_INPUTS, "params": PARAMS, "lightgbm": lgb.__version__, "code_sha256": code,
            "live_training_days": [str(x) for x in live], "zones": zones}
    write_bytes_atomic(out / "meta.json", json.dumps(meta, indent=1).encode())
    log.info("REPORT fit-wx %s: %d zones, %d rows, %s .. %s (%d live days), labels public by %s, PCA %s, %.0f s", d,
             len(zones), len(train), train["delivery_date"].min(), train["delivery_date"].max(), len(live),
             train["label_ts"].max(), pca_id, (now_utc() - started).total_seconds())
    return meta


def find_model(d: date, pca_id: str) -> dict | None:
    """meta of the newest model trained for a refit day up to d, on this PCA."""
    for path in sorted(MODELS.glob("*/meta.json"), reverse=True):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["refit_day"] <= str(d) and meta["pca_id"] == pca_id:
            return meta
    return None


def month_model(d: date, prices: pd.DataFrame, log, time_left: pd.Timedelta | None = None) -> tuple[dict | None, list[str]]:
    """(the model for delivery day d, alerts). The month's model if there is one, else a refit for d. If that fails, or
    time_left is too short for it, the newest older model, else None; never without an alert."""
    pca_id = pd.read_parquet(DATA / "weather" / "pca.parquet", columns=["pca_id"])["pca_id"].iloc[0]
    meta = find_model(d, pca_id)
    if meta and meta["refit_day"] >= str(d.replace(day=1)):
        return meta, []
    if time_left is not None and time_left < FIT_TIME:
        why = "too close to the decision to fit one"
    else:
        try:
            return fit_month(d, prices, log), []
        except Exception as e:
            log.error("fit-wx %s failed:\n%s", d, redact(traceback.format_exc()))
            why = f"the fit failed ({redact(f'{type(e).__name__}: {e}')[:200]})"
    return meta, [f"fit-wx {d}: no {MODEL} model for this month, {why}; "
                  + (f"using the one of {meta['refit_day']}" if meta else "and there is no older one")]


# ---------------------------------------------------------------- forecasts

def fresh_slots(run: dict) -> tuple[pd.DataFrame, str]:
    """(weather rows of D's own run, pca_id): plausible values only, and available once this machine had fetched them."""
    table, pca_id = weather.stored_slots(DATA, [run])
    bad = [v for v, (lo, hi) in weather.RANGES.items() if not table[v].between(lo, hi).all()]
    if bad or table.empty:
        raise RuntimeError(f"weather of the {run['run_date']} run is missing or implausible: {bad or 'no rows'}")
    table["available_ts"] = table[["available_ts", "ingested_ts"]].max(axis=1)  # ours only once it was fetched
    return table, pca_id


def need_weather(rows: pd.DataFrame, run: dict) -> None:
    if rows["nwp_missing"].any():
        raise RuntimeError(f"the {run['run_date']} run was not here before the decision "
                           f"(published {run['available_ts']}, fetched {run['ingested_ts']})")


def forecast_chronos(d: date, run: dict, prices: pd.DataFrame, pipeline) -> tuple[pd.DataFrame, list]:
    """(A4_WX rows for delivery day d, zones skipped for want of D-1 prices) from a complete 00z run."""
    days = scoring.days_between(d - timedelta(days=a3.CONTEXT // 96 + 1), d)
    past = [weather.run_info(DATA, x, stage) for x in days[:-1] for stage in DECISIONS]
    past = [r for r in past if r["complete"]]
    tables = [fresh_slots(run)[0], *([weather.stored_slots(DATA, past)[0]] if past else [])]
    panel = live_panel(prices, days, pd.concat(tables, ignore_index=True))
    need_weather(panel[panel["delivery_date"] == d], run)
    fc, skipped = a3.run(prices[prices["delivery_date"] >= days[0]], [d], pipeline, CHRONOS, with_covariates=False,
                         weather=panel)
    if fc.empty:
        raise RuntimeError(f"no zone has the prices of {d - timedelta(days=1)}")
    return fc, skipped


def forecast(d: date, run: dict, meta: dict, prices: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(raw A2_WX rows for delivery day d in a2's layout, zones without D-1 prices) from a complete 00z run."""
    table, pca_id = fresh_slots(run)
    if pca_id != meta["pca_id"]:
        raise RuntimeError(f"model of {meta['refit_day']} was trained on PCA {meta['pca_id']}, stored is {pca_id}")
    panel = live_panel(prices, [d], table)
    need_weather(panel, run)
    rows = []
    for z, r in panel.groupby("zone"):
        if z not in meta["zones"] or r[a2.PRICE_INPUTS].isna().all().all():
            continue
        texts = json.loads(gzip.decompress((MODELS / meta["refit_day"] / f"{z}.json.gz").read_bytes()))
        q = a2.predict([lgb.Booster(model_str=t) for t in texts], r, meta["inputs"])
        last_label = pd.Timestamp(meta["zones"][z]["label_available_max"])
        used = r[["avail_prices", "avail_nwp"]].max(axis=1).clip(lower=last_label)
        rows.append(pd.concat([pd.DataFrame({
            "model": MODEL, "zone": z, "delivery_date": d, "event_ts": r["event_ts"], "issued_ts": r["decision_ts"],
            "inputs_available_max": used}), pd.DataFrame(q, columns=QCOLS, index=r.index)], axis=1))
    if not rows:
        raise RuntimeError("no zone has both a model and prices")
    return scoring.clip_to_limits(pd.concat(rows, ignore_index=True)), sorted(panel.loc[panel["p_d1"].isna(), "zone"].unique())


def calibrate(raw: pd.DataFrame, history: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """recal.apply on one day's raw forecast; history = the raw forecasts of earlier days (daily.wx_history)."""
    from . import recal  # a problem there must cost the calibrated model only

    d = raw["delivery_date"].iloc[0]
    fc = pd.concat([history[raw.columns], raw], ignore_index=True)
    refuse_test_days(fc, "calibration history")
    cal = recal.apply(fc, prices[prices["delivery_date"].isin(set(fc["delivery_date"]))], [d])
    if cal.empty:
        raise RuntimeError(f"no calibrated forecast: {fc['delivery_date'].nunique() - 1} past days in the history")
    scoring.check_quantiles(cal[QCOLS])
    if (cal["inputs_available_max"] >= cal["issued_ts"]).any():
        raise features.LeakageError("the calibration used a price published after the decision")
    return cal[raw.columns]


def backfill(prices: pd.DataFrame, last: date) -> pd.DataFrame:
    """Raw A2_WX forecasts for delivery days LIVE_FROM .. last as a2's backtest makes them: out of sample, refits on
    LIVE_FROM and every first of a month. Made afterwards, so they are history for the calibration, not live forecasts.
    Days without a 00z run on time are left out, as the live job would."""
    panel, _ = training_panel(prices, last)
    live = panel["delivery_date"] >= LIVE_FROM
    days = sorted(panel.loc[live & ~panel["nwp_missing"].astype(bool), "delivery_date"].unique())
    return a2.run(panel, prices, days, PARAMS, WORKERS, with_weather=True, hole=scoring.TEST)[0]
