"""A2: LightGBM quantile regression on the point-in-time feature panel (research spec, section 4, arm A2).

- one LightGBM per zone and level of G21 (objective 'quantile'), 21 models; the quantiles are then sorted
  (monotone rearrangement);
- inputs: the panel's price features (same-slot prices of D-1, D-2, D-3, D-7; min, max and mean of D-1) and
  calendar (slot = quarter-hour index, weekday, holiday, DST flag, res_flag). No load forecast: its backfilled
  times are not point-in-time, so the main backtest leaves it out (as A1 does);
- A2_WX (--weather): the same model with the zone's weather added (weather.FEATURES: zone means and PCA scores of the
  00z D-1 run), everything else unchanged, so A2_WX vs A2 measures what weather adds;
- monthly refit on an expanding window from features.FIRST_DAY (2024-03-07); fixed hyperparameters (PARAMS,
  LightGBM's usual defaults with row subsampling), not tuned. Hourly-era days (before 2025-10-01) enter as four
  equal quarter-hours with res_flag = 60.

Variants of A2_WX (validation only)
- --stage FCR -> A2_WX_FCR: the forecast the FCR bid can use (decision 07:30, weather from the 12z D-2 run), trained
  on the FCR-stage panel. The battery's first stage needs it: the 00z run is not public at 07:30.
- --gap -> A2_WX_GAP: what the live model loses while Mar-Nov 2026 is locked. The same 275-day hole is cut right
  before validation (GAP), so the model trains on 2024-03-07 .. 2024-12-29 plus the validation days as they pass.
  --recent -> A2_WX_RECENT: as many training days as GAP has at the start, but the latest ones (no hole), so GAP vs
  RECENT is staleness and RECENT vs A2_WX is the shorter history.
--warmup forecasts scoring.WARMUP (the four months before validation) the same rolling way: out-of-sample errors that
recal.py and the battery's scenarios can learn from on the first validation days. Nothing is scored there.

Point-in-time: the model for a block of days starting on refit day a is trained only on delivery days whose
price was public before the block's first decision (11:30 on a-1); the panel's features are point-in-time by
construction (features.check_leakage). Each row stores inputs_available_max = the later of its own features'
availability and the latest label it was trained on.

Run: uv run python -m eu_power_desk.a2 [--weather [--stage FCR | --gap | --recent]] [--warmup]
     (validation window; the test window stays locked)
Writes data/forecasts/a2_validation.parquet and data/scores/a2_validation_*; with options a2_weather_validation*,
a2_weather_fcr_validation*, ...; with --warmup only data/forecasts/a2_*warmup.parquet.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import a0, a1, features, scoring, weather
from .common import DATA, setup_logging, write_parquet
from .features import FIRST_DAY, decision_ts
from .scoring import G21, QCOLS

INPUTS = [f for f in features.FEATURES if f != "load_fc"]
WX_INPUTS = [*INPUTS, *weather.FEATURES]
PRICE_INPUTS = features.GROUPS["avail_prices"]
PARAMS = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
          "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.9, "random_state": 0, "n_jobs": 1,
          "deterministic": True, "force_row_wise": True, "verbose": -1}
OUT = DATA / "forecasts"
_hole_days = (scoring.TEST[1] - scoring.TEST[0]).days + 1
GAP = (scoring.VALIDATION[0] - timedelta(days=_hole_days), scoring.VALIDATION[0] - timedelta(days=1))
RECENT_DAYS = (GAP[0] - FIRST_DAY).days


def refit_days(days: list[date]) -> list[date]:
    """The first forecast day and every first of a month after it."""
    return sorted({days[0]} | {d for d in days if d.day == 1})


def label_availability(prices: pd.DataFrame) -> pd.Series:
    """When each delivery day's prices were public: (zone, delivery_date) -> latest available_ts of the day."""
    return prices.groupby(["zone", "delivery_date"])["available_ts"].max()


def fit(train: pd.DataFrame, params: dict = PARAMS, taus=G21, inputs=INPUTS) -> list[lgb.LGBMRegressor]:
    X, y = train[inputs], train["y"].to_numpy(dtype=float)
    return [lgb.LGBMRegressor(objective="quantile", alpha=float(t), **params).fit(X, y) for t in taus]


def predict(models: list[lgb.LGBMRegressor], X: pd.DataFrame, inputs=INPUTS) -> np.ndarray:
    """(rows, 21) quantiles, sorted per row."""
    return np.sort(np.column_stack([m.predict(X[inputs]) for m in models]), axis=1)


def run_zone(zone: str, panel: pd.DataFrame, avail: pd.Series, days: list[date],
             params: dict = PARAMS, with_weather: bool = False, stage: str = "DA", name: str | None = None,
             hole: tuple[date, date] | None = None, train_days: int | None = None) -> tuple[pd.DataFrame, list]:
    """A2 forecasts for one zone from its panel rows; `avail` maps delivery_date -> label availability.
    hole: delivery days (first, last) never trained on; train_days: only the latest so many days before each refit."""
    inputs = WX_INPUTS if with_weather else INPUTS
    name = name or ("A2_WX" if with_weather else "A2")
    panel = panel.sort_values(["delivery_date", "event_ts"], ignore_index=True)
    label_ts = panel["delivery_date"].map(avail)
    labelled = panel["y"].notna() & label_ts.notna() & (panel["delivery_date"] >= FIRST_DAY)
    if hole:
        labelled &= ~panel["delivery_date"].between(*hole)
    refits = refit_days(days)
    rows, skipped = [], []
    for a, nxt in zip(refits, [*refits[1:], date.max]):
        block = [d for d in days if a <= d < nxt]
        keep = labelled & (label_ts < decision_ts(a, stage))
        if train_days:
            keep &= panel["delivery_date"] >= a - timedelta(days=train_days)
        train = panel[keep]
        last_label = label_ts[keep].max()
        models = fit(train, params, inputs=inputs)
        for d in block:
            r = panel[panel["delivery_date"] == d]
            if r.empty or r[PRICE_INPUTS].isna().all().all():
                skipped.append((zone, d))
                continue
            out = pd.DataFrame(predict(models, r, inputs), columns=QCOLS, index=r.index)
            out.insert(0, "model", name)
            out.insert(1, "zone", zone)
            out.insert(2, "delivery_date", d)
            out.insert(3, "event_ts", r["event_ts"])
            out.insert(4, "issued_ts", r["decision_ts"])
            used = r["avail_prices"].fillna(last_label).clip(lower=last_label)
            if with_weather:  # the weather run is usually the latest input
                used = used.where(~(r["avail_nwp"] > used), r["avail_nwp"])
            out.insert(5, "inputs_available_max", used)
            rows.append(out)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), skipped


def _zone_job(args):
    return run_zone(*args)


def run(panel: pd.DataFrame, prices: pd.DataFrame, days: list[date], params: dict = PARAMS,
        workers: int | None = None, with_weather: bool = False, stage: str = "DA", name: str | None = None,
        hole: tuple[date, date] | None = None, train_days: int | None = None) -> tuple[pd.DataFrame, list]:
    """A2 for every zone in the panel of one stage (one process per zone). Returns (forecasts, skipped)."""
    scoring.assert_test_locked(days)
    features.check_leakage(panel)
    avail = label_availability(prices)
    zones = sorted(panel["zone"].unique())
    if set(panel["stage"]) != {stage}:
        raise ValueError(f"panel stages {set(panel['stage'])}, expected {stage}")
    jobs = [(z, panel[panel["zone"] == z], avail.loc[z], days, params, with_weather, stage, name, hole, train_days)
            for z in zones]
    workers = workers or min(len(zones), os.cpu_count() or 1)
    if workers == 1:
        results = [_zone_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_zone_job, jobs))
    fc = scoring.clip_to_limits(pd.concat([r[0] for r in results if len(r[0])], ignore_index=True))
    return fc, [s for r in results for s in r[1]]


def main() -> None:
    p = argparse.ArgumentParser(description="A2 LightGBM-q on validation")
    p.add_argument("--weather", action="store_true", help="add the zone weather features (model A2_WX)")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--stage", choices=["DA", "FCR"], default="DA", help="decision the forecast is made for")
    kind.add_argument("--gap", action="store_true", help="train with a 275-day hole before validation")
    kind.add_argument("--recent", action="store_true", help="train on the latest days only, as many as --gap has")
    p.add_argument("--warmup", action="store_true", help="forecast scoring.WARMUP instead of validation (not scored)")
    a = p.parse_args()
    if not a.weather and (a.stage != "DA" or a.gap or a.recent):
        p.error("--stage FCR, --gap and --recent need --weather")
    wx = a.weather
    suffix = "FCR" if a.stage == "FCR" else "GAP" if a.gap else "RECENT" if a.recent else ""
    name = "_".join(["A2", *(["WX"] if wx else []), *([suffix] if suffix else [])])
    stem = "_".join(["a2", *(["weather"] if wx else []), *([suffix.lower()] if suffix else []),
                     "warmup" if a.warmup else "validation"])
    log = setup_logging("a2")
    days = scoring.days_between(*(scoring.WARMUP if a.warmup else scoring.VALIDATION))
    panel = features.load(("train", "validation"), a.stage, with_weather=wx)
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    prices = prices[prices["delivery_date"] <= days[-1]]
    fc, skipped = run(panel, prices, days, with_weather=wx, stage=a.stage, name=name, hole=GAP if a.gap else None,
                      train_days=RECENT_DAYS if a.recent else None)
    write_parquet(fc, OUT / f"{stem}.parquet")
    problems = a1.checks(fc, days, panel["zone"].nunique())
    log.info("REPORT %s LightGBM-q %s .. %s: %d rows, %d zone-days, refits %s, skipped %d %s",
             name, days[0], days[-1], len(fc), fc.groupby(["zone", "delivery_date"]).ngroups, refit_days(days),
             len(skipped), skipped[:5])
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))
    if a.warmup:
        return

    refs = list(a0.REFERENCES)
    others = [pd.read_parquet(OUT / "a0_validation.parquet").query("model in @refs")]
    if (OUT / "a1_validation.parquet").exists():
        others.append(pd.read_parquet(OUT / "a1_validation.parquet"))
        refs.append("A1")
    if wx:
        others.append(pd.read_parquet(OUT / "a2_validation.parquet"))
        refs.append("A2")
    if suffix:
        others.append(pd.read_parquet(OUT / "a2_weather_validation.parquet"))
        refs.append("A2_WX")
    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(pd.concat([*others, fc], ignore_index=True), actual, days, references=refs)
    for part in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[part], DATA / "scores" / f"{stem}_{part}.parquet")

    pd.set_option("display.width", 250)
    log.info("REPORT CRPS, skill vs %s, coverage:\n%s", " / ".join(refs),
             res["summary"].round(3).to_string(index=False))
    log.info("REPORT DM / GW vs each reference:\n%s",
             res["tests"][res["tests"]["model"] == name].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    if wx:
        pairs = [(name, "A2")] + ([("A2_WX", name)] if suffix else [])  # second row: what the restriction costs
        effect = pd.concat([scoring.compare(res["daily"], m, ref) for m, ref in pairs], ignore_index=True)
        write_parquet(effect, DATA / "scores" / f"{stem}_effect.parquet")
        log.info("REPORT %s (one-sided DM, Holm over zones):\n%s", " and ".join(f"{m} vs {r}" for m, r in pairs),
                 effect.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
