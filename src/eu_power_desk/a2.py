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

Point-in-time: the model for a block of days starting on refit day a is trained only on delivery days whose
price was public before the block's first decision (11:30 on a-1); the panel's features are point-in-time by
construction (features.check_leakage). Each row stores inputs_available_max = the later of its own features'
availability and the latest label it was trained on.

Run: uv run python -m eu_power_desk.a2 [--weather]   (validation window; the test window stays locked)
Writes data/forecasts/a2_validation.parquet and data/scores/a2_validation_* (a2_weather_validation* with --weather).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date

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
             params: dict = PARAMS, with_weather: bool = False) -> tuple[pd.DataFrame, list]:
    """A2 forecasts for one zone from its panel rows; `avail` maps delivery_date -> label availability."""
    inputs, name = (WX_INPUTS, "A2_WX") if with_weather else (INPUTS, "A2")
    panel = panel.sort_values(["delivery_date", "event_ts"], ignore_index=True)
    label_ts = panel["delivery_date"].map(avail)
    labelled = panel["y"].notna() & label_ts.notna() & (panel["delivery_date"] >= FIRST_DAY)
    refits = refit_days(days)
    rows, skipped = [], []
    for a, nxt in zip(refits, [*refits[1:], date.max]):
        block = [d for d in days if a <= d < nxt]
        keep = labelled & (label_ts < decision_ts(a))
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
        workers: int | None = None, with_weather: bool = False) -> tuple[pd.DataFrame, list]:
    """A2 for every zone in the panel (one process per zone). Returns (forecasts, skipped)."""
    scoring.assert_test_locked(days)
    features.check_leakage(panel)
    avail = label_availability(prices)
    zones = sorted(panel["zone"].unique())
    jobs = [(z, panel[panel["zone"] == z], avail.loc[z], days, params, with_weather) for z in zones]
    workers = workers or min(len(zones), os.cpu_count() or 1)
    if workers == 1:
        results = [_zone_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_zone_job, jobs))
    fc = pd.concat([r[0] for r in results if len(r[0])], ignore_index=True)
    return fc, [s for r in results for s in r[1]]


def main() -> None:
    p = argparse.ArgumentParser(description="A2 LightGBM-q on validation")
    p.add_argument("--weather", action="store_true", help="add the zone weather features (model A2_WX)")
    wx = p.parse_args().weather
    name, stem = ("A2_WX", "a2_weather_validation") if wx else ("A2", "a2_validation")
    log = setup_logging("a2")
    days = scoring.days_between(*scoring.VALIDATION)
    panel = features.load(("train", "validation"), "DA", with_weather=wx)
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    prices = prices[prices["delivery_date"] <= days[-1]]
    fc, skipped = run(panel, prices, days, with_weather=wx)
    write_parquet(fc, OUT / f"{stem}.parquet")
    problems = a1.checks(fc, days, panel["zone"].nunique())

    refs = list(a0.REFERENCES)
    others = [pd.read_parquet(OUT / "a0_validation.parquet").query("model in @refs")]
    if (OUT / "a1_validation.parquet").exists():
        others.append(pd.read_parquet(OUT / "a1_validation.parquet"))
        refs.append("A1")
    if wx:
        others.append(pd.read_parquet(OUT / "a2_validation.parquet"))
        refs.append("A2")
    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(pd.concat([*others, fc], ignore_index=True), actual, days, references=refs)
    for part in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[part], DATA / "scores" / f"{stem}_{part}.parquet")

    pd.set_option("display.width", 250)
    log.info("REPORT %s LightGBM-q validation %s .. %s: %d rows, %d zone-days, refits %s, skipped %d %s",
             name, days[0], days[-1], len(fc), fc.groupby(["zone", "delivery_date"]).ngroups, refit_days(days),
             len(skipped), skipped[:5])
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    log.info("REPORT CRPS, skill vs %s, coverage:\n%s", " / ".join(refs),
             res["summary"].round(3).to_string(index=False))
    log.info("REPORT DM / GW vs each reference:\n%s",
             res["tests"][res["tests"]["model"] == name].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    if wx:
        effect = scoring.compare(res["daily"], "A2_WX", "A2")
        write_parquet(effect, DATA / "scores" / f"{stem}_effect.parquet")
        log.info("REPORT does weather help (A2_WX vs A2, one-sided DM, Holm over zones):\n%s",
                 effect.round(4).to_string(index=False))
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()
