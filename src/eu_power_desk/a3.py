"""A3: Chronos-2 zero-shot (research spec, section 4, arm A3). Its input building and run loop also serve A4 (a4.py,
Chronos-3), so both models see identical covariates.

- amazon/chronos-2 (120M parameters, Ansari et al. 2025), pinned to REVISION, on CPU; no fitting. Its native
  quantile levels are G21, so no interpolation;
- one series per zone on the real quarter-hour (UTC) axis; hourly-era prices (before 2025-10-01) repeat over
  their four quarter-hours. The context is the last CONTEXT steps up to 24:00 of D-1 (8192 = 85 days, the
  model's maximum), built only from prices public before 11:30 on D-1; the horizon is D's 92 / 96 / 100
  quarter-hours (no gap: D-1's prices are public on D-2 at 13:00);
- stage="FCR": the same forecast for the 07:30 decision. The prices it may use are the same, the weather is that of the
  FCR-stage panel (the 12z run of D-2);
- a day is skipped when D-1 is not fully public by the decision (the context must end at 24:00 D-1);
- each day is forecast on its own: several days go through the model in one batch, but Chronos-2 shares information
  only within one input (cross_learning is off by default; on, a later day's context would show the day's own prices).

Arms (ARMS): which covariates, known in the past and for D, join the price
- A3_NOCOV: none. A3: the calendar = the Berlin clock slot (0..95), the weekday (categorical) and the zone's holiday
  flag. A3_WX: the zone's weather means (weather.VARS). A3_WXT: both. No load forecast (its times are not
  point-in-time) and no PCA scores.
- Past weather of a day p < D is the forecast that was p's own DA input (the run picked by features for p's decision),
  not an observation and not a newer run: past and future covariates are the same kind of quantity, and every value
  was public before p's decision. The panel has passed features.check_leakage; inputs_available_max counts the runs.
- Missing weather (no run on time) stays NaN. The model masks NaN: a covariate patch of 16 quarter-hours with no value
  is hidden from the attention, and a NaN future means "not known ahead". So a D without a run is still forecast, from
  prices and past weather only, under the same model name (as A2_WX does). None of the validation and warm-up days or
  their contexts lacks a run.

Run: uv run python -m eu_power_desk.a3 [--weather] [--warmup] [--models M ...]   (validation; the test window stays
locked). Without --weather A3 and A3_NOCOV (~65 min on 8 cores: 51 + 14), with it A3_WX and A3_WXT.
Writes data/forecasts/a3[_weather]_validation.parquet and data/scores/a3[_weather]_validation_*.
--warmup: scoring.WARMUP only -> data/forecasts/a3[_weather]_warmup.parquet (past errors for recal.py, the battery;
not scored): A3_NOCOV, or A3_WX with --weather, or the arms named in --models.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import a0, a1, calendars, features, scoring
from .common import BERLIN, DATA, setup_logging, write_parquet
from .features import decision_ts, slots, target_index, to_quarter_hours
from .scoring import G21, QCOLS
from .weather import VARS

MODEL = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"  # Hugging Face commit, checked 2026-12-14
CONTEXT = 8192  # quarter-hours of context (85 days), the model's maximum
BATCH = 64  # series per forward pass, covariates included: for memory only, the forecasts do not depend on it
STEP = pd.Timedelta(minutes=15)
OUT = DATA / "forecasts"
ARMS = {"A3": (True, False), "A3_NOCOV": (False, False),  # model -> (calendar covariates, weather covariates)
        "A3_WX": (False, True), "A3_WXT": (True, True)}
STORED = {"A1": "a1", "A1_WX": "a1_weather", "A2": "a2", "A3_NOCOV": "a3", "A3_WX": "a3_weather"}  # for comparisons:
# model -> data/forecasts/<stem>_validation.parquet


def load_weights(cls, model: str, revision: str, local_only: bool = False):
    """A Chronos pipeline from the pinned Hugging Face commit (cached after the first download), all CPU cores (a GPU if
    there is one). With local_only, never touches the network (raises if the weights are not cached)."""
    import torch
    from huggingface_hub import snapshot_download
    torch.set_num_threads(os.cpu_count() or 1)
    path = snapshot_download(model, revision=revision, local_files_only=local_only)
    return cls.from_pretrained(path, device_map="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32)


def load_pipeline(local_only: bool = False):
    """Chronos-2 (~0.5 GB of weights)."""
    from chronos import Chronos2Pipeline
    return load_weights(Chronos2Pipeline, MODEL, REVISION, local_only)


def covariates(idx: pd.DatetimeIndex, holidays: set[date]) -> dict[str, np.ndarray]:
    local = idx.tz_convert(BERLIN)
    return {"slot": slots(idx).astype(float),
            "weekday": np.asarray(local.day_of_week).astype(str),
            "holiday": np.asarray([d in holidays for d in local.date], dtype=float)}


def series(prices: pd.DataFrame) -> pd.DataFrame:
    """One zone's prices as quarter-hour rows (price, available_ts) indexed by event_ts."""
    q = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh", "available_ts"]])
    return q.drop_duplicates("event_ts", keep="last").set_index("event_ts").sort_index()


def model_input(q: pd.DataFrame, d: date, holidays: set[date], context: int = CONTEXT, with_covariates=True,
                wx: pd.DataFrame | None = None, stage: str = "DA"):
    """The input for delivery day d, or None if D-1 is not fully public by the decision of this stage.

    wx: one zone's weather (VARS, avail_nwp) indexed by event_ts. Returns (input dict, target index, latest
    available_ts used)."""
    known = q[q["available_ts"] < decision_ts(d, stage)]
    if not target_index(d - timedelta(days=1)).isin(known.index).all():
        return None
    idx = target_index(d)
    grid = pd.date_range(end=idx[0] - STEP, periods=context, freq=STEP)
    ctx = known.reindex(grid)
    item, used = {"target": ctx["price_eur_mwh"].to_numpy(dtype=float)}, ctx["available_ts"].max()
    past, future = (covariates(grid, holidays), covariates(idx, holidays)) if with_covariates else ({}, {})
    if wx is not None:
        wx = wx[wx["avail_nwp"] < decision_ts(d, stage)]  # days without a run compare False and stay NaN
        for part, steps in ((past, grid), (future, idx)):
            w = wx.reindex(steps)
            part.update({v: w[v].to_numpy(dtype=float) for v in VARS})
            used = max(used, w["avail_nwp"].max()) if w["avail_nwp"].notna().any() else used
    if past:
        item |= {"past_covariates": past, "future_covariates": future}
    return item, idx, used


def run_zone(zone: str, prices: pd.DataFrame, holidays: set[date], days: list[date], pipeline,
             model: str = "A3", with_covariates: bool = True, context: int = CONTEXT,
             wx: pd.DataFrame | None = None, stage: str = "DA") -> tuple[pd.DataFrame, list]:
    q = series(prices)
    todo, skipped = [], []
    for d in days:
        x = model_input(q, d, holidays, context, with_covariates, wx, stage)
        if x is None:
            skipped.append((zone, d))
        else:
            todo.append((d, *x))
    rows = []
    for n in sorted({len(t[2]) for t in todo}):  # one call per horizon length (92 / 96 / 100)
        group = [t for t in todo if len(t[2]) == n]
        preds = pipeline.predict([t[1] for t in group], prediction_length=n, batch_size=BATCH)
        levels = [list(pipeline.quantiles).index(t) for t in G21]
        for (d, _, idx, used), p in zip(group, preds):
            qs = np.sort(np.asarray(p, dtype=float)[0][levels].T, axis=1)  # (n, 21)
            r = pd.DataFrame(qs, columns=QCOLS)
            r.insert(0, "model", model)
            r.insert(1, "zone", zone)
            r.insert(2, "delivery_date", d)
            r.insert(3, "event_ts", idx)
            r.insert(4, "issued_ts", decision_ts(d, stage))
            r.insert(5, "inputs_available_max", used)
            rows.append(r)
    fc = pd.concat(rows, ignore_index=True).sort_values(["delivery_date", "event_ts"], ignore_index=True) \
        if rows else pd.DataFrame()
    return fc, skipped


def run(prices: pd.DataFrame, days: list[date], pipeline=None, model: str = "A3", with_covariates: bool = True,
        context: int = CONTEXT, weather: pd.DataFrame | None = None, stage: str = "DA") -> tuple[pd.DataFrame, list]:
    """One arm for every zone in `prices`. with_covariates: the calendar; weather: this stage's panel rows
    (features.load(stage=stage, with_weather=True)) to add the zone's weather. Returns (forecasts, skipped)."""
    scoring.assert_test_locked(days)
    if weather is not None:
        features.check_leakage(weather)
        if set(weather["stage"]) != {stage}:
            raise ValueError(f"weather panel stages {set(weather['stage'])}, expected {stage}")
    pipeline = pipeline or load_pipeline()
    zones = sorted(prices["zone"].unique())
    cal = calendars.build(min(prices["delivery_date"]), max(days))
    out, skipped = [], []
    for z in zones:
        hol = set(cal.loc[(cal["zone"] == z) & cal["is_holiday"], "delivery_date"])
        wx = None if weather is None else weather[weather["zone"] == z].set_index("event_ts")[[*VARS, "avail_nwp"]]
        fc, s = run_zone(z, prices[prices["zone"] == z], hol, days, pipeline, model, with_covariates, context, wx, stage)
        out.append(fc)
        skipped += s
    out = [f for f in out if len(f)]
    return (scoring.clip_to_limits(pd.concat(out, ignore_index=True)) if out else pd.DataFrame()), skipped


# ---------------------------------------------------------------- validation runs (shared with a4.py)

def backtest(arms: dict[str, tuple[bool, bool]], pipeline, stem: str, warmup: bool, log, setup: str,
             others: list[str] = (), refs: list[str] = (), pairs: list[tuple[str, str]] = (), stage: str = "DA",
             zones: list[str] | None = None) -> None:
    """Forecast every arm (model -> (calendar, weather)) on validation (or scoring.WARMUP), check and write
    data/forecasts/<stem>_{validation,warmup}.parquet, then score it. zones: all unless given. Stage FCR is not scored
    (it is an input of the battery, no arm of the price tests).

    others: stored models to score next to the arms; refs: those among them (after A0's floors) every arm is tested
    against; pairs: (model, reference) for the pooled DM and Holm over zones. Stored tables that do not exist yet are
    left out and logged. The table is written after every arm, so a crash keeps the finished ones."""
    days = scoring.days_between(*(scoring.WARMUP if warmup else scoring.VALIDATION))
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    prices = prices[prices["delivery_date"] <= days[-1]]  # nothing after the window is needed (or allowed)
    prices = prices[prices["zone"].isin(zones)] if zones else prices
    panel = None
    if any(wx for _, wx in arms.values()):
        panel = features.load(("train", "validation"), stage, with_weather=True)
        panel = panel.loc[panel["delivery_date"] <= days[-1],
                          ["zone", "stage", "delivery_date", "event_ts", "decision_ts", *VARS, "avail_nwp"]]
    zones, what = sorted(prices["zone"].unique()), "warmup" if warmup else "validation"
    fcs, problems = [], []
    for model, (cal, wx) in arms.items():
        parts, skipped, t0 = [], [], time.time()
        for z in zones:
            t = time.time()
            part, s = run(prices[prices["zone"] == z], days, pipeline, model, cal,
                          weather=panel[panel["zone"] == z] if wx else None, stage=stage)
            parts.append(part)
            skipped += s
            log.info("%s %s: %d days, %.0f s", model, z, len(days) - len(s), time.time() - t)
        fc = pd.concat(parts, ignore_index=True)
        log.info("REPORT %s: %d rows, %d zone-days, skipped %d %s, %.0f s", model, len(fc),
                 fc.groupby(["zone", "delivery_date"]).ngroups, len(skipped), skipped[:5], time.time() - t0)
        problems += [f"{model}: {p}" for p in a1.checks(fc, days, len(zones))]
        fcs.append(fc)
        write_parquet(pd.concat(fcs, ignore_index=True), OUT / f"{stem}_{what}.parquet")
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))
    if warmup or stage != "DA":
        return

    tables = [pd.read_parquet(OUT / "a0_validation.parquet", filters=[("model", "in", a0.REFERENCES)])]
    missing = []
    for m in others:
        path = OUT / f"{STORED[m]}_validation.parquet"
        t = pd.read_parquet(path, filters=[("model", "==", m)]) if path.exists() else []
        tables.append(t) if len(t) else missing.append(m)
    if missing:
        log.info("REPORT not compared, no stored forecasts: %s", missing)
    refs = [*a0.REFERENCES, *(r for r in refs if r not in missing)]
    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(pd.concat([*tables, *fcs], ignore_index=True), actual, days, references=refs)
    for name in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[name], DATA / "scores" / f"{stem}_validation_{name}.parquet")

    pd.set_option("display.width", 250)
    log.info("REPORT %s, context %d, validation %s .. %s", setup, CONTEXT, days[0], days[-1])
    log.info("REPORT CRPS, skill vs %s, coverage:\n%s", " / ".join(refs),
             res["summary"].round(3).to_string(index=False))
    log.info("REPORT mean CRPS over the zones:\n%s",
             res["summary"].groupby("model")["crps"].mean().sort_values().round(3).to_string())
    log.info("REPORT DM / GW vs each reference:\n%s",
             res["tests"][res["tests"]["model"].isin(arms)].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    pairs = [(m, r) for m, r in pairs if r not in missing]
    if pairs:
        effect = pd.concat([scoring.compare(res["daily"], m, r) for m, r in pairs], ignore_index=True)
        write_parquet(effect, DATA / "scores" / f"{stem}_validation_effect.parquet")
        log.info("REPORT %s (one-sided DM, Holm over zones):\n%s", ", ".join(f"{m} vs {r}" for m, r in pairs),
                 effect.round(4).to_string(index=False))


def pick_arms(parser: argparse.ArgumentParser, args: argparse.Namespace, table: list[str], warmup: list[str]) -> list:
    """The arms of one run: a validation table always holds all of its arms; a warm-up one those asked for."""
    if args.models and not args.warmup:
        parser.error("--models needs --warmup (a validation table holds all its arms)")
    if not set(args.models or []) <= set(table):
        parser.error(f"--models must be among {table}")
    return (args.models or warmup) if args.warmup else table


def main() -> None:
    p = argparse.ArgumentParser(description="A3 Chronos-2 zero-shot on validation")
    p.add_argument("--weather", action="store_true", help="the arms with weather covariates (A3_WX, A3_WXT) only")
    p.add_argument("--warmup", action="store_true", help="forecast scoring.WARMUP instead of validation (not scored)")
    p.add_argument("--models", nargs="+", help="with --warmup: the arms to run")
    args = p.parse_args()
    table = [m for m, (_, wx) in ARMS.items() if wx == args.weather]
    arms = pick_arms(p, args, table, ["A3_WX"] if args.weather else ["A3_NOCOV"])
    if args.weather:
        others = refs = ["A1", "A1_WX", "A3_NOCOV"]
        pairs = [(m, r) for m in table for r in ("A3_NOCOV", "A1_WX")] + [("A3_WXT", "A3_WX")]
    else:
        others, refs, pairs = ["A1", "A2"], ["A1"], []
    backtest({m: ARMS[m] for m in arms}, load_pipeline(), "a3_weather" if args.weather else "a3", args.warmup,
             setup_logging("a3"), f"A3 Chronos-2 zero-shot ({MODEL}@{REVISION[:8]})", others, refs, pairs)


if __name__ == "__main__":
    main()
