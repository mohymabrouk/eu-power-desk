"""A3: Chronos-2 zero-shot (research spec, section 4, arm A3).

- amazon/chronos-2 (120M parameters, Ansari et al. 2025), pinned to REVISION, on CPU; no fitting. Its native
  quantile levels are G21, so no interpolation;
- one series per zone on the real quarter-hour (UTC) axis; hourly-era prices (before 2025-10-01) repeat over
  their four quarter-hours. The context is the last CONTEXT steps up to 24:00 of D-1 (8192 = 85 days, the
  model's maximum), built only from prices public before 11:30 on D-1; the horizon is D's 92 / 96 / 100
  quarter-hours (no gap: D-1's prices are public on D-2 at 13:00);
- covariates, known in the past and for D: the Berlin clock slot (0..95), the weekday (categorical) and the
  zone's holiday flag. No weather or load yet (identical covariates go to A4 later). A3_NOCOV is the same model
  without covariates (diagnostic: do calendar covariates help?);
- a day is skipped when D-1 is not fully public by the decision (the context must end at 24:00 D-1).

Run: uv run python -m eu_power_desk.a3   (validation window; the test window stays locked; ~65 min on 8 cores:
51 with covariates, 14 without)
Writes data/forecasts/a3_validation.parquet (A3 and A3_NOCOV) and data/scores/a3_validation_*.
--warmup: A3_NOCOV on scoring.WARMUP only -> data/forecasts/a3_warmup.parquet (past errors for recal.py, the battery).
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import a0, a1, calendars, scoring
from .common import BERLIN, DATA, setup_logging, write_parquet
from .features import decision_ts, slots, target_index, to_quarter_hours
from .scoring import G21, QCOLS

MODEL = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"  # Hugging Face commit, checked 2026-12-14
CONTEXT = 8192  # quarter-hours of context (85 days), the model's maximum
BATCH = 256  # series per forward pass, covariates included (the library's default)
STEP = pd.Timedelta(minutes=15)
OUT = DATA / "forecasts"


def load_pipeline(local_only: bool = False):
    """Chronos-2 on CPU, all cores. Downloads the pinned weights (~0.5 GB) into the Hugging Face cache once;
    with local_only, never touches the network (raises if they are not cached)."""
    import torch
    from chronos import Chronos2Pipeline
    from huggingface_hub import snapshot_download
    torch.set_num_threads(os.cpu_count() or 1)
    path = snapshot_download(MODEL, revision=REVISION, local_files_only=local_only)
    return Chronos2Pipeline.from_pretrained(path, device_map="cpu", dtype=torch.float32)


def covariates(idx: pd.DatetimeIndex, holidays: set[date]) -> dict[str, np.ndarray]:
    local = idx.tz_convert(BERLIN)
    return {"slot": slots(idx).astype(float),
            "weekday": np.asarray(local.day_of_week).astype(str),
            "holiday": np.asarray([d in holidays for d in local.date], dtype=float)}


def series(prices: pd.DataFrame) -> pd.DataFrame:
    """One zone's prices as quarter-hour rows (price, available_ts) indexed by event_ts."""
    q = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh", "available_ts"]])
    return q.drop_duplicates("event_ts", keep="last").set_index("event_ts").sort_index()


def model_input(q: pd.DataFrame, d: date, holidays: set[date], context: int = CONTEXT, with_covariates=True):
    """The input for delivery day d, or None if D-1 is not fully public by the decision.

    Returns (input dict, target index, latest available_ts used)."""
    known = q[q["available_ts"] < decision_ts(d)]
    if not target_index(d - timedelta(days=1)).isin(known.index).all():
        return None
    idx = target_index(d)
    grid = pd.date_range(end=idx[0] - STEP, periods=context, freq=STEP)
    ctx = known.reindex(grid)
    item = {"target": ctx["price_eur_mwh"].to_numpy(dtype=float)}
    if with_covariates:
        item["past_covariates"] = covariates(grid, holidays)
        item["future_covariates"] = covariates(idx, holidays)
    return item, idx, ctx["available_ts"].max()


def run_zone(zone: str, prices: pd.DataFrame, holidays: set[date], days: list[date], pipeline,
             model: str = "A3", with_covariates: bool = True, context: int = CONTEXT) -> tuple[pd.DataFrame, list]:
    q = series(prices)
    todo, skipped = [], []
    for d in days:
        x = model_input(q, d, holidays, context, with_covariates)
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
            r.insert(4, "issued_ts", decision_ts(d))
            r.insert(5, "inputs_available_max", used)
            rows.append(r)
    fc = pd.concat(rows, ignore_index=True).sort_values(["delivery_date", "event_ts"], ignore_index=True) \
        if rows else pd.DataFrame()
    return fc, skipped


def run(prices: pd.DataFrame, days: list[date], pipeline=None, model: str = "A3", with_covariates: bool = True,
        context: int = CONTEXT) -> tuple[pd.DataFrame, list]:
    """A3 for every zone. Returns (forecasts, skipped)."""
    scoring.assert_test_locked(days)
    pipeline = pipeline or load_pipeline()
    zones = sorted(prices["zone"].unique())
    cal = calendars.build(min(prices["delivery_date"]), max(days))
    out, skipped = [], []
    for z in zones:
        hol = set(cal.loc[(cal["zone"] == z) & cal["is_holiday"], "delivery_date"])
        fc, s = run_zone(z, prices[prices["zone"] == z], hol, days, pipeline, model, with_covariates, context)
        out.append(fc)
        skipped += s
    out = [f for f in out if len(f)]
    return (scoring.clip_to_limits(pd.concat(out, ignore_index=True)) if out else pd.DataFrame()), skipped


def main() -> None:
    p = argparse.ArgumentParser(description="A3 Chronos-2 zero-shot on validation")
    p.add_argument("--warmup", action="store_true", help="A3_NOCOV on scoring.WARMUP only (not scored)")
    warmup = p.parse_args().warmup
    log = setup_logging("a3")
    days = scoring.days_between(*(scoring.WARMUP if warmup else scoring.VALIDATION))
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    prices = prices[prices["delivery_date"] <= days[-1]]
    pipeline = load_pipeline()
    zones = prices["zone"].nunique()
    fcs, problems, timing = [], [], {}
    for model, cov in (("A3_NOCOV", False),) if warmup else (("A3", True), ("A3_NOCOV", False)):
        t0 = time.time()
        fc, skipped = run(prices, days, pipeline, model, cov)
        timing[model] = round(time.time() - t0)
        log.info("REPORT %s: %d rows, %d zone-days, skipped %d %s, %d s", model, len(fc),
                 fc.groupby(["zone", "delivery_date"]).ngroups, len(skipped), skipped[:5], timing[model])
        problems += [f"{model}: {p}" for p in a1.checks(fc, days, zones)]
        fcs.append(fc)
    fc = pd.concat(fcs, ignore_index=True)
    write_parquet(fc, OUT / f"a3_{'warmup' if warmup else 'validation'}.parquet")
    if warmup:
        log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
        if problems:
            raise SystemExit("forecast contract failed: " + "; ".join(problems))
        return

    refs = list(a0.REFERENCES)
    others = [pd.read_parquet(OUT / "a0_validation.parquet").query("model in @refs")]
    for arm, ref in (("a1", "A1"), ("a2", None)):
        path = OUT / f"{arm}_validation.parquet"
        if path.exists():
            others.append(pd.read_parquet(path))
            refs += [ref] if ref else []
    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(pd.concat([*others, fc], ignore_index=True), actual, days, references=refs)
    for name in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[name], DATA / "scores" / f"a3_validation_{name}.parquet")

    pd.set_option("display.width", 250)
    log.info("REPORT A3 Chronos-2 zero-shot (%s@%s, context %d) validation %s .. %s", MODEL, REVISION[:8],
             CONTEXT, days[0], days[-1])
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    log.info("REPORT CRPS, skill vs %s, coverage:\n%s", " / ".join(refs),
             res["summary"].round(3).to_string(index=False))
    log.info("REPORT DM / GW vs each reference:\n%s",
             res["tests"][res["tests"]["model"].str.startswith("A3")].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()
