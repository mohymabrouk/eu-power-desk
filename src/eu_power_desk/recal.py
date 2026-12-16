"""Recalibration: widen (or narrow) a model's bands from its own past errors, known before each decision.

A2_WX has the lowest CRPS but its bands are too narrow (90% band covers 74-80% on validation). For every zone and
delivery day, the last WINDOW days with an out-of-sample forecast and a price public before the decision give the
errors e = price - quantile; the day's quantiles are then moved so that they would have been right on those days:
  shift     per level tau: q_tau + (tau-quantile of e_tau), all quarter-hours pooled (split-conformal, one-sided)
  relative  the same on e_tau / w with w = half the PI80 width of the quarter-hour, so uncertain hours move more
  scale     two factors, below and above the median, that stretch the band around q50 to the lowest pinball loss
Then sorted, and clipped to the SDAC price limits of the day (a price cannot be outside them).

Method and window are chosen once, on validation, on A2_WX: the lowest pooled CRPS among the settings whose pooled PI80
and PI90 coverage is within 3 pp of nominal (hypothesis H4's tolerance); --select prints the table. Chosen: shift, 91
days (CRPS 12.40 -> 12.19, PI80 0.64 -> 0.79, PI90 0.77 -> 0.90). The same setting is then applied to every arm, so no
arm gets its own tuning; an arm whose raw bands already meet the 3 pp rule is used raw (A1, A1_WX, A3_NOCOV).
The first validation days learn from scoring.WARMUP.
Limits: 91 is the longest window tried (the warm-up has 122 days); levels 1% and 99% rest on few independent days; a sudden regime change shows up only after it happened.

Run: uv run python -m eu_power_desk.recal --select    -> data/scores/recal_select.parquet
     uv run python -m eu_power_desk.recal             -> data/forecasts/recal_{warmup,validation}.parquet (models *_CAL)
                                                         and data/scores/recal_validation_{summary,tests,daily,effect}.parquet
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import pandas as pd

from . import a1, entsoe, scoring
from .common import DATA, setup_logging, write_parquet
from .features import to_quarter_hours
from .scoring import G21, QCOLS

METHODS = ("shift", "relative", "scale")
WINDOWS = (28, 56, 91)
METHOD, WINDOW = "shift", 91  # chosen with --select on 2026-12-16, before any test-window forecast
MIN_DAYS = 21  # fewer past days than this: no calibrated forecast
MIN_WIDTH = 1.0  # EUR/MWh, floor of the half-width used by `relative`
FACTORS = np.round(np.arange(0.6, 3.01, 0.05), 2)
TOLERANCE = 0.03
MED, Q10, Q90 = (QCOLS.index(c) for c in ("q50", "q10", "q90"))
SOURCES = {"A2_WX": "a2_weather", "A2_WX_FCR": "a2_weather_fcr", "A2": "a2", "A1": "a1", "A1_WX": "a1_weather",
           "A3_NOCOV": "a3"}  # model -> data/forecasts/<stem>_{warmup,validation}.parquet
OUT = DATA / "forecasts"


def level_quantiles(e: np.ndarray) -> np.ndarray:
    """tau_k-quantile of column k of e, for every level of G21."""
    e = np.sort(e, axis=0)
    pos = G21 * (len(e) - 1)
    lo = np.floor(pos).astype(int)
    k = np.arange(len(G21))
    hi = np.minimum(lo + 1, len(e) - 1)
    return e[lo, k] + (pos - lo) * (e[hi, k] - e[lo, k])


def half_width(q: np.ndarray) -> np.ndarray:
    return np.maximum((q[:, [Q90]] - q[:, [Q10]]) / 2, MIN_WIDTH)


def best_factor(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    """The stretch around the median with the lowest pinball loss summed over some levels."""
    med, dev = q[:, [MED]], q[:, levels] - q[:, [MED]]
    return float(FACTORS[np.argmin([scoring.pinball(y[:, None], med + f * dev, G21[levels]).sum() for f in FACTORS])])


def adjust(y: np.ndarray, past: np.ndarray, q: np.ndarray, method: str) -> np.ndarray:
    """Quantiles q (rows, 21) corrected with past quantiles and their outcomes y."""
    if method == "shift":
        out = q + level_quantiles(y[:, None] - past)
    elif method == "relative":
        out = q + half_width(q) * level_quantiles((y[:, None] - past) / half_width(past))
    elif method == "scale":
        lower, upper = np.arange(MED), np.arange(MED + 1, len(G21))
        f = np.r_[np.full(MED, best_factor(y, past, lower)), 1.0, np.full(len(upper), best_factor(y, past, upper))]
        out = q[:, [MED]] + f * (q - q[:, [MED]])
    else:
        raise ValueError(method)
    return np.sort(out, axis=1)


def apply(fc: pd.DataFrame, actual: pd.DataFrame, days: list[date], method: str | None = None,
          window: int | None = None) -> pd.DataFrame:
    """Calibrated forecasts for `days`, models renamed <model>_CAL.

    fc: raw out-of-sample forecasts of past days and of `days`; actual: prices (zone, delivery_date, event_ts,
    resolution_min, price_eur_mwh, available_ts), rows for `days` are not needed and never used for their own day.
    A day with fewer than MIN_DAYS usable past days is left out."""
    method, window = method or METHOD, window or WINDOW
    prices = to_quarter_hours(actual[["zone", "event_ts", "resolution_min", "price_eur_mwh"]])
    df = fc.merge(prices[["zone", "event_ts", "price_eur_mwh"]], on=["zone", "event_ts"], how="left",
                  validate="many_to_one")
    public = actual.groupby(["zone", "delivery_date"])["available_ts"].max()
    wanted, rows = set(days), []
    for (model, zone), g in df.groupby(["model", "zone"], sort=False):
        g = g.sort_values("event_ts")
        by_day = {d: (r["price_eur_mwh"].to_numpy(float), r[QCOLS].to_numpy(float), r)
                  for d, r in g.groupby("delivery_date")}
        known = public.loc[zone] if zone in public.index.get_level_values(0) else pd.Series(dtype=object)
        past_days = [d for d in by_day if d in known.index and np.isfinite(by_day[d][0]).all()]
        for d in sorted(wanted & set(by_day)):
            r = by_day[d][2]
            issued = r["issued_ts"].min()
            use = [p for p in past_days if p < d and known[p] < issued][-window:]
            if len(use) < MIN_DAYS:
                continue
            y = np.concatenate([by_day[p][0] for p in use])
            q = adjust(y, np.vstack([by_day[p][1] for p in use]), by_day[d][1], method)
            newest = max(known[p] for p in use)
            rows.append(r[fc.columns].assign(
                model=f"{model}_CAL", inputs_available_max=r["inputs_available_max"].clip(lower=newest),
                **dict(zip(QCOLS, np.clip(q, *entsoe.price_limits(d)).T))))
    return pd.concat(rows, ignore_index=True) if rows else fc.iloc[0:0].copy()


# ---------------------------------------------------------------- validation

def read_raw(model: str) -> pd.DataFrame:
    """Warm-up and validation forecasts of one model."""
    parts = [pd.read_parquet(OUT / f"{SOURCES[model]}_{w}.parquet", filters=[("model", "==", model)])
             for w in ("warmup", "validation")]
    return pd.concat(parts, ignore_index=True)


def coverage(daily: pd.DataFrame) -> pd.DataFrame:
    """Per model: CRPS and coverage pooled over zones."""
    g = daily.groupby("model")
    out = g.agg(crps=("loss", "mean"), n=("n", "sum"), **{k: (f"hits_{k}", "sum") for k in scoring.INTERVALS})
    for k in scoring.INTERVALS:
        out[k] /= out["n"]
    return out.drop(columns="n")


def select(raw: pd.DataFrame, prices: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    """Every method and window on one model: pooled CRPS and coverage on the same days, best admissible one first."""
    model = raw["model"].iloc[0]
    runs = [raw[raw["delivery_date"].isin(days)].assign(model="raw")]
    for m in METHODS:
        for w in WINDOWS:
            runs.append(apply(raw, prices, days, m, w).assign(model=f"{m}_{w}"))
    actual = prices[prices["delivery_date"].isin(days)]
    daily = pd.concat([scoring.daily_losses(scoring.score(r, actual)) for r in runs], ignore_index=True)
    daily, _ = scoring.common_days(daily, sorted(daily["model"].unique()), days)
    out = coverage(daily)
    zone = daily.groupby(["model", "zone"])[["hits_PI90", "n"]].sum()
    zone = (zone["hits_PI90"] / zone["n"]).unstack()
    out["PI90_min_zone"], out["PI90_max_zone"] = zone.min(axis=1), zone.max(axis=1)
    out["admissible"] = [all(abs(r[k] - nominal) <= TOLERANCE for k, (_, _, nominal) in scoring.INTERVALS.items())
                         for _, r in out.iterrows()]
    return (out.reset_index().rename(columns={"model": "setting"}).assign(model=model, days=daily["delivery_date"].nunique())
            .sort_values(["admissible", "crps"], ascending=[False, True], ignore_index=True))


def main() -> None:
    p = argparse.ArgumentParser(description="recalibration on validation")
    p.add_argument("--select", action="store_true", help="compare every method and window on A2_WX")
    a = p.parse_args()
    log = setup_logging("recal")
    pd.set_option("display.width", 250)
    warm, days = (scoring.days_between(*w) for w in (scoring.WARMUP, scoring.VALIDATION))
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"],
                             filters=[("delivery_date", ">=", warm[0]), ("delivery_date", "<=", days[-1])])
    if a.select:
        table = select(read_raw("A2_WX"), prices, days)
        write_parquet(table, DATA / "scores" / "recal_select.parquet")
        log.info("REPORT recalibration settings on A2_WX, validation, pooled over zones (best admissible first):\n%s",
                 table.round(4).to_string(index=False))
        return

    models = [m for m, stem in SOURCES.items() if all((OUT / f"{stem}_{w}.parquet").exists()
                                                      for w in ("warmup", "validation"))]
    raw = pd.concat([read_raw(m) for m in models], ignore_index=True)
    cal = apply(raw, prices, warm + days)
    in_val = cal["delivery_date"] >= days[0]
    write_parquet(cal[~in_val], OUT / "recal_warmup.parquet")
    write_parquet(cal[in_val], OUT / "recal_validation.parquet")
    zones = raw["zone"].nunique()
    problems = [f"{m}: {x}" for m, g in cal[in_val].groupby("model") for x in a1.checks(g, days, zones)]
    base = pd.read_parquet(OUT / "a0_validation.parquet", filters=[("model", "==", "A0_EPF")])
    fcs = pd.concat([base, raw[raw["delivery_date"].isin(days)], cal[in_val]], ignore_index=True)
    res = scoring.evaluate(fcs, prices[prices["delivery_date"].isin(days)], days, references=["A0_EPF"])
    for part in ("summary", "tests", "daily"):
        write_parquet(res[part], DATA / "scores" / f"recal_validation_{part}.parquet")
    effect = pd.concat([scoring.compare(res["daily"], f"{m}_CAL", m) for m in models], ignore_index=True)
    write_parquet(effect, DATA / "scores" / "recal_validation_effect.parquet")
    log.info("REPORT recalibration %s, window %d days, models %s, validation %s .. %s, dropped zone-days %d", METHOD,
             WINDOW, models, days[0], days[-1], len(res["dropped"]))
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    log.info("REPORT CRPS and coverage pooled over zones:\n%s", coverage(res["daily"]).round(4).to_string())
    cols = ["zone", "model", "crps", "cov_PI80", "cov_PI90", "cov_PI90_lo", "cov_PI90_hi", "below_q05", "above_q95"]
    log.info("REPORT per zone:\n%s", res["summary"][cols].round(3).to_string(index=False))
    log.info("REPORT calibrated vs raw (one-sided DM, Holm over zones):\n%s", effect.round(4).to_string(index=False))
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()
