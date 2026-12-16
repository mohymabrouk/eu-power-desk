"""The final test: every pre-registered arm on the locked window 2026-03-01 .. 2026-11-30, forecast and scored once.

Run: uv run python -m eu_power_desk.final_test                  the test, only after the stamp of prereg/v1.yaml
     uv run python -m eu_power_desk.final_test --rehearse [--first D] [--days N] [--zones DE-LU NO2] [--fresh]
                                                        the same code on validation days, written to data/rehearsal/

The test is refused unless: results/test_v1.parquet does not exist; scoring.assert_test_locked opens the whole window;
the pre-registration is no draft, its code hashes are those of the files here, and every arm it needs is in ARMS. Then:
every arm forecasts the window with the settings of validation (the modules' own run functions) -> the H1-H4 tables, the
secondary tests and the battery (H5, H6) -> results/test_v1.parquet and .log, written before any score is shown. Both
hold publishable numbers only; everything else stays in data/forecasts/test_v1/. A finished table there is never made
again, so after a crash the same command goes on where it stopped; what changed in code or data since is reported.

A rehearsal cannot reach the test window: its days must be validation days, every table is cut at its last day when it
is read, and a table with a later row stops the run. It also says how far its forecasts are from the stored validation
tables (equal if it starts on the first validation day, as refits are counted from the first day). Arms that do not
exist yet are played by STAND_INS, in rehearsals only.

What differs from validation:
- History. Recalibration (last 91 days) and the copula correlation (all 15-min days so far, from 2025-10-01) start from
  the stored validation forecasts and go on with the test's own past days. Nothing needs the warm-up of summer 2025.
- Refits are counted from 2026-03-01: A1 every 7 days (its first LEAR fits are 182 days earlier, for the QRA), A2 on the
  first of each month. Test-window prices enter the training data as they become public, as they did on validation.
- 2026-03-29 has 92 quarter-hours (validation only had a 100 day), 2026-10-25 has 100.
- 2026-11-21 has no price in DE-LU, FR, HU and NL. That day cannot be scored; A1 needs the prices of D-1, D-2, D-3 and
  D-7, the Chronos arms that of D-1 and A0 that of D-7, so 11-22, 23, 24 and 28 lack a forecast there too. Common days:
  270 in those four zones, in the pooled tests and for the battery, 275 elsewhere. A missing forecast with no such
  reason stops the run.
- The price floor is -500 EUR/MWh until 2026-05-28 and -600 after; quantiles are cut at the limits of their own day.
- Run time about 5-6 h on the server plus P, P_FCR and P_noNWP; nothing heavy should run next to it (a battery solve
  that reaches its time limit falls back to the deterministic bid, which is counted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property, partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import a0, a1, a2, a3, a4, battery, features, recal, scoring, stamp, stochastic
from .calendars import HOLIDAY_COUNTRY, day_hours
from .common import DATA, ROOT, setup_logging, write_bytes_atomic, write_parquet
from .features import slots, target_index, to_quarter_hours
from .scoring import QCOLS

RESULTS = ROOT / "results"
NAME = "test_v1"
P, REFERENCE = "P", "A1_WX"  # the headline model and the regression it must beat (same weather, user 2026-12-16)
HYPOTHESES = {"H1": (P, REFERENCE), "H2": (P, "A4_WX"), "H3": (P, "P_noNWP")}  # (model, against): Holm over zones
SCORED = ["A0", "A0_EPF", "A1", "A1_WX", "A2", "A2_CAL", "A2_WX", "A2_WX_CAL", "A3_NOCOV", "A4_WX", "P_noNWP", P]
WEATHER_EFFECT = [("A1_WX", "A1"), ("A2_WX", "A2")]  # secondary, pooled
PAIRS = {  # battery arm -> (forecast at the FCR decision 07:30, forecast at the day-ahead decision 11:30)
    P: ("P_FCR", P), **{x: stochastic.ARMS[x] for x in ("A1_WX", "A1", "A2_WX", "A3_NOCOV")}, "A0_EPF": ("A0_EPF",) * 2}
SP_COP = (P, REFERENCE)  # the stochastic programme; the other pairs run the deterministic one (for Kendall's tau)
H5, H6 = (f"SP-COP-{P}", f"SP-COP-{REFERENCE}"), (f"SP-COP-{P}", f"DA-COP-{P}")  # H6: against no FCR at all
STAND_INS = {P: "A2_WX_CAL", "P_FCR": "A2_WX_FCR_CAL", "P_noNWP": "A2_CAL"}  # rehearsals only
PERIODS = {"Mar-May": (date(2026, 3, 1), date(2026, 5, 31)), "Jun-Nov": (date(2026, 6, 1), date(2026, 11, 30)),
           "before the ECMWF packing change": (date(2026, 3, 1), date(2026, 10, 20)),
           "after the ECMWF packing change": (date(2026, 10, 21), date(2026, 11, 30))}
ALPHA, H4_TOLERANCE, H4_SHARE = 0.05, 0.03, 0.8  # H4: both intervals within 3 pp in 8 of 10 zones
MAX_WITHOUT_WEATHER = 0.02  # share of days; more means an outdated weather table, not a late run
PRIVATE_ARMS = {"FCR-MAX"}  # its mean P&L is the mean FCR price times 0.8: not in results/
IDS = ["table", "zone", "model", "vs", "item"]


# ---------------------------------------------------------------- one run and what it may read

@dataclass
class Run:
    days: list[date]
    zones: list[str]
    folder: Path  # private: forecasts, bids, daily P&L
    results: Path
    workers: int
    rehearsal: bool

    def __post_init__(self):
        lo, hi = scoring.VALIDATION if self.rehearsal else scoring.TEST
        if not lo <= self.days[0] <= self.days[-1] <= hi:
            raise RuntimeError(f"{self.days[0]} .. {self.days[-1]} is not inside {lo} .. {hi}")
        scoring.assert_test_locked(self.days)

    def checked(self, df: pd.DataFrame) -> pd.DataFrame:
        """df, if it has no row after the last day of the run and none of a locked window."""
        if len(df) and df["delivery_date"].max() > self.days[-1]:
            raise RuntimeError(f"a table has rows of {df['delivery_date'].max()}, after the last day {self.days[-1]}")
        scoring.assert_test_locked(df["delivery_date"].unique())
        return df

    @cached_property
    def prices(self) -> pd.DataFrame:
        return self.checked(pd.read_parquet(
            DATA / "entsoe" / "da_price.parquet",
            columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh", "available_ts"],
            filters=[("delivery_date", "<=", self.days[-1]), ("zone", "in", self.zones)]))

    def panel(self, stage: str = "DA", weather: bool = False) -> pd.DataFrame:
        splits = ("train", "validation") if self.rehearsal else ("train", "validation", "test")
        df = features.load(splits, stage, with_weather=weather)
        return self.checked(df[df["zone"].isin(self.zones) & (df["delivery_date"] <= self.days[-1])])

    def stored(self, name: str, zones: list[str] | None = None) -> pd.DataFrame:
        """The forecasts of one arm for the days before this run, from the validation (and warm-up) tables."""
        stem, out = "recal" if name.endswith("_CAL") else ARMS[name].stem, []
        for window in ("warmup", "validation"):
            path = DATA / "forecasts" / f"{stem}_{window}.parquet"
            if path.exists():
                out.append(pd.read_parquet(path, filters=[("model", "==", name), ("zone", "in", zones or self.zones),
                                                          ("delivery_date", "<", self.days[0])]))
        return self.checked(pd.concat(out, ignore_index=True)) if out else pd.DataFrame(columns=["delivery_date"])


# ---------------------------------------------------------------- arms

@dataclass(frozen=True)
class Arm:
    stem: str  # data/forecasts/<stem>_{warmup,validation}.parquet
    make: Callable[[Run], pd.DataFrame]


def lear(x: Run, weather: bool) -> pd.DataFrame:
    return a1.run(x.prices, x.days, workers=x.workers, weather=x.panel(weather=True) if weather else None)[0]


def lightgbm(x: Run, name: str, weather: bool, stage: str = "DA") -> pd.DataFrame:
    return a2.run(x.panel(stage, weather), x.prices, x.days, workers=x.workers, with_weather=weather, stage=stage,
                  name=name)[0]


def chronos(x: Run, name: str, inputs: str, pipeline=None) -> pd.DataFrame:
    """A zero-shot Chronos arm with the covariates of a3.ARMS[inputs]; pipeline: Chronos-2 unless given."""
    calendar, weather = a3.ARMS[inputs]
    panel = x.panel(weather=True) if weather else None
    return a3.run(x.prices, x.days, pipeline, model=name, with_covariates=calendar, weather=panel)[0]


ARMS = {  # every arm that exists; <name>_CAL is recal.py on top of it
    "A0": Arm("a0", lambda x: a0.run(x.prices, x.days, {"A0": a0.MODELS["A0"]})[0]),
    "A0_EPF": Arm("a0", lambda x: a0.run(x.prices, x.days, {"A0_EPF": a0.MODELS["A0_EPF"]})[0]),
    "A1": Arm("a1", lambda x: lear(x, weather=False)),
    "A1_WX": Arm("a1_weather", lambda x: lear(x, weather=True)),
    "A2": Arm("a2", lambda x: lightgbm(x, "A2", weather=False)),
    "A2_WX": Arm("a2_weather", lambda x: lightgbm(x, "A2_WX", weather=True)),
    "A2_WX_FCR": Arm("a2_weather_fcr", lambda x: lightgbm(x, "A2_WX_FCR", weather=True, stage="FCR")),
    "A3_NOCOV": Arm("a3", lambda x: chronos(x, "A3_NOCOV", "A3_NOCOV")),
    "A3_WX": Arm("a3_weather", lambda x: chronos(x, "A3_WX", "A3_WX")),
    "A4_WX": Arm("a4", lambda x: chronos(x, "A4_WX", a4.arm_names()["A4_WX"], a4.load_pipeline())),
}


def built(name: str) -> bool:
    return name.removesuffix("_CAL") in ARMS


def resolve(name: str, rehearsal: bool) -> str:
    """The arm that plays `name`: itself, or in a rehearsal its stand-in while it does not exist."""
    if built(name):
        return name
    if rehearsal:
        return STAND_INS[name]
    raise RuntimeError(f"arm {name} is not built")


def days_without_reason(fc: pd.DataFrame, run: Run) -> list[tuple[str, date]]:
    """Zone-days without a forecast although the prices of D-1, D-2, D-3, D-7 and of D itself exist."""
    n = run.prices.groupby(["zone", "delivery_date"])["resolution_min"].sum()
    whole = {k for k, minutes in n.items() if minutes == 60 * day_hours(k[1])}
    have = set(fc.groupby(["zone", "delivery_date"]).groups)
    return [(z, d) for z in run.zones for d in run.days
            if (z, d) not in have and all((z, d - timedelta(days=k)) in whole for k in (0, *a1.LAGS))]


def forecast(run: Run, name: str, log) -> pd.DataFrame:
    """One arm's forecasts for the run: read if finished, else made, checked and saved."""
    path, began = run.folder / f"{name}.parquet", time.perf_counter()
    done = path.exists()
    if not done:
        if name.endswith("_CAL"):
            raw = name.removesuffix("_CAL")
            recent = run.prices[run.prices["delivery_date"] >= scoring.WARMUP[0]]
            fc = recal.apply(pd.concat([run.stored(raw), forecast(run, raw, log)], ignore_index=True), recent, run.days)
        else:
            fc = ARMS[name].make(run)
        problems = [p for p in a1.checks(fc, run.days, len(run.zones)) if not p.endswith("zone-days missing")]
        missing = days_without_reason(fc, run)
        if missing:
            problems.append(f"{len(missing)} zone-days without a forecast and without a reason, {missing[:5]}")
        if set(fc["model"]) != {name}:
            problems.append(f"rows named {sorted(fc['model'].unique())}")
        if problems:
            raise SystemExit(f"{name}: forecast contract failed: " + "; ".join(problems))
        write_parquet(fc, path)
    fc = run.checked(pd.read_parquet(path))
    log.info("%s: %s, %d rows, %d of %d zone-days, %.0f s, sha256 %s", name, "already finished" if done else "done",
             len(fc), fc.groupby(["zone", "delivery_date"]).ngroups, len(run.zones) * len(run.days),
             time.perf_counter() - began, stamp.sha256_file(path))
    return fc


def distance_to_stored(run: Run, name: str, fc: pd.DataFrame) -> float:
    """Largest difference of any quantile to the stored validation table (rehearsals); NaN if there is none."""
    path = DATA / "forecasts" / f"{'recal' if name.endswith('_CAL') else ARMS[name].stem}_validation.parquet"
    if not path.exists():
        return np.nan
    old = pd.read_parquet(path, columns=["zone", "event_ts", *QCOLS], filters=[
        ("model", "==", name), ("zone", "in", run.zones), ("delivery_date", ">=", run.days[0]),
        ("delivery_date", "<=", run.days[-1])])
    both = fc.merge(old, on=["zone", "event_ts"], suffixes=("", "_old"), validate="one_to_one")
    if len(both) != len(old) or len(both) != len(fc):
        return np.inf
    return float(np.abs(both[QCOLS].to_numpy() - both[[f"{q}_old" for q in QCOLS]].to_numpy()).max())


# ---------------------------------------------------------------- price forecasts: H1 to H4 and the secondary tests

def wide_losses(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Daily losses (days x models) per zone, and POOLED: the mean over the zones on the days every zone has."""
    loss = daily.pivot(index=["delivery_date", "zone"], columns="model", values="loss")
    out = {z: g.droplevel("zone") for z, g in loss.groupby(level="zone")}
    zones = loss.groupby(level="delivery_date").size()
    return out | {"POOLED": loss.groupby(level="delivery_date").mean()[zones == len(out)]}


def periods(days) -> dict[str, list[date]]:
    """The months, the spec's periods and the clock-change days, those that have days."""
    out = {f"{d:%Y-%m}": [x for x in days if (x.year, x.month) == (d.year, d.month)] for d in days}
    out |= {name: [d for d in days if a <= d <= b] for name, (a, b) in PERIODS.items()}
    out["clock-change days"] = [d for d in days if day_hours(d) != 24]
    return {name: x for name, x in out.items() if x}


def tidy(table: str, df: pd.DataFrame, **columns: str) -> pd.DataFrame:
    """df as rows (table, zone, model, vs, item, metric, value); columns: id -> the column of df that holds it."""
    df = df.rename(columns={old: new for new, old in columns.items()})
    ids = [c for c in IDS if c in df]
    out = df.assign(**{c: "" for c in IDS[1:] if c not in df}, table=table).melt(IDS, var_name="metric")
    return out.astype({"value": float, **{c: str for c in ids}})


def price_tests(run: Run, forecasts: dict[str, pd.DataFrame], report) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Everything about the price forecasts. Returns (tables for the results, daily losses, secondary p-values)."""
    role = partial(resolve, rehearsal=run.rehearsal)
    actual = run.prices[run.prices["delivery_date"].isin(run.days)]
    res = scoring.evaluate(pd.concat(forecasts.values(), ignore_index=True), actual, run.days,
                           references=["A0", "A0_EPF", "A1", REFERENCE])
    daily, summary = res["daily"], res["summary"]
    losses, models = wide_losses(daily), list(forecasts)
    pooled = recal.coverage(daily).rename(columns={k: f"cov_{k}" for k in scoring.INTERVALS})
    pooled = pooled.assign(zone="POOLED", crps=losses["POOLED"].mean(), days=len(losses["POOLED"])).reset_index()
    tables = {"scores": tidy("scores", pd.concat([summary, pooled], ignore_index=True))}
    report(f"common days (every arm and the price complete): {summary.groupby('zone')['days'].first().to_dict()}, "
           f"pooled {len(losses['POOLED'])}; dropped zone-days: "
           f"{[f'{z} {d}' for z, d in res['dropped'].itertuples(index=False)]}")
    report("CRPS (EUR/MWh) per arm and zone:\n" + summary.pivot(index="model", columns="zone", values="crps").assign(
        POOLED=losses["POOLED"].mean()).sort_values("POOLED").round(2).to_string())

    for h, (m, ref) in HYPOTHESES.items():
        t = scoring.compare(daily, role(m), role(ref))
        t["reject"] = np.where(t["zone"] == "POOLED", t["p_better"], t["p_holm"]) <= ALPHA
        tables[h] = tidy(h, t)
        zones = t[t["zone"] != "POOLED"]
        report(f"{h}: {role(m)} better than {role(ref)}, Holm-significant in {zones['reject'].sum()} of {len(zones)} "
               f"zones (p_better one-sided EWC test, p_better_nw Newey-West + HLN; POOLED is a single test"
               f"{', the headline' if h == 'H1' else ''}):\n{t.round(4).to_string(index=False)}")

    cov = summary[summary["model"] == role(P)].set_index("zone")
    off = pd.DataFrame({k: cov[f"cov_{k}"] - nominal for k, (_, _, nominal) in scoring.INTERVALS.items()})
    within = (off.abs() <= H4_TOLERANCE + 1e-12).all(axis=1)
    need = int(np.ceil(H4_SHARE * len(within) - 1e-9))
    h4 = off.add_prefix("off_").assign(within=within).reset_index()
    h4 = pd.concat([h4, pd.DataFrame({"zone": ["ALL"], "within": [within.sum()], "reject": [within.sum() >= need]})])
    tables["H4"] = tidy("H4", h4.assign(model=role(P)))
    cols = [f"cov_{k}{s}" for k in scoring.INTERVALS for s in ("", "_lo", "_hi")]
    report(f"H4: PI80 and PI90 of {role(P)} within {100 * H4_TOLERANCE:.0f} pp in {within.sum()} of {len(within)} "
           f"zones (needs {need}): {'yes' if within.sum() >= need else 'no'}; 95% CIs from 7-day blocks:\n"
           f"{cov[cols].assign(within=within).round(3).to_string()}")

    main_pairs = [(role(m), role(r)) for m, r in HYPOTHESES.values()]
    secondary = [{"item": "GW", "zone": z, "model": m, "vs": r, "p": scoring.gw_test(w[r], w[m])["p"]}
                 for m, r in main_pairs for z, w in losses.items()]
    w = losses["POOLED"]
    secondary += [{"item": "DM", "zone": "POOLED", "model": m, "vs": r, "p": scoring.ewc_test(w[r], w[m])["p_b_better"]}
                  for m, r in dict.fromkeys([*((role(P), x) for x in models if x != role(P)), *WEATHER_EFFECT])
                  if (m, r) not in main_pairs]

    mcs = pd.concat([scoring.model_confidence_set(w).assign(zone=z) for z, w in losses.items()], ignore_index=True)
    tables["mcs"] = tidy("mcs", mcs.drop(columns="loss"))
    order = mcs.loc[mcs["zone"] == "POOLED", "model"]
    report("Model Confidence Set, 90%, T_R, 7-day blocks (p_mcs; in the set from 0.10):\n"
           + mcs.pivot(index="model", columns="zone", values="p_mcs").loc[order].round(3).to_string())

    by = [w.loc[w.index.isin(d)].agg(["mean", "size"]).T.reset_index(names="model").assign(zone=z, item=name)
          for z, w in losses.items() for name, d in periods(run.days).items() if w.index.isin(d).any()]
    period = pd.concat(by, ignore_index=True).rename(columns={"mean": "crps", "size": "days"})
    tables["crps_by_period"] = tidy("crps_by_period", period)
    report("CRPS by period, pooled:\n" + period[period["zone"] == "POOLED"].pivot(
        index="model", columns="item", values="crps")[list(dict.fromkeys(period["item"]))].round(2).to_string())
    pit = res["pit"].stack().rename("share").reset_index()
    tables["pit"] = tidy("pit", pit.rename(columns={pit.columns[2]: "item"}))
    return tables, daily, secondary


# ---------------------------------------------------------------- battery: H5 and H6

def solve_into(folder: Path, job: dict) -> None:
    """stochastic.solve_job with its bids in this run's folder (also inside a worker process)."""
    stochastic.BIDS = folder
    stochastic.solve_job(job)


def scenarios(job: dict) -> tuple[np.ndarray, np.ndarray]:
    """The weighted price paths behind a job's day-ahead bids, drawn again exactly as stochastic.solve_job drew them."""
    s, d = job["stages"][-1], job["day"]
    corr = np.eye(96) if s["z"] is None else stochastic.correlation(s["z"])
    paths = stochastic.draw_paths(s["q"], slots(target_index(d)), corr, seed=[d.toordinal(), 1])  # 1: day-ahead stage
    kept, w = stochastic.fast_forward(paths, job["cfg"].n_scen)
    return paths[kept], w


def battery_tests(run: Run, forecasts: dict[str, pd.DataFrame], losses: pd.DataFrame, report, log):
    """The battery arms on DE-LU, settled on realised prices. losses: daily CRPS. Returns (tables, secondary p-values,
    failed checks)."""
    zone, days = battery.ZONE, run.days
    pairs = {x: tuple(resolve(m, run.rehearsal) for m in pair) for x, pair in PAIRS.items()}
    prices, fcr = (run.checked(x) for x in battery.load_market(stochastic.HISTORY_FROM, days[-1]))
    cols = ["model", "delivery_date", "event_ts", "inputs_available_max", *QCOLS]
    parts = [forecasts[m].loc[forecasts[m]["zone"] == zone, cols] for m in {m for p in pairs.values() for m in p}]
    parts += [run.stored(m, [zone])[cols] for m in {m for x in SP_COP for m in pairs[x]}]  # behind the correlations
    fc = pd.concat(parts, ignore_index=True)

    cfg = stochastic.Config()
    arms = {f"SP-COP-{x}": ("SP-COP-", *pairs[x]) for x in SP_COP}
    arms |= {f"{f}{P}": (f, *pairs[P]) for f in ("SP-IND-", "DA-COP-")}
    jobs, skipped = stochastic.make_jobs(prices, fcr, fc, days, arms, cfg)
    stochastic.BIDS = run.folder / "bids"
    todo = [j for j in jobs if not stochastic.bid_path(j).exists()]
    log.info("battery: %d arm-days, %d still to solve", len(jobs), len(todo))
    for i, _ in enumerate(stochastic.parallel(partial(solve_into, stochastic.BIDS), todo, run.workers), 1):
        if i % 100 == 0:
            log.info("battery: %d of %d solved", i, len(todo))
    bids = [json.loads(stochastic.bid_path(j).read_text()) for j in jobs]
    medians = {d: g["q50"].to_numpy(float) for d, g in fc[fc["model"] == pairs[P][1]].sort_values("event_ts").groupby(
        "delivery_date")}
    to_settle = [stochastic.read_bid(a) for a in bids] + [
        (f"H1-{P}", stochastic.heuristic_bid(d, medians[d], cfg.asset, cfg.rule), {}) for d in days if d in medians]
    curves, _ = stochastic.settle_bids(to_settle, prices, fcr, cfg)
    n = max(run.workers, 1)
    det = [x for x, _ in stochastic.parallel(stochastic.deterministic, [
        (prices, fcr, fc, days[i::n], cfg.asset, cfg.rule, pairs) for i in range(n) if days[i::n]], run.workers)]
    daily = pd.concat([*det, curves, pd.DataFrame(skipped)], ignore_index=True)
    ok = daily[daily["status"] == "ok"]
    pf = ok[ok["arm"] == "PF"].set_index("delivery_date")["pnl_eur"]
    daily["fcr_rule"] = cfg.rule.name
    write_parquet(daily, run.folder / "battery_daily.parquet")

    common = battery.common_days(daily)
    loss = losses[(losses["zone"] == zone) & losses["delivery_date"].isin(common)].groupby("model")["loss"].mean()
    crps = pd.Series({x: loss[pair[1]] for x, pair in pairs.items()})
    families = ("PTO-", "DA-PTO-", *stochastic.FAMILIES, "H1-")
    summary, kendall = battery.summarise(daily, crps, cfg.asset, common, families)
    pnl = daily[daily["delivery_date"].isin(common)].pivot(index="delivery_date", columns="arm", values="pnl_eur")
    tests = {"H5": H5, "H6": H6}
    others = [(f"SP-COP-{P}", x) for x in (f"PTO-{P}", f"SP-IND-{P}", f"H1-{P}")] + [(f"PTO-{P}", f"PTO-{REFERENCE}")]
    diff = stochastic.differences(daily, common, [*tests.values(), *others], cfg.asset.p_mw)
    diff["p_better"] = [scoring.ewc_test(pnl[a], pnl[b])["p_b_better"] for a, b in zip(diff["a"], diff["b"])]  # a > b
    diff["reject"] = diff["ci_lo"] > 0

    report(f"battery {zone}, {cfg.asset.p_mw:.0f} MW / {cfg.asset.e_mwh:.0f} MWh, wear {cfg.asset.c_deg:g} EUR/MWh, "
           f"{cfg.asset.n_cyc:g} cycles/day, FCR decision 07:30, {cfg.n_scen} scenarios; forecasters (FCR stage, "
           f"day-ahead stage): {pairs}; common days {len(common)} of {len(days)}")
    show = ["arm", "days", "eur_per_mw_day", "eur_per_mw_yr", "pct_of_pf", "fcr_mw_mean", "cycles_day",
            "curtail_day_share", "crps_de_lu"]
    public = summary.loc[~summary["arm"].isin(PRIVATE_ARMS), show]
    report("battery P&L (EUR per MW of battery power):\n" + public.round(2).to_string(index=False))
    tables = {h: tidy(h, diff.iloc[[i]], model="a", vs="b") for i, h in enumerate(tests)}
    tables["battery"] = tidy("battery", public, model="arm")
    tables["battery_differences"] = tidy("battery_differences", diff.iloc[len(tests):], model="a", vs="b")
    for i, (h, (a, b)) in enumerate(tests.items()):
        r = diff.iloc[i]
        report(f"{h}: {a} minus {b} = {r['diff_eur_mw_day']:.2f} EUR/MW/day, 95% CI {r['ci_lo']:.2f} .. "
               f"{r['ci_hi']:.2f} (7-day moving blocks), above 0: {'yes' if r['reject'] else 'no'}; MDE {r['mde']:.2f}"
               f"; one-sided EWC p {r['p_better']:.4f}")
    report("other battery differences a - b (not hypotheses):\n"
           + diff.iloc[len(tests):].round(3).to_string(index=False))
    if len(kendall):
        tables["kendall"] = tidy("kendall", kendall, item="family")
        report("Kendall's tau between CRPS rank and P&L rank (descriptive):\n"
               + kendall.round(3).to_string(index=False))

    lam = to_quarter_hours(prices[prices["delivery_date"].isin(common)]).set_index("event_ts")["price_eur_mwh"]
    settled, es = set(common), {}
    for j in jobs:
        if j["day"] in settled and not j["arm"].startswith("DA-COP-"):  # DA-COP has SP-COP's scenarios
            score = scoring.energy_score(*scenarios(j), lam.reindex(target_index(j["day"])))
            es.setdefault(j["arm"], {})[j["day"]] = score
    es = pd.DataFrame(es).sort_index()
    tables["energy_score"] = tidy("energy_score", es.mean().rename("mean").rename_axis("model").reset_index())
    report("energy score of the day-ahead scenarios (lower = better):\n" + es.mean().round(2).to_string())
    secondary = [{"item": "DM energy score", "zone": zone, "model": a, "vs": b,
                  "p": scoring.ewc_test(es[b], es[a])["p_b_better"]} for a, b in (H5, (f"SP-COP-{P}", f"SP-IND-{P}"))]
    secondary.append({"item": "H6 EWC", "zone": zone, "model": H6[0], "vs": H6[1], "p": diff["p_better"].iloc[1]})

    log_ = stochastic.solver_log(bids)
    checks = {
        "arm-days that earned more than perfect foresight": int(
            (ok["pnl_eur"] - ok["delivery_date"].map(pf) > battery.EPS).sum()),
        "delivered schedules that are not feasible": int((ok["violations_delivered"] != "").sum()),
        "scenarios a bid cannot be delivered on": sum(a["scenarios_infeasible"] for a in bids),
        "bids whose value over the scenarios is not the solver's": int(
            (pd.Series([a["identity_err_eur"] for a in bids], dtype=float) > 1e-4).sum())}
    report(f"battery checks (all must be 0): {checks}; solves {len(log_)}, not proven optimal "
           f"{(log_['status'] != 'optimal').sum()}, deterministic fallback {log_['fallback'].sum()}")
    info = {**checks, "deterministic fallbacks": int(log_["fallback"].sum())}
    tables["checks"] = tidy("checks", pd.DataFrame({"item": info.keys(), "count": info.values()}))
    return tables, secondary, [k for k, v in checks.items() if v]


# ---------------------------------------------------------------- before the run

def code_hashes() -> dict[str, str]:
    """sha256 of every module with LF line endings, as committed: the same on Windows and Linux."""
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))}


def changed_since_prereg() -> list[str]:
    """Files whose content is not what the pre-registration recorded."""
    text = scoring.PREREG.read_text(encoding="utf-8")
    listed = re.findall(r"file: (\S+?), commit: \w+, sha256: ([0-9a-f]{64})", text)
    now = code_hashes()
    return sorted({f for f, sha in listed if now.get(f) != sha}) if listed else ["no code hash found"]


def needed(rehearsal: bool) -> tuple[list[str], list[str]]:
    """(arms to score, arms only the battery needs), stand-ins resolved."""
    scored = list(dict.fromkeys(resolve(m, rehearsal) for m in SCORED))
    bat = dict.fromkeys(resolve(m, rehearsal) for pair in PAIRS.values() for m in pair)
    return scored, [m for m in bat if m not in scored]


def open_the_test() -> None:
    """Every condition of the one run; raises at the first that fails."""
    if (RESULTS / f"{NAME}.parquet").exists():
        raise RuntimeError(f"results/{NAME}.parquet exists: the test runs once")
    scoring.assert_test_locked(scoring.days_between(*scoring.TEST))
    if stamp.DRAFT in scoring.PREREG.read_text(encoding="utf-8"):
        raise RuntimeError(f"{scoring.PREREG.name} is still a draft")
    missing = [m for m in {*SCORED, *(m for p in PAIRS.values() for m in p)} if not built(m)]
    if missing:
        raise RuntimeError(f"arms not built: {sorted(missing)}")
    changed = changed_since_prereg()
    if changed:
        raise RuntimeError(f"code differs from the pre-registration: {changed}")


def preflight(run: Run, arms: list[str], report) -> None:
    """Stops before any forecast if an input is missing, ends too early or lacks the weather."""
    problems = []
    last = run.prices.groupby("zone")["delivery_date"].max()
    if set(last.index) != set(run.zones) or (last < run.days[-1]).any():
        problems.append(f"prices end at {last.to_dict()}")
    have = set(run.prices[run.prices["delivery_date"] >= run.days[0]].groupby(["zone", "delivery_date"]).groups)
    gaps = [f"{z} {d}" for z in run.zones for d in run.days if (z, d) not in have]
    window = [("delivery_date", ">=", run.days[0]), ("delivery_date", "<=", run.days[-1]), ("zone", "in", run.zones)]
    wx = run.checked(pd.read_parquet(features.PANEL_WEATHER, columns=["stage", "delivery_date", "nwp_missing"],
                                     filters=window))
    no_wx = wx[wx["nwp_missing"]].groupby("stage")["delivery_date"].unique().map(len).to_dict()
    n, allowed = wx["delivery_date"].nunique(), MAX_WITHOUT_WEATHER * len(run.days)
    if n != len(run.days) or max(no_wx.values(), default=0) > allowed:
        problems.append(f"weather panel has {n} of {len(run.days)} days, days without a run: {no_wx}")
    learn = {a.removesuffix("_CAL") for a in arms if a.endswith("_CAL")}  # recalibration, then the correlations
    learn |= {resolve(m, run.rehearsal) for x in SP_COP for m in PAIRS[x]}
    for m in sorted(learn):
        before = set(run.stored(m, [run.zones[0]])["delivery_date"])
        recent = sum(d in before for d in scoring.days_between(run.days[0] - timedelta(days=recal.WINDOW), run.days[0]))
        if recent < (recal.MIN_DAYS if run.rehearsal else recal.WINDOW):
            problems.append(f"{m} has stored forecasts for {recent} of the {recal.WINDOW} days before {run.days[0]}")
    if problems:
        raise SystemExit("not started: " + "; ".join(problems))
    report(f"days without a price: {gaps}; delivery days without a weather run in time: {no_wx}")


def fingerprint(arms: list[str]) -> dict[str, str]:
    """sha256 of the code and of every table the run reads."""
    stems = {"recal" if a.endswith("_CAL") else ARMS[a].stem for m in arms for a in (m, m.removesuffix("_CAL"))}
    tables = [DATA / "entsoe" / "da_price.parquet", DATA / "fcr" / "fcr_de_price.parquet", features.PANEL,
              features.PANEL_WEATHER, *(DATA / "forecasts" / f"{s}_validation.parquet" for s in sorted(stems))]
    return code_hashes() | {p.name: stamp.sha256_file(p) for p in tables if p.exists()}


# ---------------------------------------------------------------- the run

def execute(run: Run, log) -> list[str]:
    """Forecasts, tests, results files. Returns the battery checks that failed."""
    began, lines = time.perf_counter(), []
    report = lines.append
    scored, extra = needed(run.rehearsal)
    kind = "REHEARSAL on validation days" if run.rehearsal else "FINAL TEST"
    report(f"{kind}: {run.days[0]} .. {run.days[-1]} ({len(run.days)} days), zones {run.zones}")
    report(f"pre-registration {scoring.PREREG.name}: sha256 {stamp.sha256_file(scoring.PREREG)}, "
           f"{stamp.ots_status(scoring.PREREG)}; files that differ from it: {changed_since_prereg() or 'none'}")
    played = {m: resolve(m, run.rehearsal) for m in [*SCORED, "P_FCR"] if not built(m)}
    if played:
        report(f"arms that do not exist yet, played by others: {played}")
    preflight(run, scored + extra, report)

    start, now = run.folder / "start.json", fingerprint(scored + extra)
    if start.exists():
        before = json.loads(start.read_text())
        changed = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
        report(f"resumed; code or tables that changed since the first start: {changed or 'none'}")
        log.info("resuming, changed since the first start: %s", changed or "none")
    else:
        write_bytes_atomic(start, json.dumps(now, indent=1).encode())

    forecasts = {m: forecast(run, m, log) for m in scored + extra}
    if run.rehearsal:
        gap = {m: distance_to_stored(run, m, fc) for m, fc in forecasts.items()}
        report(f"largest difference to the stored validation forecasts, EUR/MWh: {json.dumps(gap)}")
        log.info(lines[-1])
    tables_sha = {m: stamp.sha256_file(run.folder / f"{m}.parquet") for m in forecasts}
    report("forecast tables (sha256): " + json.dumps(tables_sha))
    tables, daily, secondary = price_tests(run, {m: forecasts[m] for m in scored}, report)
    write_parquet(daily, run.folder / "daily_losses.parquet")
    log.info("price forecasts scored, %.0f s since the start", time.perf_counter() - began)
    failed = []
    if battery.ZONE in run.zones:
        more, p_values, failed = battery_tests(run, forecasts, daily, report, log)
        tables |= more
        secondary += p_values
    elif not run.rehearsal:
        raise RuntimeError(f"{battery.ZONE} is missing")
    second = pd.DataFrame(secondary)
    second["p_bh"] = scoring.benjamini_hochberg(second["p"])
    second["reject"] = second["p_bh"] <= ALPHA
    tables["secondary"] = tidy("secondary", second)
    report(f"secondary tests, Benjamini-Hochberg over all {len(second)} ({second['reject'].sum()} below {ALPHA}; GW "
           f"two-sided, the others one-sided):\n{second.round(4).to_string(index=False)}")
    report("sha256 of code and input tables: " + json.dumps(now))

    out, text = run.results / f"{NAME}.parquet", run.results / f"{NAME}.log"
    write_bytes_atomic(text, ("\n\n".join(lines) + "\n").encode())
    write_parquet(pd.concat(tables.values(), ignore_index=True), out)  # last: its existence means the test was run
    for line in lines:
        log.info("REPORT %s", line)
    log.info("REPORT %.0f minutes; written: %s, %s", (time.perf_counter() - began) / 60, out, text)
    return failed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="The one run on the test window, or its rehearsal on validation")
    ap.add_argument("--rehearse", action="store_true", help="the same code on validation days, in data/rehearsal/")
    ap.add_argument("--first", type=date.fromisoformat, help="first rehearsed day (default: the first validation day)")
    ap.add_argument("--days", type=int, help="rehearsed days, at least 14 (default: to the end of validation)")
    ap.add_argument("--zones", nargs="+", help="rehearsed zones (default: all)")
    ap.add_argument("--fresh", action="store_true", help="forget an earlier rehearsal of the same days and zones")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)
    if not args.rehearse and (args.first or args.days or args.zones or args.fresh):
        ap.error("--first, --days, --zones and --fresh are for --rehearse")
    if args.days and args.days < 14:
        ap.error("--days must be at least 14 (two blocks of the bootstrap)")
    if not args.rehearse:
        open_the_test()
    log = setup_logging("final_test")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    zones = [z for z in HOLIDAY_COUNTRY if not args.zones or z in args.zones]
    if args.rehearse:
        first = args.first or scoring.VALIDATION[0]
        last = first + timedelta(days=args.days - 1) if args.days else scoring.VALIDATION[1]
        folder = DATA / "rehearsal" / f"{first}_{last}_{'-'.join(zones) if args.zones else 'all'}"
        if args.fresh and folder.exists():
            shutil.rmtree(folder)
        run = Run(scoring.days_between(first, last), zones, folder, folder / "results", args.workers, True)
    else:
        run = Run(scoring.days_between(*scoring.TEST), zones, DATA / "forecasts" / NAME, RESULTS, args.workers, False)
    failed = execute(run, log)
    if not args.rehearse:
        log.info("REPORT now stamp both files and push them:\nuv run python -m eu_power_desk.stamp results/%s.parquet "
                 "results/%s.log", NAME, NAME)
    if failed:
        raise SystemExit("battery checks failed (the results are written): " + ", ".join(failed))


if __name__ == "__main__":
    main()
