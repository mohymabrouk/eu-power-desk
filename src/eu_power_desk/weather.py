"""ECMWF zone weather features: zone means and train-only PCA scores on the 15-min delivery slots.

Research spec section 4 ("NWP zone features") and section 7 (PCA fit on the train window only). Inputs: the runs kept
by ecmwf.py (common.stage_runs: FCR stage = 12z run of D-2, steps 33..60; DA stage = 00z run of D-1, steps 21..48;
3-hourly) and the zone grid mask of zones.py (0.25 deg land points; Corsica in FR).

Variables, per grid point
  ws100       |(100u, 100v)|, m/s                    instantaneous
  ws100_cube  ws100^3, m3/s3: the zone value is the mean of the cubes, not the cube of the mean
  ssrd_flux   (ssrd_t - ssrd_t-3h) / 10800, W/m2    mean surface solar flux over the 3 h before step t (ssrd is
                                                     accumulated, so the first step of a run has no flux of its own)
  t2m         2 m temperature, deg C                 instantaneous
  ws10        |(10u, 10v)|, m/s                      instantaneous
Zone mean: weighted by cos(latitude), the relative area of a 0.25 deg cell (it falls from 0.57 to 0.47 across SE3, so
  a plain mean would over-weight the north). The de-accumulated zone flux can dip below 0 at night (packing rounding,
  worse since 2026-10-20): it is clipped to 0 after averaging (clipping single points first would bias the night mean
  upward) and the clips are counted in the REPORT.
PCA, per zone and variable (the spatial pattern inside the zone, next to its mean): the zone's grid points are
  standardised with train-window means and standard deviations and projected on the first N_PC eigenvectors of their
  train-window correlation matrix (sign: the largest loading is positive, so pc1 rises with the zone level). Fit only
  on runs whose delivery day is before scoring.VALIDATION[0] (2025-10-01) and that were published before the first
  decision for that day (a re-uploaded file can be later), every step of both stages, streamed run by run (sums and
  cross-products). N_PC = 3: pc1 is close to the zone level, pc2 and pc3 are the two main gradients
  (e.g. north-south / east-west wind or sun inside DE-LU); a fixed count keeps one column set for every zone. The
  REPORT lists the explained variance per zone and variable.
15-min slots: event_ts = slot start (UTC), 92 / 96 / 100 per Berlin delivery day; all time arithmetic in UTC, so DST
  needs no special case. Instantaneous variables and their scores: linear in time between steps, taken at the slot
  midpoint (= the slot mean of the linear path). ssrd_flux and its scores are 3-h means: the cumulative energy through
  the 3-hourly accumulations is interpolated with a monotone cubic (PCHIP) and differenced over each slot. Every 3-h
  mean is kept exactly, the curve is smooth and the flux never goes negative. (Limit: inside the first sunlit
  interval it can put a little flux before sunrise.)
Point in time: a run's available_ts = the latest GCS timeCreated of its 60 messages (manifest publisher_ts); every row
  of the run carries it, with issue_ts, run_date / cycle and the manifest's ingested_ts. Which run may feed which
  decision is decided in features.py (check_leakage).

Incomplete runs (a missing step or message, a failed check) are not used at all: no interpolation across the gap, no
  part in the PCA. They are listed in the REPORT, their features are NaN with nwp_missing in the panel (or the 12z D-2
  run at the DA decision, see features.py), and a later re-fetch that completes them is picked up on the next run.

Writes
  data/weather/pca.parquet            train-only means, standard deviations, loadings, explained variance
  data/weather/zone_native.parquet    cache: zone means and scores per run, zone and step (3-hourly)
  data/weather/zone_features.parquet  one row per (stage, zone, event_ts)
Safe to re-run: only runs that are not in the cache (or were re-fetched since) are read. While the backfill still adds
train-window runs, the PCA is refitted whenever more of them are on disk than it was fitted on, and every score is
then recomputed. Memory: one grid (~0.7 M values) at a time, ~0.1 GB of cross-products, a ~2 M-row output.

Run: uv run python -m eu_power_desk.weather
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from . import calendars, scoring
from .common import DATA, berlin_ts, setup_logging, stage_runs, write_parquet

PARAMS = ("100u", "100v", "ssrd", "2t", "10u", "10v")  # as fetched by ecmwf.py
VARS = ("ws100", "ws100_cube", "ssrd_flux", "t2m", "ws10")
N_PC = 3
PCS = [f"{v}_pc{k}" for v in VARS for k in range(1, N_PC + 1)]
FEATURES = [*VARS, *PCS]
INTERVAL = [c for c in FEATURES if c.startswith("ssrd_flux")]  # 3-h means; the rest are instantaneous
FIRST_DAY = date(2024, 3, 7)  # first delivery day with 100u/100v/ssrd in both runs
FIT_END = scoring.VALIDATION[0]  # the PCA sees delivery days before this only
LAT_MAX, LON_MIN, RES = 64.0, -6.0, 0.25  # north-west corner and spacing of the ecmwf.py crop
RANGES = {"ws100": (0, 60), "ws100_cube": (0, 60 ** 3), "ssrd_flux": (0, 1400), "t2m": (-60, 50), "ws10": (0, 60)}
TABLE = DATA / "weather" / "zone_features.parquet"
META = ["stage", "delivery_date", "run_date", "cycle", "issue_ts", "available_ts", "ingested_ts"]


# ---------------------------------------------------------------- grid -> per-point variables

def load_mask(path: Path) -> pd.DataFrame:
    """Grid points of every zone (sorted by zone) with grid indices i, j and normalised cos(lat) weights w."""
    m = pd.read_parquet(path).sort_values("zone", kind="stable").reset_index(drop=True)
    m["i"] = np.rint((LAT_MAX - m["lat"].to_numpy(float)) / RES).astype(int)
    m["j"] = np.rint((m["lon"].to_numpy(float) - LON_MIN) / RES).astype(int)
    w = np.cos(np.radians(m["lat"].to_numpy(float)))
    m["w"] = w / m.assign(w=w).groupby("zone")["w"].transform("sum").to_numpy()
    return m


def zone_slices(pts: pd.DataFrame) -> dict[str, np.ndarray]:
    return {z: np.flatnonzero(pts["zone"].to_numpy() == z) for z in pts["zone"].unique()}


def run_fields(grid: pd.DataFrame, steps: list[int], pts: pd.DataFrame) -> np.ndarray:
    """(6 params, n_steps, n_points) at the mask points; NaN where the grid has no value."""
    i = np.rint((LAT_MAX - grid["lat"].to_numpy(float)) / RES).astype(int)
    j = np.rint((grid["lon"].to_numpy(float) - LON_MIN) / RES).astype(int)
    k = pd.Index(pts["i"].to_numpy() * 1000 + pts["j"].to_numpy()).get_indexer(i * 1000 + j)
    p = pd.Categorical(grid["param"].to_numpy(), categories=PARAMS).codes
    s = pd.Index(steps).get_indexer(grid["step"].to_numpy())
    keep = (k >= 0) & (p >= 0) & (s >= 0)
    out = np.full((len(PARAMS), len(steps), len(pts)), np.nan)
    out[p[keep], s[keep], k[keep]] = grid["value"].to_numpy(float)[keep]
    return out


def derive(fields: np.ndarray, steps: list[int]) -> dict[str, np.ndarray]:
    """Per-point variables, each (n_steps, n_points). ssrd_flux row t = mean flux over (step t-1, step t]; row 0 NaN."""
    u100, v100, ssrd, t2, u10, v10 = fields
    ws100 = np.hypot(u100, v100)
    flux = np.full_like(ssrd, np.nan)
    flux[1:] = np.diff(ssrd, axis=0) / (np.diff(steps) * 3600.0)[:, None]
    return {"ws100": ws100, "ws100_cube": ws100 ** 3, "ssrd_flux": flux, "t2m": t2 - 273.15,
            "ws10": np.hypot(u10, v10)}


# ---------------------------------------------------------------- PCA (train window only)

def first_decision(fit_end: date = FIT_END) -> pd.Timestamp:
    """The earliest decision (FCR stage) for delivery day fit_end: nothing published later may enter the fit."""
    return pd.Timestamp(min(r[4] for r in stage_runs(fit_end)))


class Moments:
    """Running sums of the rows of x (samples x points), shifted by the first batch's mean for precision."""

    def __init__(self) -> None:
        self.n, self.shift, self.s1, self.s2 = 0, None, None, None

    def add(self, x: np.ndarray) -> None:
        x = x[~np.isnan(x).any(axis=1)]
        if not len(x):
            return
        if self.shift is None:
            self.shift = x.mean(axis=0)
            self.s1, self.s2 = np.zeros(x.shape[1]), np.zeros((x.shape[1], x.shape[1]))
        d = x - self.shift
        self.n += len(d)
        self.s1 += d.sum(axis=0)
        self.s2 += d.T @ d

    def pca(self, n_pc: int):
        """(mean, sd, loadings (points x n_pc), explained variance ratio (n_pc,)) of the correlation-matrix PCA."""
        m = self.s1 / self.n
        cov = self.s2 / self.n - np.outer(m, m)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        sd = np.where(sd > 0, sd, 1.0)
        corr = cov / np.outer(sd, sd)
        val, vec = np.linalg.eigh(corr)
        val, vec = val[::-1][:n_pc], vec[:, ::-1][:, :n_pc]
        vec = vec * np.sign(vec[np.abs(vec).argmax(axis=0), np.arange(vec.shape[1])])
        return self.shift + m, sd, vec, val / np.trace(corr)


def fit_pca(samples, pts: pd.DataFrame, n_pc: int = N_PC, fit_end: date = FIT_END) -> pd.DataFrame | None:
    """Train-only PCA per zone and variable. samples: iterable of (delivery_date, available_ts, derived); only
    delivery days before fit_end, published before its first decision, are used. One row per (zone, var, grid point):
    mean, sd, load1.., ev1..; the fit's first / last delivery day, run count and latest available_ts are repeated."""
    zones = zone_slices(pts)
    mom = {(z, v): Moments() for z in zones for v in VARS}
    days, avail = [], []
    for d, a, derived in samples:
        if d >= fit_end or a >= first_decision(fit_end):
            continue
        days.append(d)
        avail.append(a)
        for z, cols in zones.items():
            for v in VARS:
                mom[z, v].add(derived[v][:, cols])
    if not days:
        return None
    frames = []
    for (z, v), m in mom.items():
        if len(zones[z]) < n_pc:
            raise ValueError(f"{z} has {len(zones[z])} grid points, fewer than {n_pc} components")
        mean, sd, load, ev = m.pca(n_pc)
        zp = pts.iloc[zones[z]]
        frames.append(pd.DataFrame({"zone": z, "var": v, "lat": zp["lat"].to_numpy(), "lon": zp["lon"].to_numpy(),
                                    "mean": mean, "sd": sd, **{f"load{k + 1}": load[:, k] for k in range(n_pc)},
                                    **{f"ev{k + 1}": ev[k] for k in range(n_pc)}, "n_samples": m.n}))
    pca = pd.concat(frames, ignore_index=True)
    num = pca[["mean", "sd", *[f"load{k + 1}" for k in range(n_pc)]]].to_numpy(np.float64)
    return pca.assign(fit_first=min(days), fit_last=max(days), fit_runs=len(days),
                      fit_available_max=pd.Timestamp(max(avail)),
                      pca_id=hashlib.sha256(num.tobytes()).hexdigest()[:12])


def pca_arrays(pca: pd.DataFrame | None, pts: pd.DataFrame) -> dict | None:
    """(zone, var) -> (mean, sd, loadings) in the mask's point order; None if the PCA does not match the mask."""
    if pca is None:
        return None
    out = {}
    for (z, v), g in pca.groupby(["zone", "var"], sort=False):
        zp = pts[pts["zone"] == z]
        if len(g) != len(zp) or not (np.allclose(g["lat"], zp["lat"]) and np.allclose(g["lon"], zp["lon"])):
            return None
        out[z, v] = (g["mean"].to_numpy(), g["sd"].to_numpy(), g[[f"load{k + 1}" for k in range(N_PC)]].to_numpy())
    return out if len(out) == len(VARS) * pts["zone"].nunique() else None


# ---------------------------------------------------------------- per run: zone values at the steps

def zone_values(derived: dict, pts: pd.DataFrame, arrays: dict | None) -> np.ndarray:
    """(n_zones, n_steps, len(FEATURES)): cos(lat)-weighted zone means (flux not clipped yet), then PCA scores."""
    zones = zone_slices(pts)
    w = pts["w"].to_numpy()
    n_steps = next(iter(derived.values())).shape[0]
    out = np.full((len(zones), n_steps, len(FEATURES)), np.nan)
    for zi, (z, cols) in enumerate(zones.items()):
        for vi, v in enumerate(VARS):
            x = derived[v][:, cols]
            out[zi, :, vi] = x @ w[cols]
            if arrays is not None:
                mean, sd, load = arrays[z, v]
                out[zi, :, len(VARS) + vi * N_PC: len(VARS) + (vi + 1) * N_PC] = ((x - mean) / sd) @ load
    return out


def to_slots(valid: pd.DatetimeIndex, values: np.ndarray, delivery: date) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """3-hourly zone values (n_zones, n_steps, FEATURES) -> the delivery day's quarter-hours (n_zones, n_slots, ...).

    Instantaneous columns: linear at the slot midpoint. Interval columns (ssrd): PCHIP through the cumulative energy,
    differenced over each slot (keeps every 3-h mean); the zone flux is clipped at 0 first."""
    ev = pd.date_range(berlin_ts(delivery, 0), berlin_ts(delivery, 24), freq="15min", inclusive="left")
    t = (valid - valid[0]).total_seconds().to_numpy()
    s = (ev - valid[0]).total_seconds().to_numpy()
    if s[0] < t[0] or s[-1] + 900 > t[-1]:
        raise ValueError(f"run steps {valid[0]} .. {valid[-1]} do not cover delivery day {delivery}")
    out = np.empty((values.shape[0], len(ev), values.shape[2]))
    inst = [FEATURES.index(c) for c in FEATURES if c not in INTERVAL]
    mid = s + 450.0
    k = np.clip(np.searchsorted(t, mid, side="right") - 1, 0, len(t) - 2)
    a = ((mid - t[k]) / (t[k + 1] - t[k]))[None, :, None]
    out[:, :, inst] = values[:, k][:, :, inst] * (1 - a) + values[:, k + 1][:, :, inst] * a
    for c in [FEATURES.index(c) for c in INTERVAL]:
        flux = values[:, 1:, c]
        if FEATURES[c] == "ssrd_flux":
            flux = np.clip(flux, 0, None)
        if np.isnan(flux).any():
            out[:, :, c] = np.nan
            continue
        cum = np.concatenate([np.zeros((len(flux), 1)), np.cumsum(flux * np.diff(t), axis=1)], axis=1)
        f = PchipInterpolator(t, cum, axis=1)
        out[:, :, c] = (f(s + 900) - f(s)) / 900.0
    return ev, out


# ---------------------------------------------------------------- runs on disk

def run_paths(root: Path, run_date: date, cycle: int) -> tuple[Path, Path]:
    part = f"run_date={run_date:%Y%m%d}/cycle={cycle:02d}z"
    return root / "nwp_grid" / part / "grid.parquet", root / "raw" / "ecmwf" / "manifest" / part / "manifest.parquet"


def run_info(root: Path, delivery: date, stage: str) -> dict:
    """The run a decision stage uses for a delivery day, as ecmwf.py left it on disk: steps, decision and the
    manifest-based status. complete = every message of every step is there and passed its checks."""
    _, rd, cycle, steps, dec = next(r for r in stage_runs(delivery) if r[0] == stage)
    row = {"stage": stage, "delivery_date": delivery, "run_date": rd, "cycle": cycle, "steps": steps,
           "issue_ts": pd.Timestamp(datetime(rd.year, rd.month, rd.day, cycle), tz="UTC"),
           "decision_ts": pd.Timestamp(dec), "available_ts": pd.NaT, "ingested_ts": pd.NaT,
           "complete": False, "problem": "no manifest"}
    gp, mp = run_paths(root, rd, cycle)
    if gp.exists() and mp.exists():
        man = pd.read_parquet(mp, columns=["param", "step", "issue_ts", "publisher_ts", "all_checks_ok",
                                           "ingested_ts"])
        ok = (len(man) == len(PARAMS) * len(steps) and bool(man["all_checks_ok"].all())
              and sorted(set(man["step"])) == steps and set(man["param"]) == set(PARAMS)
              and (man["issue_ts"] == row["issue_ts"]).all())
        row.update(available_ts=man["publisher_ts"].max(), ingested_ts=man["ingested_ts"].max(), complete=ok,
                   problem="" if ok else f"{len(man)} of {len(PARAMS) * len(steps)} messages, missing steps "
                                         f"{[s for s in steps if s not in set(man['step'])]}, "
                                         f"failed checks {int((~man['all_checks_ok']).sum())}")
    return row


def discover(root: Path) -> pd.DataFrame:
    """Every run folder ecmwf.py wrote that a decision stage uses (run_info of each)."""
    rows = []
    for gp in sorted((root / "nwp_grid").glob("run_date=*/cycle=*/grid.parquet")):
        rd = datetime.strptime(gp.parent.parent.name.split("=")[1], "%Y%m%d").date()
        cycle = int(gp.parent.name.split("=")[1][:2])
        rows += [run_info(root, d, st) for d in (rd + timedelta(days=1), rd + timedelta(days=2))
                 for st, r, c, _, _ in stage_runs(d) if (r, c) == (rd, cycle)]
    cols = ["stage", "delivery_date", "run_date", "cycle", "steps", "issue_ts", "decision_ts", "available_ts",
            "ingested_ts", "complete", "problem"]
    return pd.DataFrame(rows, columns=cols)


def read_derived(root: Path, run, pts: pd.DataFrame) -> dict | None:
    """Per-point variables of one run, or None if the grid misses a value at a mask point."""
    grid = pd.read_parquet(run_paths(root, run.run_date, run.cycle)[0],
                           columns=["step", "param", "lat", "lon", "value"])
    fields = run_fields(grid, run.steps, pts)
    return None if np.isnan(fields).any() else derive(fields, run.steps)


def native_frame(run, values: np.ndarray, zones: list[str], pca_id: str) -> pd.DataFrame:
    """Cache rows of one run: one per (zone, step)."""
    valid = run.issue_ts + pd.to_timedelta(run.steps, unit="h")
    nz, ns, _ = values.shape
    df = pd.DataFrame(values.reshape(nz * ns, -1), columns=FEATURES)
    meta = {c: getattr(run, c) for c in META}
    return df.assign(**meta, pca_id=pca_id, zone=np.repeat(zones, ns), valid_ts=valid[np.tile(np.arange(ns), nz)])[
        [*META, "pca_id", "zone", "valid_ts", *FEATURES]]


def slots_table(native: pd.DataFrame) -> pd.DataFrame:
    """The cache (3-hourly, per run) on the 15-min delivery slots: one row per (stage, zone, event_ts)."""
    frames = []
    for _, g in native.groupby(["run_date", "cycle"], sort=True):
        g = g.sort_values(["zone", "valid_ts"])
        zones = g["zone"].unique()
        valid = pd.DatetimeIndex(g["valid_ts"].iloc[: len(g) // len(zones)])
        ev, vals = to_slots(valid, g[FEATURES].to_numpy(float).reshape(len(zones), len(valid), -1),
                            g["delivery_date"].iloc[0])
        df = pd.DataFrame(vals.reshape(-1, len(FEATURES)).astype(np.float32), columns=FEATURES)
        first = g.iloc[0]
        frames.append(df.assign(**{c: first[c] for c in META}, zone=np.repeat(zones, len(ev)),
                                event_ts=ev[np.tile(np.arange(len(ev)), len(zones))]))
    cols = ["stage", "zone", "delivery_date", "event_ts", "run_date", "cycle", "issue_ts", "available_ts",
            "ingested_ts", *FEATURES]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols].sort_values(["stage", "zone", "event_ts"], ignore_index=True)


def stored_slots(root: Path, runs: list[dict]) -> tuple[pd.DataFrame, str]:
    """(slot table, pca_id) of these complete runs (run_info dicts), scored with the PCA stored in pca.parquet.

    For the live job: never fits a PCA, reads only these runs and writes nothing. A run whose grid misses a mask
    point is left out. Same values as build()'s table for the same PCA."""
    pts = load_mask(root / "zones" / "grid_mask.parquet")
    pca = pd.read_parquet(root / "weather" / "pca.parquet")
    arrays, pca_id = pca_arrays(pca, pts), pca["pca_id"].iloc[0]
    if arrays is None:
        raise RuntimeError("pca.parquet does not match the zone grid mask")
    zones, native = list(zone_slices(pts)), []
    for r in pd.DataFrame(runs).itertuples():
        derived = read_derived(root, r, pts)
        if derived is not None:
            native.append(native_frame(r, zone_values(derived, pts, arrays), zones, pca_id))
    return slots_table(pd.concat(native, ignore_index=True) if native else pd.DataFrame(columns=["run_date", "cycle"])), pca_id


# ---------------------------------------------------------------- build

def build(root: Path = DATA, log=None, checkpoint: int = 200) -> dict:
    """Fit (if needed) and apply the PCA, update the cache, write the slot table. Returns the pieces for the REPORT."""
    say = log.info if log else (lambda *a: None)
    out = root / "weather"
    pts = load_mask(root / "zones" / "grid_mask.parquet")
    zones = list(zone_slices(pts))
    runs = discover(root)
    good = runs[runs["complete"]]
    bad_grid = []

    train = good[(good["delivery_date"] < FIT_END) & (good["available_ts"] < first_decision())]
    pca = pd.read_parquet(out / "pca.parquet") if (out / "pca.parquet").exists() else None
    arrays = pca_arrays(pca, pts)
    if len(train) and (arrays is None or len(train) > int(pca["fit_candidates"].iloc[0])):
        old_id = "none" if pca is None else pca["pca_id"].iloc[0]
        say("fitting the PCA on %d train-window runs (%s .. %s)", len(train), train["delivery_date"].min(),
            train["delivery_date"].max())

        def samples():
            for r in train.itertuples():
                derived = read_derived(root, r, pts)
                if derived is not None:
                    yield r.delivery_date, r.available_ts, derived

        pca = fit_pca(samples(), pts)
        if pca is not None:  # fit_candidates: train runs on disk at fit time (refit when the backfill adds more)
            pca = pca.assign(fit_candidates=len(train))
            write_parquet(pca, out / "pca.parquet")
            say("PCA changed: %s -> %s (every score is recomputed; rebuild the panel and re-run models that use them)",
                old_id, pca["pca_id"].iloc[0])
        arrays = pca_arrays(pca, pts)
    pca_id = pca["pca_id"].iloc[0] if arrays is not None else "none"

    cache_p = out / "zone_native.parquet"
    cache = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=[*META, "pca_id", "zone"])
    if len(cache):  # keep runs still complete on disk, fetched at the same time, scored with the current PCA
        key = good[["run_date", "cycle", "ingested_ts"]].assign(pca_id=pca_id)
        cache = cache.merge(key, on=["run_date", "cycle", "ingested_ts", "pca_id"])
    done = set(zip(cache["run_date"], cache["cycle"]))
    todo = [r for r in good.itertuples() if (r.run_date, r.cycle) not in done]
    say("%d complete runs on disk, %d in the cache, %d to process (PCA %s)", len(good), len(done), len(todo), pca_id)
    new = []

    def flush(cache, new):
        if new:
            cache = pd.concat([cache, *new], ignore_index=True) if len(cache) else pd.concat(new, ignore_index=True)
        write_parquet(cache, cache_p)
        return cache

    for n, r in enumerate(todo, 1):
        derived = read_derived(root, r, pts)
        if derived is None:
            bad_grid.append(f"{r.run_date} {r.cycle:02d}z: grid misses values at mask points")
            continue
        new.append(native_frame(r, zone_values(derived, pts, arrays), zones, pca_id))
        if n % checkpoint == 0:
            cache, new = flush(cache, new), []
            say("processed %d/%d runs", n, len(todo))
    cache = flush(cache, new)
    table = slots_table(cache)
    write_parquet(table, out / "zone_features.parquet")
    return {"runs": runs, "pca": pca if arrays is not None else None, "native": cache, "table": table,
            "processed": len(todo) - len(bad_grid), "bad_grid": bad_grid}


# ---------------------------------------------------------------- REPORT

def day_ranges(days) -> list[str]:
    """Consecutive dates as 'first..last' strings."""
    days, out = sorted(days), []
    for d in days:
        if out and d - out[-1][1] == timedelta(days=1):
            out[-1][1] = d
        else:
            out.append([d, d])
    return [f"{a}" if a == b else f"{a}..{b}" for a, b in out]


def report(res: dict, log) -> None:
    runs, pca, native, table = res["runs"], res["pca"], res["native"], res["table"]
    good = runs[runs["complete"]]
    log.info("REPORT weather: %d runs on disk, %d complete, %d processed now, %d rows in the slot table",
             len(runs), len(good), res["processed"], len(table))
    bad = runs[~runs["complete"]]
    log.info("REPORT incomplete runs (skipped, features missing): %d %s", len(bad) + len(res["bad_grid"]),
             [f"{r.run_date} {r.cycle:02d}z: {r.problem}" for r in bad.head(20).itertuples()] + res["bad_grid"])
    if len(good):
        last = good["delivery_date"].max()
        for stage in ("FCR", "DA"):
            have = set(good.loc[good["stage"] == stage, "delivery_date"])
            missing = [d for d in scoring.days_between(FIRST_DAY, last) if d not in have]
            log.info("REPORT %s stage: runs for %d delivery days %s .. %s; missing %d: %s", stage, len(have),
                     FIRST_DAY, last, len(missing), day_ranges(missing)[:20])
        late = good[good["available_ts"] >= good["decision_ts"]]
        log.info("REPORT runs published at or after their own stage's decision (their features stay out): %d %s",
                 len(late), [f"{r.stage} {r.delivery_date} published {r.available_ts}"
                             for r in late.head(20).itertuples()])
        lag = (good["decision_ts"] - good["available_ts"]).dt.total_seconds() / 3600
        log.info("REPORT margin decision - available_ts, hours: %s",
                 lag.groupby(good["stage"]).describe()[["min", "50%", "max"]].round(2).to_dict("index"))
    if pca is not None:
        p = pca.iloc[0]
        log.info("REPORT PCA %s: fit on %d runs, delivery days %s .. %s (< %s: %s), latest input %s (< first "
                 "decision %s: %s)", p["pca_id"], p["fit_runs"], p["fit_first"], p["fit_last"], FIT_END,
                 p["fit_last"] < FIT_END, p["fit_available_max"], first_decision(),
                 p["fit_available_max"] < first_decision())
        ev = pca.drop_duplicates(["zone", "var"]).set_index(["zone", "var"])
        cum = (100 * ev[[f"ev{k + 1}" for k in range(N_PC)]].sum(axis=1)).unstack("var")[list(VARS)]
        log.info("REPORT PCA explained variance of pc1..pc%d, %% (pc1 alone in brackets):\n%s", N_PC,
                 cum.round(1).astype(str).add(" (").add((100 * ev["ev1"]).unstack("var")[list(VARS)].round(1)
                                                        .astype(str)).add(")").to_string())
    if len(table):
        n = table.groupby(["stage", "zone", "delivery_date"]).size()
        want = n.index.get_level_values("delivery_date").map(lambda d: int(calendars.day_hours(d) * 4))
        log.info("REPORT rows per stage-zone-day match the DST calendar (92/96/100): %s (%d groups)",
                 bool((n.to_numpy() == want).all()), len(n))
        for v, (lo, hi) in RANGES.items():
            x = table[v]
            log.info("REPORT %-10s %10.2f .. %10.2f  outside [%g, %g]: %d, missing: %d", v, x.min(), x.max(), lo, hi,
                     int(((x < lo) | (x > hi)).sum()), int(x.isna().sum()))
        log.info("REPORT PCA scores: min %.2f, max %.2f, missing %d", table[PCS].min().min(), table[PCS].max().max(),
                 int(table[PCS].isna().any(axis=1).sum()))
        flux = native["ssrd_flux"].dropna()
        log.info("REPORT ssrd zone flux below 0 before clipping: %d of %d 3-h values (min %.3f W/m2; below -10 "
                 "would be a real problem: %d)", int((flux < 0).sum()), len(flux), flux.min(), int((flux < -10).sum()))


def main() -> None:
    log = setup_logging("weather")
    res = build(DATA, log)
    report(res, log)


if __name__ == "__main__":
    main()
