"""ECMWF IFS 0.25 deg weather forecasts: byte-range downloader (default: 3-day test only).

For each delivery day D it fetches the two runs the bids use:
  FCR stage: 12z run of D-2, steps 33..60 every 3 h
  DA stage:  00z run of D-1, steps 21..48 every 3 h
and for each step file downloads only 6 fields (100u, 100v, ssrd, 2t, 10u, 10v) by HTTP byte
range, using the file's .index. Each field is checked, decoded and cropped to Europe.

Writes
  data/raw/ecmwf/manifest/run_date=YYYYMMDD/cycle=HHz/manifest.parquet  what was fetched (url, offset, length, sha256, ...)
  data/nwp_grid/run_date=YYYYMMDD/cycle=HHz/grid.parquet                 cropped values, long format
Raw GRIB bytes are not kept: the public bucket is the archive and the manifest can re-fetch them.

Run: uv run python -m eu_power_desk.ecmwf [YYYY-MM-DD ...]   (no dates = the 3 test days)
     uv run python -m eu_power_desk.ecmwf --from 2024-03-07 [--to YYYY-MM-DD]   (backfill; default --to today)
Safe to re-run: a run whose manifest and grid are on disk with all 60 fields checked is skipped, so a stopped
backfill resumes where it was. Incomplete runs are fetched again.
Disk guard: before each run it checks the free disk space and stops (exit code 1) below MIN_FREE_GB.
Data: ECMWF open data, CC BY 4.0. Credit "(c) ECMWF" and "based on data and products of ECMWF".
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime
from urllib.parse import quote

import eccodes
import numpy as np
import pandas as pd

from .common import DATA, UTC, Fetcher, free_gb, now_utc, setup_logging, stage_runs, write_parquet

BUCKET = "ecmwf-open-data"
GCS = f"https://storage.googleapis.com/{BUCKET}"
LIST = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
META = LIST + "/"
PARAMS = ("100u", "100v", "ssrd", "2t", "10u", "10v")
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 41.0, 64.0, -6.0, 25.0
EXPECTED_SHAPE = (93, 125)
FIRST_DAY = date(2024, 3, 7)  # first delivery day with 100u/100v/ssrd in both runs
# Far apart on purpose: start of history, mid-2025 summer, after the 2026-10-20 packing change.
TEST_DAYS = [date(2024, 3, 7), date(2025, 7, 15), date(2026, 11, 15)]
MIN_FREE_GB = 10.0  # the backfill stops before a run if less disk space than this is free


def object_path(run_date: date, cycle: int, step: int, ext: str) -> str:
    rd = f"{run_date:%Y%m%d}"
    return f"{rd}/{cycle:02d}z/ifs/0p25/oper/{rd}{cycle:02d}0000-{step}h-oper-fc.{ext}"


def time_created(f: Fetcher, obj: str) -> pd.Timestamp:
    meta = f.get(META + quote(obj, safe="")).json()
    return pd.Timestamp(meta["timeCreated"])


def missing_files(f: Fetcher, run_date: date, cycle: int, steps: list[int]) -> list[str]:
    """The run's .index and .grib2 files that are not in the bucket yet. One request: a run has ~170 files and a
    listing page holds 1000. The live job asks this before it downloads anything."""
    prefix = object_path(run_date, cycle, steps[0], "index").rsplit("/", 1)[0] + "/"
    items = f.get(LIST, params={"prefix": prefix, "fields": "items(name)"}).json().get("items", [])
    have = {i["name"] for i in items}
    return [o for s in steps for o in (object_path(run_date, cycle, s, "index"), object_path(run_date, cycle, s, "grib2"))
            if o not in have]


def same_field(keys: dict, param: str) -> bool:
    """True if the decoded message is `param`. 100 m wind is encoded two ways over time:
    shortName 100u/100v (paramId 228246/7), or u/v (paramId 131/132) at heightAboveGround=100."""
    if keys["shortName"] == param:
        return True
    return (
        param in ("100u", "100v")
        and keys["shortName"] == param[-1]
        and keys["typeOfLevel"] == "heightAboveGround"
        and int(keys["level"]) == 100
    )


def decode_and_crop(msg: bytes):
    gid = eccodes.codes_new_from_message(msg)
    try:
        keys = {
            k: eccodes.codes_get(gid, k)
            for k in ("shortName", "typeOfLevel", "level", "dataDate", "dataTime", "endStep", "Ni", "Nj",
                      "bitsPerValue", "packingType",
                      "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
                      "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "jScansPositively")
        }
        values = eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)
    ni, nj = keys["Ni"], keys["Nj"]
    grid = values.reshape(nj, ni)
    dj = keys["jDirectionIncrementInDegrees"] * (1 if keys["jScansPositively"] else -1)
    lats = np.round(keys["latitudeOfFirstGridPointInDegrees"] + dj * np.arange(nj), 4)
    lons = np.round((keys["longitudeOfFirstGridPointInDegrees"] + keys["iDirectionIncrementInDegrees"] * np.arange(ni) + 180) % 360 - 180, 4)
    rows = np.where((lats >= LAT_MIN) & (lats <= LAT_MAX))[0]
    cols = np.where((lons >= LON_MIN) & (lons <= LON_MAX))[0]
    cols = cols[np.argsort(lons[cols])]
    rows = rows[np.argsort(-lats[rows])]  # north to south
    crop = grid[np.ix_(rows, cols)].astype(np.float32)
    return keys, crop, lats[rows], lons[cols]


def fetch_run(f: Fetcher, stage: str, run_date: date, cycle: int, steps: list[int], log):
    issue_ts = pd.Timestamp(datetime(run_date.year, run_date.month, run_date.day, cycle, tzinfo=UTC))
    manifest, grids, problems = [], [], []
    for step in steps:
        idx_obj, grib_obj = object_path(run_date, cycle, step, "index"), object_path(run_date, cycle, step, "grib2")
        idx = f.get(f"{GCS}/{idx_obj}", final=(404,))
        if idx.status_code == 404:
            problems.append(f"step {step}: index missing")
            continue
        entries = [json.loads(line) for line in idx.text.splitlines() if line.strip()]
        wanted = [e for e in entries if e.get("levtype") == "sfc" and e.get("param") in PARAMS]
        found = sorted(e["param"] for e in wanted)
        if found != sorted(PARAMS):
            problems.append(f"step {step}: index has {found}")
        published = max(time_created(f, idx_obj), time_created(f, grib_obj))
        for e in wanted:
            off, length = int(e["_offset"]), int(e["_length"])
            r = f.get(f"{GCS}/{grib_obj}", headers={"Range": f"bytes={off}-{off + length - 1}"})
            msg = r.content
            checks = {
                "http_206": r.status_code == 206,
                "length": len(msg) == length,
                "grib_magic": msg[:4] == b"GRIB" and msg[-4:] == b"7777",
            }
            keys, crop, lats, lons = decode_and_crop(msg)
            checks.update(
                short_name=same_field(keys, e["param"]),
                data_date=keys["dataDate"] == int(f"{run_date:%Y%m%d}"),
                data_time=keys["dataTime"] == cycle * 100,
                step=int(keys["endStep"]) == step,
                crop_shape=crop.shape == EXPECTED_SHAPE,
            )
            for name, ok in checks.items():
                if not ok:
                    problems.append(f"step {step} {e['param']}: check '{name}' failed")
            manifest.append(
                {
                    "source": "ecmwf_ifs025_gcs", "stage": stage, "url": f"{GCS}/{grib_obj}",
                    "byte_offset": off, "byte_length": length, "sha256": hashlib.sha256(msg).hexdigest(),
                    "param": e["param"], "step": step, "issue_ts": issue_ts, "publisher_ts": published,
                    "bits_per_value": int(keys["bitsPerValue"]), "packing_type": keys["packingType"],
                    "all_checks_ok": all(checks.values()), "ingested_ts": pd.Timestamp(now_utc()),
                }
            )
            lat_g, lon_g = np.meshgrid(lats, lons, indexing="ij")
            grids.append(
                pd.DataFrame(
                    {
                        "issue_ts": issue_ts, "step": np.int16(step), "valid_ts": issue_ts + pd.Timedelta(hours=step),
                        "param": e["param"], "lat": lat_g.ravel().astype(np.float32), "lon": lon_g.ravel().astype(np.float32),
                        "value": crop.ravel(), "bits_per_value": np.int16(keys["bitsPerValue"]),
                        "available_ts": published,
                    }
                )
            )
    man = pd.DataFrame(manifest)
    grid = pd.concat(grids, ignore_index=True) if grids else pd.DataFrame()
    if not grid.empty:
        grid["ingested_ts"] = pd.Timestamp(now_utc())
    return man, grid, problems


def paths(run_date: date, cycle: int):
    part = f"run_date={run_date:%Y%m%d}/cycle={cycle:02d}z"
    return DATA / "raw" / "ecmwf" / "manifest" / part / "manifest.parquet", DATA / "nwp_grid" / part / "grid.parquet"


def run_done(run_date: date, cycle: int, steps: list[int]) -> bool:
    """True if this run is on disk complete: every field of every step fetched and all checks passed."""
    man_p, grid_p = paths(run_date, cycle)
    if not (man_p.exists() and grid_p.exists()):
        return False
    man = pd.read_parquet(man_p, columns=["all_checks_ok"])
    return len(man) == len(PARAMS) * len(steps) and bool(man["all_checks_ok"].all())


def sanity(grid: pd.DataFrame) -> tuple[list[str], float]:
    """Physical range checks. Returns (issues, minimum 3-hourly solar flux in W/m2)."""
    issues = []
    wide = grid.pivot_table(index=["step", "lat", "lon"], columns="param", values="value")
    t2m = wide["2t"]
    if not t2m.between(200, 330).all():
        issues.append(f"2t outside [200, 330] K: {t2m.min():.1f}..{t2m.max():.1f}")
    for u, v in (("100u", "100v"), ("10u", "10v")):
        ws = np.hypot(wide[u], wide[v])
        if not ws.between(0, 60).all():
            issues.append(f"wind {u[:-1]} m outside [0, 60] m/s: max {ws.max():.1f}")
    ssrd = wide["ssrd"].unstack(["lat", "lon"]).sort_index()  # steps x points, accumulated J/m2
    # De-accumulate to mean flux over each 3-h interval. Packing rounding can make it slightly
    # negative (worse at lower bits per value); more than -10 W/m2 would mean a real problem.
    flux = ssrd.diff().iloc[1:] / 10800.0
    min_flux = float(flux.values.min())
    if min_flux < -10:
        issues.append(f"solar flux below -10 W/m2: {min_flux:.1f}")
    return issues, min_flux


def store_run(f: Fetcher, stage: str, run_date: date, cycle: int, steps: list[int], log):
    """Fetch one run, check it, write its grid and manifest. Returns (manifest, lowest solar flux, problems).

    What arrived of an incomplete run is written too, but such a run never counts as done (run_done here,
    weather.run_info for the features), so the next call fetches it again."""
    man, grid, problems = fetch_run(f, stage, run_date, cycle, steps, log)
    if grid.empty:
        return man, float("nan"), [*problems, "no data"]
    issues, min_flux = sanity(grid)
    man_p, grid_p = paths(run_date, cycle)
    write_parquet(grid, grid_p)  # grid first: a run counts as done only once its manifest exists
    write_parquet(man, man_p)
    return man, min_flux, problems + issues


def main() -> None:
    ap = argparse.ArgumentParser(description="ECMWF IFS byte-range downloader")
    ap.add_argument("days", nargs="*", type=date.fromisoformat, help="delivery days (default: the 3 test days)")
    ap.add_argument("--from", dest="first", type=date.fromisoformat, help="backfill from this delivery day")
    ap.add_argument("--to", dest="last", type=date.fromisoformat, help="backfill up to this day (default today)")
    a = ap.parse_args()
    if a.first:
        days = list(pd.date_range(a.first, a.last or date.today(), freq="D").date)
    else:
        days = a.days or TEST_DAYS
    log = setup_logging("ecmwf")
    f = Fetcher("gcs", log, min_interval=0.25)
    rows, stopped = [], ""
    log.info("ecmwf: %d delivery days %s .. %s, %d runs, %.1f GB free", len(days), days[0], days[-1],
             2 * len(days), free_gb())
    for n, day in enumerate(days, 1):
        for stage, run_date, cycle, steps, decision_ts in stage_runs(day):
            row = {"day": day, "stage": stage, "run": f"{run_date} {cycle:02d}z", "status": "skipped", "mb": 0.0,
                   "late": False, "min_flux": float("nan"), "problems": ""}
            if run_done(run_date, cycle, steps):
                rows.append(row)
                continue
            free = free_gb()
            if free < MIN_FREE_GB:
                stopped = f"only {free:.1f} GB free (< {MIN_FREE_GB:.0f}) before {day} {stage} run {row['run']}"
                break
            man, row["min_flux"], problems = store_run(f, stage, run_date, cycle, steps, log)
            if len(man):
                row["late"] = bool(man["publisher_ts"].max() >= pd.Timestamp(decision_ts))
                row["mb"] = man["byte_length"].sum() / 1e6
            row["status"] = "problems" if problems else "ok"
            row["problems"] = "; ".join(problems)[:300]
            for p in problems:
                log.warning("PROBLEM %s %s run %s: %s", day, stage, row["run"], p)
            log.info("%s %s run %s: %s, %d messages, %.1f MB%s", day, stage, row["run"], row["status"], len(man),
                     row["mb"], ", PUBLISHED AFTER THE DEADLINE" if row["late"] else "")
            rows.append(row)
        if stopped:
            break
        if n % 25 == 0:
            done = pd.DataFrame(rows)
            log.info("progress %d/%d days, %.1f GB downloaded so far, %.1f GB free", n, len(days),
                     done["mb"].sum() / 1e3, free_gb())

    r = pd.DataFrame(rows, columns=["day", "stage", "run", "status", "mb", "late", "min_flux", "problems"])
    kept = sum(p.stat().st_size for p in (DATA / "nwp_grid").rglob("grid.parquet")) / 1e9
    counts = r["status"].value_counts().to_dict()
    log.info("REPORT ecmwf %s .. %s: %d runs: %s; downloaded %.2f GB; grid kept on disk %.2f GB",
             days[0], days[-1], len(r), counts, r["mb"].sum() / 1e3, kept)
    bad = r[r["status"] == "problems"]
    log.info("REPORT runs with problems (fetched again on the next run): %d %s", len(bad),
             bad[["day", "stage", "run", "problems"]].head(20).to_dict("records") if len(bad) else "")
    late = r[r["late"].astype(bool)]
    log.info("REPORT runs published at or after their bid deadline: %d %s", len(late),
             late[["day", "stage", "run"]].head(20).to_dict("records") if len(late) else "")
    if r["min_flux"].notna().any():
        log.info("REPORT lowest 3-h solar flux %.2f W/m2 (rounding noise; clip to 0)", r["min_flux"].min())
    log.info("DONE requests=%d retries=%d statuses=%s", f.n_requests, f.n_retries, dict(f.status_counts))
    if stopped:
        log.error("STOPPED by the disk guard: %s. Free space, then rerun the same command to resume.", stopped)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
