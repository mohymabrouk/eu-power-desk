"""Weather zone features on small synthetic grids: zone means, de-accumulation, 15-min slots, train-only PCA, cache."""

import logging
import subprocess
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import features, scoring, weather
from eu_power_desk.common import berlin_ts, stage_runs

MASK = pd.DataFrame({  # 0.25 deg points inside the ecmwf crop; zones need >= N_PC points
    "zone": ["DE-LU"] * 4 + ["NL"] * 3,
    "lat": [54.0, 54.0, 48.0, 48.0, 52.0, 52.5, 53.0],
    "lon": [9.0, 12.0, 9.0, 12.0, 5.0, 5.0, 6.0],
}).astype({"lat": "float32", "lon": "float32"})
OUTSIDE = (60.0, 20.0)  # a grid point in no zone: must be ignored


def fields(issue: pd.Timestamp, steps, lat, lon, seed: int) -> dict:
    """Smooth synthetic fields (n_steps, n_points) per ECMWF parameter, plus a little seeded noise."""
    rng = np.random.default_rng(seed)
    hours = np.array([(issue + pd.Timedelta(hours=s)).hour for s in steps], dtype=float)[:, None]
    day = np.sin(2 * np.pi * (hours - 6) / 24)
    noise = lambda: rng.normal(0, 0.3, (len(steps), len(lat)))  # noqa: E731
    u = 5 + 3 * day + 0.2 * (lat - 52) + 0.1 * (lon - 8) + rng.normal(0, 1) + noise()
    v = 2 + np.cos(2 * np.pi * hours / 24) - 0.1 * (lat - 52) + noise()
    # ssrd: accumulated since the run start; the flux over each 3-h interval ends at the step
    flux = np.clip(400 * day, 0, None) * (1 + 0.02 * (lon - 8)) + np.abs(noise())
    acc = 2e6 + np.cumsum(flux * 10800, axis=0)
    t2 = 283 + 5 * day - 0.5 * (lat - 52) + rng.normal(0, 2) + noise()
    return {"100u": u, "100v": v, "ssrd": acc, "2t": t2, "10u": 0.6 * u, "10v": 0.6 * v}


def grid_frame(issue, steps, f, lat, lon) -> pd.DataFrame:
    """Long format as written by ecmwf.py (only the columns weather.py reads matter)."""
    rows = []
    for p, arr in f.items():
        for k, s in enumerate(steps):
            rows.append(pd.DataFrame({"issue_ts": issue, "step": np.int16(s), "valid_ts": issue + pd.Timedelta(hours=s),
                                      "param": p, "lat": lat.astype(np.float32), "lon": lon.astype(np.float32),
                                      "value": arr[k].astype(np.float32), "bits_per_value": np.int16(16)}))
    return pd.concat(rows, ignore_index=True)


def write_run(root, delivery, stage, seed=0, published=None, ingested="2026-12-16 10:00", broken=False):
    """Grid + manifest of the run `stage` uses for `delivery`, as ecmwf.py lays them out under root."""
    run = {s: (rd, c, steps) for s, rd, c, steps, _ in stage_runs(delivery)}[stage]
    rd, cycle, steps = run
    issue = pd.Timestamp(rd).tz_localize("UTC") + pd.Timedelta(hours=cycle)
    published = pd.Timestamp(published, tz="UTC") if published else issue + pd.Timedelta(hours=7, minutes=34)
    lat = np.append(MASK["lat"].to_numpy(float), OUTSIDE[0])
    lon = np.append(MASK["lon"].to_numpy(float), OUTSIDE[1])
    gp, mp = weather.run_paths(root, rd, cycle)
    gp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    grid_frame(issue, steps, fields(issue, steps, lat, lon, seed), lat, lon).to_parquet(gp)
    man = pd.DataFrame([{"stage": stage, "param": p, "step": s, "issue_ts": issue,
                         "publisher_ts": published - pd.Timedelta(seconds=len(steps) - 1 - k), "all_checks_ok": True,
                         "ingested_ts": pd.Timestamp(ingested, tz="UTC")}
                        for k, s in enumerate(steps) for p in weather.PARAMS])
    man.loc[0, "all_checks_ok"] = not broken
    man.to_parquet(mp)
    return published


@pytest.fixture
def root(tmp_path):
    (tmp_path / "zones").mkdir()
    MASK.to_parquet(tmp_path / "zones" / "grid_mask.parquet")
    return tmp_path


@pytest.fixture
def pts(root):
    return weather.load_mask(root / "zones" / "grid_mask.parquet")


def derived_of(issue, steps, pts, seed=0):
    lat, lon = pts["lat"].to_numpy(float), pts["lon"].to_numpy(float)
    g = grid_frame(issue, steps, fields(issue, steps, lat, lon, seed), lat, lon)
    return weather.derive(weather.run_fields(g, steps, pts), steps)


ISSUE, STEPS = pd.Timestamp("2025-06-14 00:00", tz="UTC"), list(range(21, 49, 3))  # DA run for 2025-06-15


# ---------------------------------------------------------------- zone values

def test_zone_mean_is_area_weighted_and_a_mean_of_cubes(pts):
    d = derived_of(ISSUE, STEPS, pts)
    vals = weather.zone_values(d, pts, None)
    de = (pts["zone"] == "DE-LU").to_numpy()
    w = np.cos(np.radians(pts.loc[de, "lat"].to_numpy(float)))
    ws = d["ws100"][:, de]
    col = weather.FEATURES.index
    assert np.allclose(vals[0, :, col("ws100")], np.average(ws, axis=1, weights=w))
    assert np.allclose(vals[0, :, col("ws100_cube")], np.average(ws ** 3, axis=1, weights=w))
    assert not np.allclose(vals[0, :, col("ws100_cube")], vals[0, :, col("ws100")] ** 3)  # not the cube of the mean
    assert not np.allclose(vals[0, :, col("ws100")], ws.mean(axis=1))  # the weights matter (54N vs 48N)
    assert np.allclose(vals[0, :, col("t2m")] + 273.15, np.average(d["t2m"][:, de] + 273.15, axis=1, weights=w))
    assert np.isnan(vals[:, :, len(weather.VARS):]).all()  # no PCA given: no scores


def test_ssrd_is_de_accumulated_to_a_flux(pts):
    lat, lon = pts["lat"].to_numpy(float), pts["lon"].to_numpy(float)
    f = fields(ISSUE, STEPS, lat, lon, 0)
    g = grid_frame(ISSUE, STEPS, f, lat, lon)
    d = weather.derive(weather.run_fields(g, STEPS, pts), STEPS)
    acc = g[g["param"] == "ssrd"].pivot_table(index="step", columns=["lat", "lon"], values="value")
    assert np.isnan(d["ssrd_flux"][0]).all()  # no step before the first one
    want = np.diff(np.stack([f["ssrd"][k].astype(np.float32) for k in range(len(STEPS))]), axis=0) / 10800
    assert np.allclose(d["ssrd_flux"][1:], want, atol=1e-3) and acc.shape == (10, len(pts))


def test_run_fields_ignore_points_outside_the_mask_and_flag_gaps(pts):
    lat = np.append(pts["lat"].to_numpy(float), OUTSIDE[0])
    lon = np.append(pts["lon"].to_numpy(float), OUTSIDE[1])
    g = grid_frame(ISSUE, STEPS, fields(ISSUE, STEPS, lat, lon, 0), lat, lon)
    assert not np.isnan(weather.run_fields(g, STEPS, pts)).any()
    gap = g.drop(index=g.index[(g["param"] == "2t") & (g["step"] == 30) & (g["lat"] == 52.0)])
    assert np.isnan(weather.run_fields(gap, STEPS, pts)).sum() == 1


# ---------------------------------------------------------------- 15-min slots

def zone_steps(n_zones=2):
    """3-hourly values for to_slots: t2m linear in time, ssrd flux interval means with a small negative one."""
    valid = pd.DatetimeIndex([ISSUE + pd.Timedelta(hours=s) for s in STEPS])
    vals = np.zeros((n_zones, len(STEPS), len(weather.FEATURES)))
    hours = np.asarray((valid - valid[0]).total_seconds() / 3600)
    vals[:, :, weather.FEATURES.index("t2m")] = 10 + 0.5 * hours
    flux = np.array([np.nan, 0.0, -0.4, 60.0, 350.0, 600.0, 380.0, 90.0, 0.5, 0.0])
    vals[:, :, weather.FEATURES.index("ssrd_flux")] = flux
    vals[:, :, weather.FEATURES.index("ssrd_flux_pc1")] = np.array([np.nan, -2, -2, -1, 1.5, 3, 1, -1, -2, -2])
    return valid, vals, flux


def test_instantaneous_values_are_linear_at_slot_midpoints():
    valid, vals, _ = zone_steps()
    ev, out = weather.to_slots(valid, vals, date(2025, 6, 15))
    mid_h = np.asarray((ev + pd.Timedelta(minutes=7.5) - valid[0]).total_seconds() / 3600)
    assert np.allclose(out[0, :, weather.FEATURES.index("t2m")], 10 + 0.5 * mid_h)
    assert ev[0] == pd.Timestamp("2025-06-14 22:00", tz="UTC") and len(ev) == 96  # Berlin midnight, CEST


def test_solar_flux_keeps_every_3h_mean_and_never_goes_negative():
    valid, vals, flux = zone_steps()
    ev, out = weather.to_slots(valid, vals, date(2025, 6, 15))
    s = pd.Series(out[0, :, weather.FEATURES.index("ssrd_flux")], index=ev)
    assert (s >= 0).all()
    by = s.groupby((s.index - valid[0]) // pd.Timedelta(hours=3)).agg(["mean", "size"])
    full = by[by["size"] == 12]  # 3-h intervals wholly inside the delivery day
    assert len(full) == 7
    assert np.allclose(full["mean"], np.clip(flux[1:], 0, None)[full.index], atol=1e-9)
    assert s.iloc[:20].abs().max() < 1e-9  # night to 03:00 UTC stays exactly 0, incl. the clipped -0.4 interval
    pc = pd.Series(out[0, :, weather.FEATURES.index("ssrd_flux_pc1")], index=ev)
    pc_by = pc.groupby((pc.index - valid[0]) // pd.Timedelta(hours=3)).mean()[full.index]
    assert np.allclose(pc_by, vals[0, 1:, weather.FEATURES.index("ssrd_flux_pc1")][full.index])  # scores: means kept


@pytest.mark.parametrize("delivery, n", [(date(2025, 3, 30), 92), (date(2025, 10, 26), 100), (date(2025, 7, 1), 96)])
def test_both_stages_cover_dst_days(delivery, n):
    for stage, rd, cycle, steps, _ in stage_runs(delivery):
        issue = pd.Timestamp(rd).tz_localize("UTC") + pd.Timedelta(hours=cycle)
        valid = pd.DatetimeIndex([issue + pd.Timedelta(hours=s) for s in steps])
        ev, out = weather.to_slots(valid, np.ones((1, len(steps), len(weather.FEATURES))), delivery)
        assert len(ev) == n and ev[0] == pd.Timestamp(berlin_ts(delivery, 0)) and np.allclose(out, 1), stage
    with pytest.raises(ValueError, match="do not cover"):
        weather.to_slots(valid + pd.Timedelta(hours=3), np.ones((1, len(steps), len(weather.FEATURES))), delivery)


# ---------------------------------------------------------------- PCA (research spec section 7)

def samples(pts, days, scale_validation=1.0):
    """(delivery_date, available_ts, derived) for both stages of each day; validation days optionally poisoned."""
    for n, d in enumerate(days):
        for stage, rd, cycle, steps, _ in stage_runs(d):
            issue = pd.Timestamp(rd).tz_localize("UTC") + pd.Timedelta(hours=cycle)
            der = derived_of(issue, steps, pts, seed=n)
            if d >= scoring.VALIDATION[0]:
                der = {k: v * scale_validation for k, v in der.items()}
            yield d, issue + pd.Timedelta(hours=7, minutes=34), der


DAYS = scoring.days_between(date(2025, 9, 20), date(2025, 10, 10))


def test_pca_is_fit_before_the_first_prediction_date(pts):
    pca = weather.fit_pca(samples(pts, DAYS), pts)
    first_prediction = scoring.VALIDATION[0]
    first_decision = pd.Timestamp(stage_runs(first_prediction)[0][4])  # FCR decision, 07:30 on 2025-09-30
    assert pca["fit_last"].max() < first_prediction and pca["fit_first"].min() == DAYS[0]
    assert pca["fit_available_max"].max() < first_decision
    assert (pca["fit_runs"] == 2 * len([d for d in DAYS if d < first_prediction])).all()
    poisoned = weather.fit_pca(samples(pts, DAYS, scale_validation=1e6), pts)
    assert poisoned["pca_id"].iloc[0] == pca["pca_id"].iloc[0]  # validation values cannot move the fit
    assert weather.fit_pca(samples(pts, [d for d in DAYS if d >= first_prediction]), pts) is None


def test_pca_leaves_out_train_runs_published_after_the_first_decision(pts):
    train = [s for s in samples(pts, DAYS) if s[0] < scoring.VALIDATION[0]]
    d, _, der = train[-1]
    late = (d, weather.first_decision(), {k: v * 1e6 for k, v in der.items()})  # a train day, re-uploaded too late
    assert weather.first_decision() == pd.Timestamp("2025-09-30 05:30", tz="UTC")  # FCR 07:30 CEST
    assert weather.fit_pca([*train, late], pts)["pca_id"].iloc[0] == weather.fit_pca(train, pts)["pca_id"].iloc[0]


def test_pca_standardises_with_train_stats(pts):
    train = [s for s in samples(pts, DAYS) if s[0] < scoring.VALIDATION[0]]
    pca = weather.fit_pca(iter(train), pts)
    de = np.flatnonzero(pts["zone"] == "DE-LU")
    x = np.vstack([s[2]["t2m"][:, de] for s in train])
    g = pca[(pca["zone"] == "DE-LU") & (pca["var"] == "t2m")]
    assert np.allclose(g["mean"], x.mean(axis=0)) and np.allclose(g["sd"], x.std(axis=0))
    load = g[["load1", "load2", "load3"]].to_numpy()
    assert np.allclose(load.T @ load, np.eye(3), atol=1e-9)  # orthonormal
    assert (load[np.abs(load).argmax(axis=0), [0, 1, 2]] > 0).all()  # sign convention
    ev = g[["ev1", "ev2", "ev3"]].iloc[0].to_numpy()
    assert (np.diff(ev) <= 0).all() and 0 < ev.sum() <= 1
    # scores of a new run = standardised values on the loadings
    d = derived_of(ISSUE, STEPS, pts, seed=99)
    vals = weather.zone_values(d, pts, weather.pca_arrays(pca, pts))
    z = (d["t2m"][:, de] - g["mean"].to_numpy()) / g["sd"].to_numpy()
    i = weather.FEATURES.index("t2m_pc1")
    assert np.allclose(vals[0, :, i:i + 3], z @ load)


# ---------------------------------------------------------------- build: runs on disk, cache, REPORT

def table_runs(res):
    t = res["table"]
    return t.groupby(["stage", "zone", "delivery_date"]).size()


def test_build_end_to_end_with_cache(root):
    days = [date(2025, 9, 29), date(2025, 9, 30), date(2025, 10, 1)]
    published = {}
    for n, d in enumerate(days):
        for stage in ("FCR", "DA"):
            published[stage, d] = write_run(root, d, stage, seed=n)
    write_run(root, date(2025, 10, 2), "DA", broken=True)  # a failed check: skipped, never half-used

    res = weather.build(root)
    weather.report(res, logging.getLogger("test_weather"))
    runs = res["runs"]
    assert len(runs) == 7 and runs["complete"].sum() == 6 and res["processed"] == 6
    n = table_runs(res)
    assert len(n) == 3 * 2 * 2 and (n == 96).all()
    t = res["table"]
    assert set(t["delivery_date"]) == set(days)
    for (stage, d), pub in published.items():
        got = t.loc[(t["stage"] == stage) & (t["delivery_date"] == d), "available_ts"].unique()
        assert list(got) == [pub]  # latest publisher_ts of the run's messages
    pca = res["pca"]
    assert pca["fit_last"].max() == date(2025, 9, 30) and (pca["fit_candidates"] == 4).all()
    assert t[weather.FEATURES].notna().all().all() and (t["ssrd_flux"] >= 0).all()

    again = weather.build(root)
    assert again["processed"] == 0
    pd.testing.assert_frame_equal(again["table"], t)

    write_run(root, days[2], "FCR", seed=2, ingested="2026-12-17 10:00")  # re-fetched run
    assert weather.build(root)["processed"] == 1

    write_run(root, date(2025, 9, 28), "DA", seed=5)  # the backfill adds a train run: refit, rescore everything
    res2 = weather.build(root)
    assert res2["pca"]["pca_id"].iloc[0] != pca["pca_id"].iloc[0] and res2["processed"] == 7
    assert (res2["pca"]["fit_candidates"] == 5).all()


def test_run_with_a_missing_step_is_left_out_until_refetched(root, caplog):
    # As the real 2025-01-21 12z run: the index of step 39 was missing, 54 of 60 messages, every check passed.
    good, gap = date(2025, 1, 22), date(2025, 1, 23)
    for n, (d, stage) in enumerate([(good, "FCR"), (good, "DA"), (gap, "DA"), (gap, "FCR")]):
        write_run(root, d, stage, seed=n)
    for p in weather.run_paths(root, date(2025, 1, 21), 12):
        df = pd.read_parquet(p)
        df[df["step"] != 39].to_parquet(p)

    def fcr_rows(res, d):
        keys = pd.DataFrame({"zone": "NL", "event_ts": features.target_index(d),
                             "decision_ts": features.decision_ts(d, "FCR")})
        return features.weather_features(keys, res["table"], "FCR")

    res = weather.build(root)
    with caplog.at_level(logging.INFO, logger="test_weather"):
        weather.report(res, logging.getLogger("test_weather"))
    assert "incomplete runs (skipped, features missing): 1" in caplog.text
    assert "2025-01-21 12z: 54 of 60 messages, missing steps [39]" in caplog.text
    t = res["table"]
    assert not ((t["stage"] == "FCR") & (t["delivery_date"] == gap)).any()  # nothing interpolated over the gap
    assert (res["pca"]["fit_runs"] == 3).all() and res["processed"] == 3
    out = fcr_rows(res, gap)
    assert out[weather.FEATURES].isna().all().all() and out["nwp_missing"].all() and out["avail_nwp"].isna().all()
    assert not fcr_rows(res, good)["nwp_missing"].any()

    write_run(root, gap, "FCR", seed=3, ingested="2026-12-17 10:00")  # the re-fetch completes it
    fixed = weather.build(root)
    assert fixed["runs"]["complete"].all() and (fixed["pca"]["fit_runs"] == 4).all()
    out = fcr_rows(fixed, gap)
    assert out[weather.FEATURES].notna().all().all() and not out["nwp_missing"].any()


def test_stored_slots_are_the_tables_rows_without_a_fit_or_a_write(root):
    """The live path: one run scored with the stored PCA, also after more train runs arrived (build would refit)."""
    for n, d in enumerate([date(2025, 9, 29), date(2025, 9, 30), date(2025, 10, 1)]):
        write_run(root, d, "DA", seed=n)
    res = weather.build(root)
    write_run(root, date(2025, 9, 28), "DA", seed=5)
    before = {p: p.read_bytes() for p in (root / "weather").iterdir()}
    run = weather.run_info(root, date(2025, 10, 1), "DA")
    got, pca_id = weather.stored_slots(root, [run])
    want = res["table"][res["table"]["delivery_date"] == date(2025, 10, 1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want)
    assert pca_id == res["pca"]["pca_id"].iloc[0] and {p: p.read_bytes() for p in (root / "weather").iterdir()} == before
    empty, _ = weather.stored_slots(root, [])
    assert empty.empty and list(empty.columns) == list(want.columns)


def test_run_info_of_a_run_that_is_not_there_or_not_whole(root):
    d = date(2026, 12, 17)
    r = weather.run_info(root, d, "DA")
    assert (r["run_date"], r["cycle"], r["complete"], r["problem"]) == (date(2026, 12, 16), 0, False, "no manifest")
    write_run(root, d, "DA", broken=True)
    assert "failed checks 1" in weather.run_info(root, d, "DA")["problem"]
    write_run(root, d, "DA")
    r = weather.run_info(root, d, "DA")
    assert r["complete"] and r["available_ts"] == pd.Timestamp("2026-12-16 07:34", tz="UTC")
    weather.run_paths(root, d - timedelta(days=1), 0)[0].unlink()  # a manifest without its grid is no run
    assert not weather.run_info(root, d, "DA")["complete"]


def test_weather_module_does_not_need_eccodes():
    code = "import sys, eu_power_desk.weather, eu_power_desk.features; assert 'eccodes' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
