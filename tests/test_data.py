"""Data contracts on the real tables in data/. They run locally only: data/ is never in git,
so on GitHub every test here is skipped."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from eu_power_desk import a0, entsoe, features, scoring
from eu_power_desk.calendars import day_hours
from eu_power_desk.common import DATA, berlin_ts


def table(*parts):
    path = DATA.joinpath(*parts)
    if not path.exists():
        pytest.skip(f"no local data: {path.name}")
    return pd.read_parquet(path)


def expected_rows(days: pd.Series, res: pd.Series) -> pd.Series:
    hours = {d: day_hours(d) for d in days.unique()}
    return days.map(hours) * 60 / res


def test_da_price_contract():
    df = table("entsoe", "da_price.parquet")
    assert not df.duplicated(["zone", "event_ts"]).any()
    per_day = df.groupby(["zone", "delivery_date", "resolution_min"]).size().rename("n").reset_index()
    assert per_day.duplicated(["zone", "delivery_date"]).sum() == 0  # one resolution per zone-day
    assert (per_day["n"] == expected_rows(per_day["delivery_date"], per_day["resolution_min"])).all()
    early = per_day["delivery_date"] < entsoe.SDAC_15MIN
    assert per_day.loc[early, "resolution_min"].eq(60).all() and per_day.loc[~early, "resolution_min"].eq(15).all()
    assert df["currency"].eq("EUR").all()
    limits = df["delivery_date"].map({d: entsoe.price_limits(d) for d in df["delivery_date"].unique()})
    assert df["price_eur_mwh"].between(limits.str[0], limits.str[1]).all()
    assert set(zip(df["classification_seq"], df["contract_type"])) <= entsoe.SDAC


def test_da_price_is_known_before_delivery():
    df = table("entsoe", "da_price.parquet").drop_duplicates("delivery_date")
    rule = pd.to_datetime([berlin_ts(d - timedelta(days=1), 13) for d in df["delivery_date"]], utc=True)
    assert (df["available_ts"].to_numpy() == rule.to_numpy()).all()
    assert (df["available_ts"] < pd.to_datetime([berlin_ts(d, 0) for d in df["delivery_date"]], utc=True)).all()


def test_fcr_german_price_contract():
    df = table("fcr", "fcr_de_price.parquet")
    assert df.groupby("delivery_date").size().eq(6).all()
    days = pd.date_range(df["delivery_date"].min(), df["delivery_date"].max()).date
    assert set(days) == set(df["delivery_date"])
    hours = df.assign(h=(df["block_end_ts"] - df["block_start_ts"]).dt.total_seconds() / 3600)
    assert (hours.groupby("delivery_date")["h"].sum() == pd.Series({d: day_hours(d) for d in days})).all()
    assert (df["available_ts"] < df.groupby("delivery_date")["block_start_ts"].transform("min")).all()
    assert (df["settlement_price_eur_mw"] > 0).all()


def test_load_forecast_contract():
    df = table("entsoe", "load_fc.parquet")
    assert df["pit_quality"].eq("revised_backfill").all()
    assert not df.duplicated(["zone", "event_ts", "resolution_min"]).any()
    assert (df["load_mw"] > 0).all()


def test_grid_mask_contract():
    df = table("zones", "grid_mask.parquet")
    assert not df.duplicated(["lat", "lon"]).any()
    assert df.groupby("zone").size().min() >= 50 and df["zone"].nunique() == 10


# ---------------------------------------------------------------- A0 validation forecasts

def test_a0_forecast_contract():
    fc = table("forecasts", "a0_validation.parquet")
    prices = table("entsoe", "da_price.parquet")
    days = scoring.days_between(*scoring.VALIDATION)
    assert set(fc["delivery_date"]) == set(days)  # validation only: nothing from the test window
    assert a0.checks(fc, prices, days) == []


# Lag rules written out again here, independently of a0.py (weekday names, not weekday numbers).
HAND_RULES = {
    "A0": lambda d: 7,
    "A0_EPF": lambda d: 7 if d.strftime("%a") in ("Mon", "Sat", "Sun") else 1,
    "NAIVE_D1": lambda d: 1,
}


KEYS = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]


def decision_by_hand(d, stage="DA"):
    clock = {"DA": "11:30", "FCR": "07:30"}[stage]
    return pd.Timestamp(f"{d - timedelta(days=1)} {clock}", tz="Europe/Berlin").tz_convert("UTC")


def clock_by_hand(known: pd.DataFrame, day):
    """{'HH:MM': price} for one Berlin day from raw rows, by string clock keys; None if the day is not known."""
    rows = known[known["delivery_date"] == day]
    if rows.empty:
        return None
    seen = {}
    for ts, res, v in zip(rows["event_ts"], rows["resolution_min"], rows["price_eur_mwh"]):
        for k in range(res // 15):
            seen.setdefault((ts + pd.Timedelta(minutes=15 * k)).tz_convert("Europe/Berlin").strftime("%H:%M"),
                            []).append(v)
    out, last = {}, None
    for key in KEYS:
        last = float(np.mean(seen[key])) if key in seen else last
        out[key] = last
    return out


def local_keys(d):
    """'HH:MM' Berlin clock key of each real quarter-hour of day d (two '02:xx' runs on a 25-h day)."""
    target = pd.date_range(pd.Timestamp(f"{d}", tz="Europe/Berlin"),
                           pd.Timestamp(f"{d + timedelta(days=1)}", tz="Europe/Berlin"), freq="15min", inclusive="left")
    return [t.strftime("%H:%M") for t in target]


def a0_by_hand(prices: pd.DataFrame, d, rule) -> np.ndarray:
    """Independent, slow re-implementation of the naive baselines with string clock keys, for cross-checking."""
    known = prices[prices["available_ts"] < decision_by_hand(d)]
    src = clock_by_hand(known, d - timedelta(days=rule(d)))
    errors = {key: [] for key in KEYS}
    for k in range(1, 29):
        w = d - timedelta(days=k)
        now, before = clock_by_hand(known, w), clock_by_hand(known, w - timedelta(days=rule(w)))
        if now and before:
            for key in KEYS:
                errors[key].append(now[key] - before[key])
    return np.array([src[key] + np.quantile(errors[key], scoring.G21) for key in local_keys(d)])


def test_a0_matches_independent_reimplementation():
    fc = table("forecasts", "a0_validation.parquet")
    prices = table("entsoe", "da_price.parquet")
    rng = np.random.default_rng(0)
    zones = sorted(fc["zone"].unique())
    days = scoring.days_between(*scoring.VALIDATION)
    picks = [(z, days[i]) for z, i in zip(rng.choice(zones, 20), rng.integers(0, len(days), 20))]
    picks += [("DE-LU", date(2025, 10, 1)), ("FR", date(2025, 10, 26)), ("SE4", date(2025, 11, 2))]  # edges
    assert set(HAND_RULES) == set(a0.MODELS)
    for zone, d in picks:
        zp = prices[prices["zone"] == zone]
        for model, rule in HAND_RULES.items():
            got = fc[(fc["zone"] == zone) & (fc["delivery_date"] == d) & (fc["model"] == model)]
            got = got.sort_values("event_ts")[scoring.QCOLS].to_numpy()
            assert np.allclose(got, a0_by_hand(zp, d, rule), atol=1e-9), (zone, d, model)


def test_a0_reported_crps_recomputed_by_hand():
    fc = table("forecasts", "a0_validation.parquet")
    summary = table("scores", "a0_validation_summary.parquet").set_index(["zone", "model"])
    prices = table("entsoe", "da_price.parquet")[["zone", "event_ts", "price_eur_mwh"]]
    df = fc[fc["zone"] == "NL"].merge(prices, on=["zone", "event_ts"])
    taus, q, y = scoring.G21, df[scoring.QCOLS].to_numpy(), df["price_eur_mwh"].to_numpy()
    for model in a0.MODELS:
        sel = (df["model"] == model).to_numpy()
        integrand = np.array([[(yi - qk) * (t - (yi < qk)) for qk, t in zip(row, taus)] for yi, row in zip(y[sel], q[sel])])
        per_qh = 2 * np.trapezoid(integrand, taus, axis=1)  # trapezoid rule over tau, written out independently
        daily = pd.Series(per_qh).groupby(df.loc[sel, "delivery_date"].to_numpy()).mean()
        assert daily.mean() == pytest.approx(summary.loc[("NL", model), "crps"], rel=1e-9)


# ---------------------------------------------------------------- feature panel (no weather)

def test_feature_panel_contract():
    path = DATA / "features" / "panel_noweather.parquet"
    if not path.exists():
        pytest.skip("no local data: panel_noweather.parquet")
    panel = pd.read_parquet(path, columns=[c for c in pq.read_schema(path).names if c != "y"])  # labels not needed
    features.check_leakage(panel)  # TS1 on every row of every split
    n = panel.groupby(["zone", "stage", "delivery_date"]).size()
    assert (n.to_numpy() == n.index.get_level_values("delivery_date").map(lambda d: day_hours(d) * 4)).all()
    per_day = panel.drop_duplicates(["stage", "delivery_date"])
    assert (per_day["decision_ts"] == [decision_by_hand(d, s) for d, s in
                                       zip(per_day["delivery_date"], per_day["stage"])]).all()
    assert panel.loc[panel["stage"] == "FCR", "load_fc"].isna().all()
    assert panel["slot"].between(0, 95).all() and panel["zone"].nunique() == 10
    assert (panel["split"] == panel["delivery_date"].map(features.split_of)).all()


def test_features_match_independent_computation():
    if not (DATA / "features" / "panel_noweather.parquet").exists():
        pytest.skip("no local data: panel_noweather.parquet")
    prices = table("entsoe", "da_price.parquet")
    load_fc = table("entsoe", "load_fc.parquet")
    rng = np.random.default_rng(1)
    days = scoring.days_between(features.FIRST_DAY, scoring.VALIDATION[1])
    zones = sorted(prices["zone"].unique())
    picks = [(z, days[i], s) for z, i, s in zip(rng.choice(zones, 16), rng.integers(0, len(days), 16),
                                                rng.choice(["FCR", "DA"], 16))]
    picks += [("DE-LU", features.FIRST_DAY, "DA"), ("AT", date(2024, 3, 31), "DA"), ("NL", date(2025, 10, 1), "FCR"),
              ("PL", date(2025, 10, 26), "DA"), ("SE3", date(2025, 12, 4), "DA")]  # edges incl. a missing load day
    for stage in ("FCR", "DA"):
        panel = features.load(("train", "validation"), stage)
        for zone, d, s in [p for p in picks if p[2] == stage]:
            got = panel[(panel["zone"] == zone) & (panel["delivery_date"] == d)].sort_values("event_ts")
            t = decision_by_hand(d, stage)
            zp = prices[prices["zone"] == zone]
            known = zp[zp["available_ts"] < t]
            keys = local_keys(d)
            for lag in (1, 2, 3, 7):
                src = clock_by_hand(known, d - timedelta(days=lag))
                assert np.allclose(got[f"p_d{lag}"], [src[k] for k in keys]), (zone, d, stage, lag)
            d1 = known.loc[known["delivery_date"] == d - timedelta(days=1), "price_eur_mwh"]
            assert np.allclose(got[["p_d1_min", "p_d1_max", "p_d1_mean"]].iloc[0], [d1.min(), d1.max(), d1.mean()])
            exact = {}  # the label: no availability filter, it is published after the decision
            zd = zp[zp["delivery_date"] == d]
            for ts, res, v in zip(zd["event_ts"], zd["resolution_min"], zd["price_eur_mwh"]):
                for k in range(res // 15):
                    exact[ts + pd.Timedelta(minutes=15 * k)] = v
            assert np.allclose(got["y"], [exact[ts] for ts in got["event_ts"]]), (zone, d, "y")
            lz = load_fc[(load_fc["zone"] == zone) & (load_fc["available_ts_rule"] < t)]
            lz = lz[lz["event_ts"].dt.tz_convert("Europe/Berlin").dt.date == d]
            expected = {}
            for res in (60, 15):  # 15-min rows written last, so they win
                for ts, v in zip(lz.loc[lz["resolution_min"] == res, "event_ts"], lz.loc[lz["resolution_min"] == res, "load_mw"]):
                    for k in range(res // 15):
                        expected[ts + pd.Timedelta(minutes=15 * k)] = v
            want = np.array([expected.get(ts, np.nan) for ts in got["event_ts"]], dtype=float)
            assert np.allclose(got["load_fc"], want, equal_nan=True), (zone, d, stage, "load")


def test_live_prices_agree_with_backfill_and_were_seen_after_publication():
    live = table("live", "price.parquet")
    back = table("entsoe", "da_price.parquet")
    assert live["pit_quality"].eq("live_logged").all() and live["available_ts"].eq(live["ingested_ts"]).all()
    per_day = live.drop_duplicates(["zone", "event_ts"]).groupby(["zone", "delivery_date", "resolution_min"]).size()
    per_day = per_day.rename("n").reset_index()
    assert (per_day["n"] == expected_rows(per_day["delivery_date"], per_day["resolution_min"])).all()
    # A live row cannot have been seen before the auction result could exist (gate 12:00 Berlin on D-1).
    gate = live["delivery_date"].map(lambda d: pd.Timestamp(berlin_ts(d - timedelta(days=1), 12)))
    assert (live["available_ts"] > gate).all()
    both = live.merge(back[["zone", "event_ts", "price_eur_mwh"]], on=["zone", "event_ts"], suffixes=("", "_back"))
    assert len(both) and np.allclose(both["price_eur_mwh"], both["price_eur_mwh_back"])


def test_live_decision_log_matches_files_and_tokens():
    from eu_power_desk import daily, stamp
    if not (DATA / "live" / "decision_log.csv").exists():
        pytest.skip("no local data: decision_log.csv")
    dl = daily.read_log()
    for _, r in dl.iterrows():
        path = DATA / "live" / r["file"]
        assert stamp.sha256_file(path) == r["sha256"]
        fc = daily.read_forecast(path)
        assert (fc["inputs_available_max"] < pd.Timestamp(r["deadline"])).all()
        tokens = stamp.verify_tokens(path)  # raises if any token does not verify
        assert sorted(tokens) == sorted(str(r["tsa_ok"]).split("+"))
        assert bool(r["on_time"]) == (min(tokens.values()) < pd.Timestamp(r["deadline"]))
