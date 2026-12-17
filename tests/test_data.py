"""Data contracts on the real tables in data/. They run locally only: data/ is never in git,
so on GitHub every test here is skipped."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from eu_power_desk import a0, a1, battery, entsoe, features, recal, scoring, weather
from eu_power_desk.calendars import day_hours
from eu_power_desk.common import DATA, DECISIONS, berlin_ts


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


# ---------------------------------------------------------------- forecast tables of every arm (validation, warm-up)

# Table -> the models it holds: a0 has both floors plus the NAIVE_D1 check, a3 has Chronos-2 with and without
# calendar covariates, a3_weather with the zone weather (WXT: and the calendar), a4 Chronos-3 small on A3's inputs.
# A model name lives in one validation table only (the arms concatenate the tables for scoring).
# *_warmup: the same models on scoring.WARMUP. Models *_FCR are issued at the FCR decision, all others at the DA one.
# a4_fcr_*: the battery's zone only (DE-LU), all others every zone.
FORECASTS = {
    "a0_validation": {"A0", "A0_EPF", "NAIVE_D1"},
    "a1_validation": {"A1"},
    "a2_validation": {"A2"},
    "a3_validation": {"A3", "A3_NOCOV"},
    "a3_weather_validation": {"A3_WX", "A3_WXT"},
    "a4_validation": {"A4_NOCOV", "A4_WX"},
    "a4_fcr_validation": {"A4_WX_FCR"},
    "a1_weather_validation": {"A1_WX"},
    "a2_weather_validation": {"A2_WX"},
    "a2_weather_fcr_validation": {"A2_WX_FCR"},
    "recal_validation": {f"{m}_CAL" for m in recal.SOURCES},
    "a1_warmup": {"A1"},
    "a1_weather_warmup": {"A1_WX"},
    "a2_warmup": {"A2"},
    "a2_weather_warmup": {"A2_WX"},
    "a2_weather_fcr_warmup": {"A2_WX_FCR"},
    "a3_warmup": {"A3_NOCOV"},
    "a3_weather_warmup": {"A3_WX"},
    "a4_warmup": {"A4_WX"},
    "a4_fcr_warmup": {"A4_WX_FCR"},
    "recal_warmup": {f"{m}_CAL" for m in recal.SOURCES},
}
QUANTILES = ["q01", *(f"q{k:02d}" for k in range(5, 100, 5)), "q99"]  # G21 written out again, not read from scoring
FORECAST_COLUMNS = ["model", "zone", "delivery_date", "event_ts", "issued_ts", "inputs_available_max", *QUANTILES]
# Finding 2026-12-16: Chronos-2's q01 lies below the SDAC floor (-500 EUR/MWh) on 89 quarter-hours in October 2025
# (A3 79, A3_NOCOV 10; q05 and up are inside); a3.py writes the model's quantiles unclipped. Strict: once a3 clips
# (or the table is rebuilt clean) this XPASSes and fails, so the mark has to be removed.
def forecast_table(name: str) -> pd.DataFrame:
    return table("forecasts", f"{name}.parquet")


def forecast_days(name: str) -> list[date]:
    if name.endswith("_validation"):
        return scoring.days_between(*scoring.VALIDATION)
    days = scoring.days_between(*scoring.WARMUP)
    return days[recal.MIN_DAYS:] if name == "recal_warmup" else days  # recalibration needs some past errors first


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_schema(name):
    fc = forecast_table(name)
    assert list(fc.columns) == FORECAST_COLUMNS and scoring.QCOLS == QUANTILES
    assert set(fc["model"]) == FORECASTS[name]
    assert pd.api.types.is_string_dtype(fc["model"]) and pd.api.types.is_string_dtype(fc["zone"])
    assert all(type(d) is date for d in fc["delivery_date"].unique())  # Berlin delivery day as a plain date
    for col in ("event_ts", "issued_ts", "inputs_available_max"):
        assert isinstance(fc[col].dtype, pd.DatetimeTZDtype) and str(fc[col].dt.tz) == "UTC", col
    assert (fc[QUANTILES].dtypes == "float64").all()
    assert not fc.isna().any().any()


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_quantiles_finite_and_non_decreasing(name):
    q = forecast_table(name)[QUANTILES].to_numpy()
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=1) >= 0).all()  # q01 <= q05 <= ... <= q99 on every row


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_covers_every_zone_day(name):
    """Every model, zone and day of the table's window, nothing from the locked test window, rows per day as the DST calendar."""
    fc = forecast_table(name)
    days = forecast_days(name)
    assert set(fc["delivery_date"]) == set(days)
    assert not fc["delivery_date"].between(*scoring.TEST).any()
    zones = {"DE-LU"} if name.startswith("a4_fcr") else set(entsoe.ZONES)
    assert set(fc["zone"]) == zones
    n = fc.groupby(["model", "zone", "delivery_date"]).size()
    assert len(n) == len(FORECASTS[name]) * len(zones) * len(days)  # no model-zone-day skipped
    assert (n.to_numpy() == n.index.get_level_values("delivery_date").map(lambda d: day_hours(d) * 4)).all()


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_quarter_hours_lie_in_their_berlin_day(name):
    """With the row counts above: each model-zone-day holds exactly the real quarter-hours of its Berlin day."""
    fc = forecast_table(name)
    assert not fc.duplicated(["model", "zone", "event_ts"]).any()
    assert (fc["event_ts"].dt.floor("15min") == fc["event_ts"]).all()
    assert (fc["event_ts"].dt.tz_convert("Europe/Berlin").dt.date == fc["delivery_date"]).all()


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_point_in_time(name):
    """issued_ts is the arm's decision on D-1 (DA 11:30 Berlin; FCR 07:30 for the *_FCR models); every input was public
    strictly before it (TS1). inputs_available_max is the newest price publication before the decision (every arm uses
    D-1's prices), checked against da_price, or later where a weather run came in after it. Each target price was
    published after the forecast was issued."""
    fc = forecast_table(name)
    prices = table("entsoe", "da_price.parquet")[["zone", "event_ts", "available_ts"]]
    days = sorted(fc["delivery_date"].unique())
    decision = {d: decision_by_hand(d) for d in days}
    fcr = fc["model"].str.contains("_FCR")
    at_fcr = fc.loc[fcr, "delivery_date"].map({d: berlin_ts(d - timedelta(days=1), *DECISIONS["FCR"]) for d in days})
    assert (fc.loc[fcr, "issued_ts"] == pd.to_datetime(at_fcr, utc=True)).all()
    assert (fc.loc[~fcr, "issued_ts"] == pd.to_datetime(fc.loc[~fcr, "delivery_date"].map(decision), utc=True)).all()
    assert (fc["inputs_available_max"] < fc["issued_ts"]).all()

    newest = []
    for zone, zp in prices.groupby("zone"):
        pub = zp["available_ts"].drop_duplicates().sort_values(ignore_index=True)
        newest += [(zone, d, pub.iloc[pub.searchsorted(decision[d]) - 1]) for d in days]  # last one < decision
    newest = pd.DataFrame(newest, columns=["zone", "delivery_date", "newest"])
    got = fc[["model", "zone", "delivery_date", "inputs_available_max"]].merge(newest, on=["zone", "delivery_date"],
                                                                               how="left")
    wx = got["model"].str.contains("_WX")  # no price is published between 07:30 and 11:30: same newest for both stages
    assert (got["inputs_available_max"] >= got["newest"]).all()
    assert (got["inputs_available_max"] == got["newest"])[~wx].all()

    target = fc[["zone", "event_ts", "issued_ts"]]
    hourly = fc["delivery_date"] < entsoe.SDAC_15MIN  # one price per hour then, carried by the hour's first quarter
    target = target.assign(event_ts=target["event_ts"].where(~hourly, target["event_ts"].dt.floor("h")))
    target = target.merge(prices, on=["zone", "event_ts"], how="left", validate="many_to_one")
    assert target["available_ts"].notna().all()  # every forecast quarter-hour has a price to be scored on
    assert (target["available_ts"] > target["issued_ts"]).all()


@pytest.mark.parametrize("name", FORECASTS)
def test_forecast_quantiles_within_sdac_price_limits(name):
    """No quantile outside the harmonised SDAC clearing limits of its delivery day: the price cannot land there."""
    fc = forecast_table(name)
    limits = fc["delivery_date"].map({d: entsoe.price_limits(d) for d in fc["delivery_date"].unique()})
    assert fc[QUANTILES].ge(limits.str[0], axis=0).all().all()
    assert fc[QUANTILES].le(limits.str[1], axis=0).all().all()


def test_forecast_tables_line_up_for_scoring():
    """Every model of every arm forecasts the same (zone, quarter-hour) keys, so scoring on common days loses no day
    for want of a forecast; no model name appears in two tables. The 07:30 Chronos-3 table covers the battery's zone
    only, with the same quarter-hours."""
    found = [n for n in FORECASTS if n.endswith("_validation") and (DATA / "forecasts" / f"{n}.parquet").exists()]
    if len(found) < 2:
        pytest.skip("fewer than two local forecast tables")
    ref, owner = None, {}
    for name in sorted(found, key=lambda n: n == "a4_fcr_validation"):  # last: the reference covers every zone
        fc = pd.read_parquet(DATA / "forecasts" / f"{name}.parquet", columns=["model", "zone", "event_ts"])
        for model, g in fc.groupby("model"):
            assert model not in owner, (model, owner.get(model), name)
            owner[model] = name
            keys = g[["zone", "event_ts"]].sort_values(["zone", "event_ts"], ignore_index=True)
            ref = keys if ref is None else ref
            want = ref if name != "a4_fcr_validation" else ref[ref["zone"] == battery.ZONE].reset_index(drop=True)
            assert set(ref["zone"]) == set(entsoe.ZONES) and keys.equals(want), (name, model)


def test_a1_lear_points_contract():
    """a1_lear_points: the two LEAR point forecasts (one per calibration window) per zone, day and Berlin clock slot,
    the inputs of A1's QRA. They run from the first LEAR refit (QRA_WINDOW days before validation, so the first QRA
    has its calibration window) to the end of validation, every day, both windows; never the test window."""
    pts = table("forecasts", "a1_lear_points.parquet")
    lear = [f"lear_{w}" for w in a1.WINDOWS]
    assert list(pts.columns) == ["zone", "delivery_date", "slot", *lear]
    assert pd.api.types.is_string_dtype(pts["zone"]) and pd.api.types.is_integer_dtype(pts["slot"])
    assert all(type(d) is date for d in pts["delivery_date"].unique())
    assert (pts[lear].dtypes == "float64").all() and np.isfinite(pts[lear].to_numpy()).all()
    days = scoring.days_between(a1.anchors(scoring.days_between(*scoring.VALIDATION))[0][0], scoring.VALIDATION[1])
    assert days[0] <= scoring.VALIDATION[0] - timedelta(days=a1.QRA_WINDOW)
    assert not pts["delivery_date"].between(*scoring.TEST).any()
    assert set(pts["zone"]) == set(entsoe.ZONES)
    assert not pts.duplicated(["zone", "delivery_date", "slot"]).any() and pts["slot"].between(0, 95).all()
    n = pts.groupby(["zone", "delivery_date"]).size()
    assert len(n) == len(entsoe.ZONES) * len(days) and set(n.index.get_level_values("delivery_date")) == set(days)
    assert n.eq(96).all()  # the 96-slot clock, also on DST days (as in slot_matrix)
    limits = pts["delivery_date"].map({d: entsoe.price_limits(d) for d in pts["delivery_date"].unique()})
    assert pts[lear].ge(limits.str[0], axis=0).all().all() and pts[lear].le(limits.str[1], axis=0).all().all()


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


@pytest.mark.parametrize("name", ["decision_log.csv", "decision_log_wx.csv"])
def test_live_decision_log_matches_files_and_tokens(name):
    from eu_power_desk import daily, stamp
    if not (DATA / "live" / name).exists():
        pytest.skip(f"no local data: {name}")
    dl = daily.read_log(name)
    for _, r in dl.iterrows():
        path = DATA / "live" / r["file"]
        assert stamp.sha256_file(path) == r["sha256"]
        fc = daily.read_forecast(path)
        assert (fc["inputs_available_max"] < pd.Timestamp(r["deadline"])).all()
        tokens = stamp.verify_tokens(path)  # raises if any token does not verify
        assert sorted(tokens) == sorted(str(r["tsa_ok"]).split("+"))
        assert bool(r["on_time"]) == (min(tokens.values()) < pd.Timestamp(r["deadline"]))


def test_stochastic_battery_contract():
    """Validation days only; no arm beats perfect foresight; what is delivered is always a feasible schedule; the arms
    shared with battery.py earn the same there."""
    daily = table("battery", "stochastic_daily.parquet")
    assert set(daily["delivery_date"]) <= set(scoring.days_between(*scoring.VALIDATION))
    assert not daily.duplicated(["arm", "delivery_date"]).any()
    ok = daily[daily["status"] == "ok"]
    assert (ok["pf_excess_eur"] <= battery.EPS).all() and ok["violations_delivered"].eq("").all()
    base = table("battery", "battery_validation_daily.parquet").set_index(["arm", "delivery_date"])["pnl_eur"]
    both = ok.set_index(["arm", "delivery_date"])["pnl_eur"].to_frame("a").join(base.rename("b"), how="inner")
    both = both[both.index.get_level_values("arm").isin(["PF", "DA-PF", "FCR-MAX", "PTO-A1", "PTO-A3_NOCOV"])]
    assert len(both) and np.allclose(both["a"], both["b"], atol=1e-3)


# ---------------------------------------------------------------- weather features

def test_weather_table_contract():
    """One run per stage and day (12z of D-2, 00z of D-1), DST-correct quarter-hours, plausible values, train-only PCA."""
    t = table("weather", "zone_features.parquet")
    n = t.groupby(["stage", "zone", "delivery_date"]).size()
    assert (n.to_numpy() == n.index.get_level_values("delivery_date").map(lambda d: day_hours(d) * 4)).all()
    assert not t.duplicated(["stage", "zone", "event_ts"]).any() and t["zone"].nunique() == 10
    lead = {"FCR": (2, 12), "DA": (1, 0)}
    for r in t.drop_duplicates(["stage", "delivery_date"]).itertuples():
        assert (r.run_date, r.cycle) == (r.delivery_date - timedelta(days=lead[r.stage][0]), lead[r.stage][1])
        assert r.issue_ts == pd.Timestamp(f"{r.run_date} {r.cycle:02d}:00", tz="UTC")
    assert (t["available_ts"] > t["issue_ts"] + pd.Timedelta(hours=6)).all()
    for v, (lo, hi) in weather.RANGES.items():
        assert t[v].between(lo, hi).all(), v
    assert t[weather.FEATURES].notna().all().all()
    pca = table("weather", "pca.parquet")
    assert pca["pca_id"].nunique() == 1 and (pca["fit_last"] < scoring.VALIDATION[0]).all()
    assert pca["fit_available_max"].max() < decision_by_hand(scoring.VALIDATION[0], "FCR")


def test_weather_matches_independent_computation():
    """Zone values of 6 random run-zones recomputed from the raw grid without weather.py."""
    t, mask = table("weather", "zone_features.parquet"), table("zones", "grid_mask.parquet")
    for k in t.drop_duplicates(["run_date", "cycle", "zone"]).sample(6, random_state=3).itertuples():
        g = table("nwp_grid", f"run_date={k.run_date:%Y%m%d}", f"cycle={k.cycle:02d}z", "grid.parquet")
        w = g.merge(mask[mask["zone"] == k.zone], on=["lat", "lon"]).pivot_table(
            index=["valid_ts", "lat", "lon"], columns="param", values="value").reset_index()
        wt, ws = np.cos(np.radians(w["lat"].astype(float))), np.hypot(w["100u"], w["100v"])
        s = pd.DataFrame({"valid_ts": w["valid_ts"], "wt": wt, "ws": ws * wt, "cube": ws ** 3 * wt,
                          "t2m": (w["2t"] - 273.15) * wt, "ssrd": w["ssrd"] * wt}).groupby("valid_ts").sum()
        s = s[["ws", "cube", "t2m", "ssrd"]].div(s["wt"], axis=0)
        got = t[(t["run_date"] == k.run_date) & (t["cycle"] == k.cycle) & (t["zone"] == k.zone)].set_index("event_ts")
        x = (got.index + pd.Timedelta(minutes=7.5) - s.index[0]).total_seconds()
        xs = (s.index - s.index[0]).total_seconds()
        for col, src in (("ws100", "ws"), ("ws100_cube", "cube"), ("t2m", "t2m")):
            assert np.allclose(got[col], np.interp(x, xs, s[src]), rtol=1e-4, atol=1e-3), (k.zone, k.run_date, col)
        flux = (s["ssrd"].diff() / 10800).clip(lower=0)
        q = got["ssrd_flux"].astype(float)
        by = q.groupby(q.index.floor("3h")).agg(["mean", "size"])
        by = by[by["size"] == 12]
        assert np.allclose(by["mean"], flux.reindex(by.index + pd.Timedelta(hours=3)), atol=0.05), (k.zone, "ssrd")


def test_weather_panel_contract():
    """The FCR decision never sees the 00z run; a day without a run on time has no weather at all; no row is lost."""
    if not features.PANEL_WEATHER.exists():
        pytest.skip("no local data: panel_weather.parquet")
    pw = pd.read_parquet(features.PANEL_WEATHER, columns=[
        "zone", "stage", "split", "delivery_date", "event_ts", "decision_ts", "avail_prices", "avail_load",
        "avail_nwp", "nwp_run", "nwp_missing", *weather.FEATURES])
    features.check_leakage(pw)
    assert (pw.loc[pw["stage"] == "FCR", "nwp_run"].dropna() == "FCR").all()
    assert (pw["nwp_missing"] == pw["nwp_run"].isna()).all()
    assert pw.loc[pw["nwp_missing"], weather.FEATURES].isna().all().all()
    have = pw[~pw["nwp_missing"]]
    assert have[weather.FEATURES].notna().all().all() and (have["avail_nwp"] < have["decision_ts"]).all()
    assert len(pw) == len(pd.read_parquet(features.PANEL, columns=["zone"]))


# ---------------------------------------------------------------- battery backtest (validation, main configuration)

BATTERY_ARMS = {"PF", "DA-PF", "FCR-MAX"} | {f"{p}{m}" for p in ("PTO-", "DA-PTO-")
                                             for m in ("A0", "A0_EPF", "A1", "A2", "A3", "A3_NOCOV")}


def test_battery_daily_contract():
    """Every arm settled on every validation day (nothing from the test window); R1 identity, PF dominance (R2),
    feasibility and no curtailment; FCR offers in whole MW within P / kappa; PTO inputs public before 07:30 D-1."""
    daily = table("battery", "battery_validation_daily.parquet")
    days = scoring.days_between(*scoring.VALIDATION)
    assert set(daily["delivery_date"]) == set(days) and not daily["delivery_date"].between(*scoring.TEST).any()
    assert set(daily["arm"]) == BATTERY_ARMS and len(daily) == len(BATTERY_ARMS) * len(days)
    assert not daily.duplicated(["arm", "delivery_date"]).any() and (daily["status"] == "ok").all()
    assert (daily["n_qh"] == daily["delivery_date"].map(lambda d: day_hours(d) * 4)).all()
    assert daily["identity_err_eur"].max() <= 1e-6  # R1 (PF, DA-PF) and the ex-ante identity (PTO arms)
    assert (daily["pf_excess_eur"] <= 1e-6).all()  # R2: PF dominates every arm on every day
    assert (daily["violations"] == "").all() and (daily["curtailed_mwh"] == 0).all()
    r = daily[[f"r_b{b}" for b in range(6)]].to_numpy()
    assert ((r >= 0) & (r <= 8)).all()  # 10 MW / kappa 1.25
    assert (r[daily["arm"].str.startswith("DA-").to_numpy()] == 0).all()
    pto = daily[daily["arm"].str.contains("PTO-")]
    fcr_decision = pd.to_datetime(pto["delivery_date"].map(lambda d: decision_by_hand(d, "FCR")), utc=True)
    assert (pto["decision_ts_fcr"] == fcr_decision).all() and (pto["inputs_available_max"] < fcr_decision).all()


def test_battery_ledger_recomputed_from_raw_prices():
    """The ledger sums to each day's P&L; FCR and DA cash recomputed from the raw price tables."""
    daily = table("battery", "battery_validation_daily.parquet").set_index(["arm", "delivery_date"])["pnl_eur"]
    ledger = table("battery", "battery_validation_ledger.parquet")
    assert set(ledger["reason"]) <= {"fcr", "da", "curtail", "degr"}
    per_day = ledger.groupby(["arm", "delivery_date"])["cash_eur"].sum().reindex(daily.index)
    assert np.allclose(per_day.to_numpy(), daily.to_numpy(), rtol=0, atol=1e-6)
    fcr = table("fcr", "fcr_de_price.parquet")[["block_start_ts", "settlement_price_eur_mw"]]
    f = ledger[ledger["reason"] == "fcr"].merge(fcr, left_on="ts", right_on="block_start_ts", how="left",
                                                validate="many_to_one")
    assert np.allclose(f["cash_eur"], f["qty"] * f["settlement_price_eur_mw"])
    prices = table("entsoe", "da_price.parquet").query("zone == 'DE-LU'")[["event_ts", "price_eur_mwh"]]
    da = ledger[ledger["reason"] == "da"].merge(prices, left_on="ts", right_on="event_ts", how="left",
                                                validate="many_to_one")
    sign = np.where(da["side"] == "sell", 1.0, -1.0)
    assert np.allclose(da["cash_eur"], sign * da["qty"] * da["price_eur_mwh"])


def test_battery_summary_contract():
    s = table("scores", "battery_validation_summary.parquet").set_index("arm")
    assert set(s.index) == BATTERY_ARMS
    assert s["days"].eq(len(scoring.days_between(*scoring.VALIDATION))).all()  # common days = all days
    assert s.loc["PF", "pct_of_pf"] == pytest.approx(100) and (s["pct_of_pf"] <= 100 + 1e-9).all()
    assert np.allclose(s["eur_per_mw_yr"], 365 * s["mean_pnl_eur_day"] / 10)
    assert (s.loc[s.index.str.startswith("DA-"), "fcr_share"] == 0).all()
    assert s.loc[s.index.str.contains("PTO-"), "crps_de_lu"].notna().all()
    assert set(battery.MODELS) == {a.removeprefix("PTO-") for a in s.index if a.startswith("PTO-")}


def test_battery_regret_and_sensitivity_contract():
    """R3 adds up in the means, day-ahead regret is never negative; in every grid cell PF is the best arm, and the main
    cell agrees with the main backtest."""
    r = table("scores", "battery_regret.parquet")
    parts = r["da_regret_eur_mw_day"] + r["fcr_regret_eur_mw_day"]
    assert (r["regret_eur_mw_day"] - parts).abs().max() <= 1e-6 and (r["da_regret_eur_mw_day"] >= -1e-6).all()
    assert not r.duplicated(["arm", "month"]).any()

    s = table("scores", "battery_sensitivity.parquet")
    setting = ["c_deg", "n_cyc", "fcr_rule", "phi"]
    assert not s.duplicated([*setting, "arm", "vs"]).any() and s["days"].nunique() == 1
    level = s[s["vs"] == ""].pivot(index=setting, columns="arm", values="eur_mw_day")
    assert len(level) == 15 and level.notna().all(axis=None)
    assert (level.max(axis=1) == level["PF"]).all()
    diff = s[s["vs"] != ""]
    assert ((diff["ci_lo"] <= diff["eur_mw_day"]) & (diff["eur_mw_day"] <= diff["ci_hi"])).all()
    main = level.loc[(10, 1.5, "de2026", 100)]
    backtest = table("scores", "battery_validation_summary.parquet").set_index("arm")["eur_per_mw_day"]
    shared = main.index.intersection(backtest.index)
    assert {"PF", "FCR-MAX"} < set(shared) and np.allclose(main[shared], backtest[shared], atol=1e-6)
