"""Data contracts on the real tables in data/. They run locally only: data/ is never in git,
so on GitHub every test here is skipped."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a0, entsoe, scoring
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
    assert df["currency"].eq("EUR").all() and df["price_eur_mwh"].between(-500, 4000).all()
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


def a0_by_hand(prices: pd.DataFrame, d, rule) -> np.ndarray:
    """Independent, slow re-implementation of the naive baselines with string clock keys, for cross-checking."""
    decision = pd.Timestamp(f"{d - timedelta(days=1)} 11:30", tz="Europe/Berlin").tz_convert("UTC")
    known = prices[prices["available_ts"] <= decision]
    keys = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]

    def clock(day):
        rows = known[known["delivery_date"] == day]
        if rows.empty:
            return None
        seen = {}
        for ts, res, v in zip(rows["event_ts"], rows["resolution_min"], rows["price_eur_mwh"]):
            for k in range(res // 15):
                seen.setdefault((ts + pd.Timedelta(minutes=15 * k)).tz_convert("Europe/Berlin").strftime("%H:%M"),
                                []).append(v)
        out, last = {}, None
        for key in keys:
            last = float(np.mean(seen[key])) if key in seen else last
            out[key] = last
        return out

    src = clock(d - timedelta(days=rule(d)))
    errors = {key: [] for key in keys}
    for k in range(1, 29):
        w = d - timedelta(days=k)
        now, before = clock(w), clock(w - timedelta(days=rule(w)))
        if now and before:
            for key in keys:
                errors[key].append(now[key] - before[key])
    target = pd.date_range(pd.Timestamp(f"{d}", tz="Europe/Berlin"),
                           pd.Timestamp(f"{d + timedelta(days=1)}", tz="Europe/Berlin"), freq="15min", inclusive="left")
    return np.array([src[t.strftime("%H:%M")] + np.quantile(errors[t.strftime("%H:%M")], scoring.G21) for t in target])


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
