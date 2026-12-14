"""Data contracts on the real tables in data/. They run locally only: data/ is never in git,
so on GitHub every test here is skipped."""

from datetime import timedelta

import pandas as pd
import pytest

from eu_power_desk import entsoe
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
