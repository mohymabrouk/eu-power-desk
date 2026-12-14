"""Feature panel on synthetic data: exact lags, DST, load forecast timing, leakage canaries (TS1/TS2/TS5)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import features, scoring
from eu_power_desk.common import BERLIN, berlin_ts

ORIGIN = date(2024, 1, 1)


def price_value(d, t):
    """Encodes day and Berlin clock slot: lags can be checked exactly."""
    return float((d - ORIGIN).days * 1000 + features.slots([t])[0])


def make_prices(first, last, value=price_value, zone="DE-LU"):
    frames = []
    for d in scoring.days_between(first, last):
        res = 15 if d >= date(2025, 10, 1) else 60
        idx = pd.date_range(berlin_ts(d, 0), berlin_ts(d, 24), freq=f"{res}min", inclusive="left")
        frames.append(pd.DataFrame({
            "zone": zone, "delivery_date": d, "event_ts": idx, "resolution_min": res,
            "price_eur_mwh": [value(d, t) for t in idx],
            "available_ts": pd.Timestamp(berlin_ts(d - timedelta(days=1), 13)),
        }))
    return pd.concat(frames, ignore_index=True)


def make_load(first, last, zone="DE-LU", res=lambda d: 60):
    frames = []
    for d in scoring.days_between(first, last):
        idx = pd.date_range(berlin_ts(d, 0), berlin_ts(d, 24), freq=f"{res(d)}min", inclusive="left")
        frames.append(pd.DataFrame({
            "zone": zone, "event_ts": idx, "resolution_min": res(d), "load_mw": 40_000.0 + res(d),
            "available_ts_rule": pd.Timestamp(berlin_ts(d - timedelta(days=1), 10)),
            "pit_quality": "revised_backfill",
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def panel():
    days = [date(2025, 3, 30), date(2025, 9, 30), date(2025, 10, 1), date(2025, 10, 26), date(2025, 11, 4)]
    prices = make_prices(date(2025, 3, 15), date(2025, 11, 4))
    load = make_load(date(2025, 3, 15), date(2025, 11, 4))
    return features.build(prices, load, days)


def test_rows_follow_the_dst_calendar(panel):
    n = panel.groupby(["stage", "delivery_date"]).size().unstack(0)
    assert n.loc[date(2025, 3, 30)].tolist() == [92, 92] and n.loc[date(2025, 10, 26)].tolist() == [100, 100]
    assert n.loc[date(2025, 11, 4)].tolist() == [96, 96] and sorted(panel["stage"].unique()) == ["DA", "FCR"]


def test_price_lags_are_exact(panel):
    p = panel[panel["delivery_date"] == date(2025, 11, 4)]
    k = (date(2025, 11, 4) - ORIGIN).days
    for lag in features.PRICE_LAGS:
        assert np.allclose(p[f"p_d{lag}"], (k - lag) * 1000 + p["slot"])
    assert (p["p_d1_min"] == (k - 1) * 1000).all() and (p["p_d1_max"] == (k - 1) * 1000 + 95).all()
    assert np.allclose(p["p_d1_mean"], (k - 1) * 1000 + 47.5)
    assert np.allclose(p["y"], k * 1000 + p["slot"])


def test_hourly_history_and_res_flag(panel):
    p = panel[(panel["delivery_date"] == date(2025, 10, 1)) & (panel["stage"] == "DA")]
    k = (date(2025, 9, 30) - ORIGIN).days
    assert np.allclose(p["p_d1"], k * 1000 + (p["slot"] // 4) * 4)  # hourly D-1: one value per hour
    assert (p["res_flag"] == 15).all()
    assert (panel.loc[panel["delivery_date"] == date(2025, 9, 30), "res_flag"] == 60).all()


def test_dst_slots(panel):
    autumn = panel[(panel["delivery_date"] == date(2025, 10, 26)) & (panel["stage"] == "DA")].set_index("event_ts")
    first, second = pd.Timestamp("2025-10-26 00:00", tz="UTC"), pd.Timestamp("2025-10-26 01:00", tz="UTC")
    assert autumn.loc[first, "slot"] == autumn.loc[second, "slot"] == 8  # the repeated 02:00 hour
    assert autumn.loc[first, "p_d7"] == autumn.loc[second, "p_d7"]
    spring = panel[(panel["delivery_date"] == date(2025, 3, 30)) & (panel["stage"] == "DA")]
    assert not spring["slot"].isin([8, 9, 10, 11]).any() and spring["is_dst_change"].all()


def test_load_forecast_only_in_the_da_stage(panel):
    fcr, da = panel[panel["stage"] == "FCR"], panel[panel["stage"] == "DA"]
    assert fcr["load_fc"].isna().all() and fcr["avail_load"].isna().all()  # due 10:00 D-1, after 07:30
    assert da["load_fc"].notna().all() and (da["load_pit_quality"] == "revised_backfill").all()
    assert (da["avail_load"] < da["decision_ts"]).all()


def test_switch_day_prefers_quarter_hours():
    switch = date(2025, 6, 13)
    load = make_load(date(2025, 6, 1), date(2025, 6, 20), res=lambda d: 15 if d >= switch else 60)
    load = pd.concat([load, make_load(switch, switch, res=lambda d: 60)])  # both resolutions on the switch day
    prices = make_prices(date(2025, 6, 1), date(2025, 6, 20))
    p = features.build(prices, load, [switch], stages=("DA",))
    assert (p["load_fc"] == 40_015.0).all() and len(p) == 96


def test_decision_times():
    d = date(2025, 7, 15)
    assert features.decision_ts(d, "DA") == pd.Timestamp("2025-07-14 09:30", tz="UTC")  # 11:30 CEST
    assert features.decision_ts(d, "FCR") == pd.Timestamp("2025-07-14 05:30", tz="UTC")  # 07:30 CEST
    assert features.decision_ts(date(2025, 1, 15), "DA") == pd.Timestamp("2025-01-14 10:30", tz="UTC")  # CET


def test_splits():
    assert [features.split_of(d) for d in (date(2025, 9, 30), date(2025, 10, 1), date(2026, 2, 28),
                                           date(2026, 3, 1), date(2026, 11, 30), date(2026, 12, 1))] == \
        ["train", "validation", "validation", "test", "test", "live"]


# ---------------------------------------------------------------- leakage

def test_canary_published_after_the_decision_fails(panel):
    canary = panel.assign(canary=1.0, avail_canary=panel["decision_ts"] + pd.Timedelta(minutes=1))
    with pytest.raises(features.LeakageError, match="avail_canary"):
        features.check_leakage(canary)
    features.check_leakage(canary.assign(avail_canary=panel["decision_ts"] - pd.Timedelta(minutes=1)))


def test_canary_00z_trap_fails(panel):
    # Issued before the decision but published after it (00z run: issue 00:00 UTC, files 07:34 UTC; winter FCR
    # decision 06:30 UTC): availability, not issue time, decides.
    issue = panel["decision_ts"] - pd.Timedelta(hours=6)
    trap = panel.assign(nwp=1.0, issue_ts=issue, avail_nwp=issue + pd.Timedelta(hours=7, minutes=34))
    with pytest.raises(features.LeakageError):
        features.check_leakage(trap)


def test_feature_without_provenance_fails(panel):
    broken = panel.copy()
    broken.loc[broken.index[0], "avail_prices"] = pd.NaT
    with pytest.raises(features.LeakageError, match="without a recorded availability"):
        features.check_leakage(broken)


def test_no_look_ahead_poison():
    d = date(2025, 11, 4)
    prices = make_prices(date(2025, 10, 1), date(2025, 11, 20))
    load = make_load(date(2025, 10, 1), date(2025, 11, 20))
    clean = features.build(prices, load, [d])
    for stage in ("FCR", "DA"):
        t = features.decision_ts(d, stage)
        p2 = prices.assign(price_eur_mwh=prices["price_eur_mwh"].where(prices["available_ts"] < t, 1e9))
        l2 = load.assign(load_mw=load["load_mw"].where(load["available_ts_rule"] < t, 1e9))
        poisoned = features.build(p2, l2, [d], stages=(stage,))
        cols = [c for c in features.FEATURES]
        a = clean[clean["stage"] == stage][cols].reset_index(drop=True)
        assert a.equals(poisoned[cols]), stage


def test_late_publication_is_not_used():
    d = date(2025, 11, 4)
    prices = make_prices(date(2025, 10, 1), date(2025, 11, 4))
    late = prices["delivery_date"] == d - timedelta(days=1)
    prices.loc[late, "available_ts"] = features.decision_ts(d, "DA") + pd.Timedelta(hours=1)  # published late
    p = features.build(prices, make_load(date(2025, 10, 1), date(2025, 11, 4)), [d], stages=("DA",))
    assert p["p_d1"].isna().all() and p["p_d1_mean"].isna().all() and p["p_d2"].notna().all()
    assert (p["avail_prices"] < p["decision_ts"]).all()


def test_load_refuses_the_test_window(tmp_path, monkeypatch):
    days = [date(2026, 2, 27), date(2026, 3, 2)]
    prices = make_prices(date(2026, 2, 1), date(2026, 3, 2))
    path = tmp_path / "panel.parquet"
    features.build(prices, make_load(date(2026, 2, 1), date(2026, 3, 2)), days).to_parquet(path)
    v = features.load(("validation",), "DA", path)
    assert set(v["delivery_date"]) == {date(2026, 2, 27)}
    with pytest.raises(RuntimeError, match="pre-registration"):
        features.load(("validation", "test"), "DA", path)
    stamp = tmp_path / "v1.yaml.ots"
    stamp.write_bytes(b"stamp")
    monkeypatch.setattr(scoring, "PREREG_STAMP", stamp)
    assert set(features.load(("test",), "DA", path)["delivery_date"]) == {date(2026, 3, 2)}
