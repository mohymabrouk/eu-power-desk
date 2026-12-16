"""Recalibration on synthetic data: coverage repaired, no look-ahead, history rules, price limits."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eu_power_desk import recal, scoring
from eu_power_desk.common import berlin_ts
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import G21, QCOLS

FIRST, LAST = date(2025, 10, 1), date(2026, 1, 8)  # 100 days, one of them 25 h long
ALL = scoring.days_between(FIRST, LAST)
DAYS = ALL[60:]
MED = QCOLS.index("q50")


def synthetic(spread=0.5, bias=0.0, seed=0):
    """Prices N(mu, sigma_slot); a forecast whose bands are `spread` times the right width and whose centre is off."""
    rng = np.random.default_rng(seed)
    fc, px = [], []
    for d in ALL:
        ts = target_index(d)
        h = np.arange(len(ts)) / 4
        mu, sigma = 60 + 20 * np.sin(h / 24 * 2 * np.pi), 5 + 10 * (h > 12)
        px.append(pd.DataFrame({"zone": "DE-LU", "delivery_date": d, "event_ts": ts, "resolution_min": 15,
                                "price_eur_mwh": rng.normal(mu, sigma),
                                "available_ts": pd.Timestamp(berlin_ts(d - timedelta(days=1), 13))}))
        q = pd.DataFrame((mu + bias)[:, None] + spread * sigma[:, None] * stats.norm.ppf(G21), columns=QCOLS)
        fc.append(pd.concat([pd.DataFrame({"model": "M", "zone": "DE-LU", "delivery_date": d, "event_ts": ts,
                                           "issued_ts": decision_ts(d),
                                           "inputs_available_max": decision_ts(d) - pd.Timedelta(hours=1)}), q], axis=1))
    return pd.concat(fc, ignore_index=True), pd.concat(px, ignore_index=True)


def cover(fc, px, name="PI90"):
    s = scoring.score(fc, px)
    return s[f"hit_{name}"].mean(), s["crps"].mean()


@pytest.mark.parametrize("method", recal.METHODS)
def test_narrow_bands_are_widened_to_nominal_and_crps_falls(method):
    fc, px = synthetic(spread=0.5)
    raw = fc[fc["delivery_date"].isin(DAYS)]
    cal = recal.apply(fc, px, DAYS, method, 56)
    assert set(cal["model"]) == {"M_CAL"} and len(cal) == len(raw)
    (c0, l0), (c1, l1) = cover(raw, px), cover(cal, px)
    assert c0 < 0.65 and abs(c1 - 0.90) < 0.025 and l1 < l0


def test_right_bands_stay_put():
    fc, px = synthetic(spread=1.0)
    cal = recal.apply(fc, px, DAYS, "relative", 56).set_index("event_ts")
    raw = fc[fc["delivery_date"].isin(DAYS)].set_index("event_ts")
    assert (cal[["q05", "q50", "q95"]] - raw[["q05", "q50", "q95"]]).abs().mean().max() < 1.0


def test_shift_removes_a_bias_and_scale_keeps_the_median():
    fc, px = synthetic(spread=1.0, bias=8.0)
    raw = fc[fc["delivery_date"].isin(DAYS)].set_index("event_ts")["q50"]
    moved = recal.apply(fc, px, DAYS, "shift", 56).set_index("event_ts")["q50"] - raw
    assert moved.mean() == pytest.approx(-8, abs=1)
    assert np.allclose(recal.apply(fc, px, DAYS, "scale", 56).set_index("event_ts")["q50"], raw)


@pytest.mark.parametrize("method", recal.METHODS)
def test_no_look_ahead(method):
    """Prices of the delivery day and later, public after the decision, must not move the forecast."""
    fc, px = synthetic()
    d = DAYS[10]
    poisoned = px.assign(price_eur_mwh=px["price_eur_mwh"].where(px["delivery_date"] < d, 3999.0))
    a, b = (recal.apply(fc, p, [d], method, 56) for p in (px, poisoned))
    pd.testing.assert_frame_equal(a, b)
    moved = px.assign(price_eur_mwh=px["price_eur_mwh"].where(px["delivery_date"] != d - timedelta(days=1), 3999.0))
    assert not recal.apply(fc, moved, [d], method, 56)[QCOLS].equals(a[QCOLS])  # D-1's price is public: it must count


def test_a_label_published_late_is_not_used():
    fc, px = synthetic()
    d, late = DAYS[0], DAYS[0] - timedelta(days=1)
    px.loc[px["delivery_date"] == late, "available_ts"] = decision_ts(d)  # not strictly before
    a = recal.apply(fc, px, [d], "shift", 28)
    px.loc[px["delivery_date"] == late, "price_eur_mwh"] = 3999.0
    pd.testing.assert_frame_equal(a, recal.apply(fc, px, [d], "shift", 28))


def test_inputs_available_max_covers_the_labels_used():
    fc, px = synthetic()
    fc["inputs_available_max"] = fc["issued_ts"] - pd.Timedelta(days=5)
    cal = recal.apply(fc, px, DAYS)
    public = cal["delivery_date"].map(lambda d: pd.Timestamp(berlin_ts(d - timedelta(days=2), 13)))
    assert (cal["inputs_available_max"] == public).all() and (cal["inputs_available_max"] < cal["issued_ts"]).all()


def test_too_little_history_gives_no_forecast_and_gaps_are_skipped():
    fc, px = synthetic()
    assert recal.apply(fc, px, ALL[:recal.MIN_DAYS]).empty
    assert len(recal.apply(fc, px, [ALL[recal.MIN_DAYS]])) > 0
    hole = fc[~fc["delivery_date"].isin(ALL[30:60])]  # the last usable days count, however old
    assert len(recal.apply(hole, px, [DAYS[0]])) == 96


def test_output_is_sorted_and_inside_the_price_limits():
    fc, px = synthetic()
    fc[QCOLS] -= 520  # q01 of a band near the floor
    px["price_eur_mwh"] = (px["price_eur_mwh"] - 520).clip(lower=-500)
    q = recal.apply(fc, px, DAYS)[QCOLS].to_numpy()
    assert (np.diff(q, axis=1) >= 0).all() and q.min() >= -500


def test_level_quantiles_match_numpy():
    e = np.random.default_rng(1).normal(size=(501, len(G21)))
    assert np.allclose(recal.level_quantiles(e), [np.quantile(e[:, k], t) for k, t in enumerate(G21)])


def test_select_puts_an_admissible_setting_first():
    fc, px = synthetic()
    t = recal.select(fc, px, DAYS)
    assert bool(t.loc[0, "admissible"]) and t.loc[0, "setting"] != "raw"
    assert not bool(t.set_index("setting").loc["raw", "admissible"])
    assert len(t) == 1 + len(recal.METHODS) * len(recal.WINDOWS)
