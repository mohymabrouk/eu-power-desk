"""A0 seasonal-naive baseline on synthetic prices: known answers, no look-ahead, clock changes."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a0, scoring
from eu_power_desk.common import BERLIN, berlin_ts
from eu_power_desk.scoring import G21, QCOLS


def make_prices(first: date, last: date, value, zone: str = "DE-LU") -> pd.DataFrame:
    """Price rows like da_price.parquet: hourly before 2025-10-01, 15-min after; public 13:00 Berlin on D-1."""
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


def weekly(d, t):
    local = t.tz_convert(BERLIN)
    return 50.0 + 10 * d.weekday() + local.hour + local.minute / 60


def noisy(seed=0):
    rng = np.random.default_rng(seed)
    cache = {}
    return lambda d, t: cache.setdefault(t, float(rng.normal(80, 30)))


def test_weekly_pattern_is_forecast_exactly():
    # Prices repeat every 7 days: A0's errors are all zero, so every quantile equals the actual price (CRPS 0).
    prices = make_prices(date(2025, 11, 1), date(2026, 1, 31), weekly)
    days = scoring.days_between(date(2026, 1, 5), date(2026, 1, 31))
    fc, skipped = a0.run(prices, days)
    assert skipped == []
    res = scoring.evaluate(fc, prices[prices["delivery_date"].isin(days)], days, references=["A0"])
    s = res["summary"].set_index("model")
    assert s.loc["A0", "crps"] == pytest.approx(0, abs=1e-9) and s.loc["NAIVE_D1", "crps"] > 1
    assert s.loc["A0", "cov_PI80"] == 1


def test_no_look_ahead_poison():
    # Garbage in every price not yet public at 11:30 on D-1 must not change the forecast for D.
    prices = make_prices(date(2025, 10, 1), date(2025, 12, 31), noisy())
    d = date(2025, 12, 10)
    m, avail = a0.slot_matrix(prices)
    clean = {name: a0.forecast_day(m, avail, d, lag) for name, lag in a0.MODELS.items()}

    poisoned = prices.copy()
    future = poisoned["available_ts"] > a0.decision_ts(d)
    assert future.any() and poisoned.loc[future, "delivery_date"].min() == d
    poisoned.loc[future, "price_eur_mwh"] = 1e6
    m2, avail2 = a0.slot_matrix(poisoned)
    for name, lag in a0.MODELS.items():
        q, used = a0.forecast_day(m2, avail2, d, lag)
        assert np.array_equal(q, clean[name][0]) and used == clean[name][1] <= a0.decision_ts(d)

    # Positive control: changing D-1, which IS public at the decision time, must change every forecast.
    changed = prices.copy()
    changed.loc[changed["delivery_date"] == d - timedelta(days=1), "price_eur_mwh"] += 100
    m3, avail3 = a0.slot_matrix(changed)
    for name, lag in a0.MODELS.items():
        assert not np.array_equal(a0.forecast_day(m3, avail3, d, lag)[0], clean[name][0])


def test_epf_rule_known_answer():
    # Price = day number (flat within the day). D-7 errors are always 7, D-1 errors always 1.
    # EPF naive: over any 28 days, 12 errors of 7 (Mon/Sat/Sun) and 16 of 1 -> median error 1.
    first = date(2025, 10, 1)
    prices = make_prices(first, date(2025, 12, 31), lambda d, t: float((d - first).days))
    m, avail = a0.slot_matrix(prices)
    median = list(G21).index(0.5)
    for d in scoring.days_between(date(2025, 12, 1), date(2025, 12, 14)):
        k = (d - first).days
        q_a0 = a0.forecast_day(m, avail, d, 7)[0]
        q_epf = a0.forecast_day(m, avail, d, a0.epf_lag)[0]
        assert np.allclose(q_a0, k)  # D-7 value + 7, every quantile
        expected_src = k - 7 if d.strftime("%a") in ("Mon", "Sat", "Sun") else k - 1
        assert np.allclose(q_epf[median], expected_src + 1)
        assert np.allclose(q_epf[0], expected_src + 1) and np.allclose(q_epf[-1], expected_src + 7)


def test_issue_time_and_inputs_in_output():
    prices = make_prices(date(2025, 10, 1), date(2025, 12, 31), noisy(1))
    days = scoring.days_between(date(2025, 12, 1), date(2025, 12, 31))
    fc, _ = a0.run(prices, days)
    assert (fc["inputs_available_max"] <= fc["issued_ts"]).all()
    assert (fc["issued_ts"] == fc["delivery_date"].map(a0.decision_ts)).all()
    assert a0.checks(fc, prices, days) == []


def test_clock_change_days():
    # Validation has no spring change and 2026-03-29 is in the locked test window, so spring uses 2025-03-30
    # (hourly history: also checks the hourly -> quarter-hour path).
    prices = make_prices(date(2025, 2, 15), date(2025, 10, 31), noisy(2))
    fc, _ = a0.run(prices, [date(2025, 10, 26), date(2025, 3, 30)])
    a = fc[fc["model"] == "A0"]
    autumn = a[a["delivery_date"] == date(2025, 10, 26)].set_index("event_ts")
    spring = a[a["delivery_date"] == date(2025, 3, 30)]
    assert len(autumn) == 100 and len(spring) == 92
    first, second = pd.Timestamp("2025-10-26 00:00", tz="UTC"), pd.Timestamp("2025-10-26 01:00", tz="UTC")
    assert first.tz_convert(BERLIN).hour == second.tz_convert(BERLIN).hour == 2  # the repeated 02:00
    assert (autumn.loc[first, QCOLS] == autumn.loc[second, QCOLS]).all()


def test_slot_matrix_rules():
    prices = make_prices(date(2025, 9, 28), date(2026, 3, 30), noisy(3))
    m, _ = a0.slot_matrix(prices)
    # hourly history: the 4 slots of an hour carry the hour's price
    hourly = prices[prices["delivery_date"] == date(2025, 9, 29)]["price_eur_mwh"].to_numpy()
    assert np.array_equal(m.loc[date(2025, 9, 29)].to_numpy(), np.repeat(hourly, 4))
    # 25-h day: the repeated 02:00-03:00 slots hold the mean of both occurrences
    day = prices[prices["delivery_date"] == date(2025, 10, 26)].set_index("event_ts")["price_eur_mwh"]
    both = [day[pd.Timestamp("2025-10-26 00:00", tz="UTC")], day[pd.Timestamp("2025-10-26 01:00", tz="UTC")]]
    assert m.loc[date(2025, 10, 26), 8] == pytest.approx(np.mean(both))
    # 23-h day: the missing 02:00-03:00 slots repeat 01:45
    assert (m.loc[date(2026, 3, 29), [8, 9, 10, 11]] == m.loc[date(2026, 3, 29), 7]).all()
    assert not m.isna().any().any()


def test_short_history_is_skipped_not_guessed():
    prices = make_prices(date(2025, 11, 1), date(2025, 12, 31), noisy(4))
    days = [date(2025, 11, 20), date(2025, 12, 20)]
    fc, skipped = a0.run(prices, days)
    assert ("A0", "DE-LU", date(2025, 11, 20)) in skipped
    assert set(fc["delivery_date"]) == {date(2025, 12, 20)}


def test_missing_lag_day_is_skipped():
    prices = make_prices(date(2025, 10, 1), date(2025, 12, 31), noisy(5))
    prices = prices[prices["delivery_date"] != date(2025, 12, 13)]
    fc, skipped = a0.run(prices, [date(2025, 12, 20)])  # a Saturday: A0 and A0_EPF both need 2025-12-13
    assert sorted(skipped) == [("A0", "DE-LU", date(2025, 12, 20)), ("A0_EPF", "DE-LU", date(2025, 12, 20))]
    assert set(fc["model"]) == {"NAIVE_D1"}


def test_run_refuses_test_window():
    prices = make_prices(date(2026, 1, 1), date(2026, 3, 10), noisy(6))
    with pytest.raises(RuntimeError, match="pre-registration"):
        a0.run(prices, [date(2026, 3, 5)])
