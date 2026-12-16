"""A3 Chronos-2 zero-shot: context and covariates, contract, no look-ahead (fake model); the real model only if
its pinned weights are already in the local Hugging Face cache (never downloaded in tests)."""

import argparse
import inspect
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a1, a3, features, scoring
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import G21, QCOLS
from eu_power_desk.weather import VARS
from test_a0 import make_prices
from test_a1 import structured
from test_weather_arms import NO_WX, panel_of, prices_from, wind

CTX = 28 * 96
DAYS = scoring.days_between(date(2025, 10, 22), date(2025, 10, 28))  # 25-h day 2025-10-26


class FakeChronos:
    """Seasonal naive on the last day of context, widened per level; records every input."""
    quantiles = list(np.round(np.arange(0.01, 1.0, 0.01), 2))  # a superset of G21, like a real model's grid

    def __init__(self):
        self.calls = []

    def predict(self, inputs, prediction_length, batch_size):
        self.calls += inputs
        out = []
        for x in inputs:
            assert np.isfinite(x["target"][-96:]).all()
            if "future_covariates" in x:
                assert all(len(v) == prediction_length for v in x["future_covariates"].values())
                assert all(len(v) == len(x["target"]) for v in x["past_covariates"].values())
            base = np.resize(x["target"][-96:], prediction_length)
            z = np.asarray(self.quantiles)[:, None] - 0.5
            out.append((base[None, :] + 40 * z)[None])  # (1 variate, levels, horizon)
        return out


@pytest.fixture(scope="module")
def small_run():
    prices = make_prices(date(2025, 9, 1), date(2025, 10, 28), structured())
    fake = FakeChronos()
    fc, skipped = a3.run(prices, DAYS, fake, context=CTX)
    return prices, fc, skipped, fake


def test_forecast_contract_on_small_run(small_run):
    prices, fc, skipped, fake = small_run
    assert skipped == [] and a1.checks(fc, DAYS, zones=1) == []
    assert fc.groupby("delivery_date").size()[date(2025, 10, 26)] == 100
    np.testing.assert_allclose(fc[QCOLS].iloc[0].diff().dropna(), np.diff(G21) * 40)  # G21 picked from the grid


def test_context_ends_at_midnight_and_covariates_are_the_calendar(small_run):
    prices, _, _, fake = small_run
    d = date(2025, 10, 27)
    x, idx, used = a3.model_input(a3.series(prices), d, {d}, CTX)
    last_day = prices[prices["delivery_date"] == d - timedelta(days=1)]
    np.testing.assert_array_equal(x["target"][-len(last_day):], last_day["price_eur_mwh"])  # D-1 ends it
    assert len(x["target"]) == CTX and (idx == target_index(d)).all()
    assert used == last_day["available_ts"].max()
    fut = x["future_covariates"]
    assert fut["slot"][0] == 0 and fut["slot"][-1] == 95 and set(fut["weekday"]) == {"0"} and fut["holiday"].all()
    assert x["past_covariates"]["holiday"].sum() == 0


def test_day_skipped_when_d1_is_not_public_by_the_decision():
    prices = make_prices(date(2025, 9, 1), date(2025, 10, 28), structured())
    late = prices["delivery_date"] == date(2025, 10, 24)
    prices.loc[late, "available_ts"] = decision_ts(date(2025, 10, 25)) + pd.Timedelta(minutes=1)
    fc, skipped = a3.run(prices, DAYS, FakeChronos(), context=CTX)
    assert skipped == [("DE-LU", date(2025, 10, 25))]


def test_no_look_ahead_poison():
    prices = make_prices(date(2025, 9, 1), date(2025, 10, 28), structured(seed=5))
    d = date(2025, 10, 24)
    poisoned = prices.copy()
    future = poisoned["available_ts"] >= decision_ts(d)
    assert poisoned.loc[future, "delivery_date"].min() == d
    poisoned.loc[future, "price_eur_mwh"] = 1e6
    clean, _ = a3.run(prices, DAYS, FakeChronos(), context=CTX)
    dirty, _ = a3.run(poisoned, DAYS, FakeChronos(), context=CTX)
    pick = lambda f, day: f[f["delivery_date"] == day].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(pick(clean, d), pick(dirty, d))
    assert not np.allclose(pick(clean, d + timedelta(days=2))[QCOLS], pick(dirty, d + timedelta(days=2))[QCOLS])


def test_a3_refuses_the_test_window():
    prices = make_prices(date(2026, 1, 1), date(2026, 3, 5), structured())
    with pytest.raises(RuntimeError, match="pre-registration"):
        a3.run(prices, [date(2026, 3, 2)], FakeChronos(), context=CTX)


# ---------------------------------------------------------------- weather covariates (A3_WX, A3_WXT)

class WindChronos(FakeChronos):
    """FakeChronos moved by the covariates it is given: the future wind (0 where unknown) and the mean past wind."""

    def predict(self, inputs, prediction_length, batch_size):
        base = super().predict(inputs, prediction_length, batch_size)
        return [b - 6 * np.nan_to_num(x["future_covariates"]["ws100"]) - np.nanmean(x["past_covariates"]["ws100"])
                for b, x in zip(base, inputs)]


@pytest.fixture(scope="module")
def wx_data():
    w = wind()
    prices = prices_from(w)
    return w, prices, panel_of(prices, w)  # weather of each day = the run that fed that day's DA decision


def wx_input(panel, prices, d, calendar=False):
    wx = panel.set_index("event_ts")[[*VARS, "avail_nwp"]]
    return a3.model_input(a3.series(prices), d, set(), CTX, calendar, wx)


def test_weather_covariates_are_each_days_own_da_run(wx_data):
    w, prices, panel = wx_data
    d = date(2025, 10, 27)  # the day after the 25-h day
    x, idx, used = wx_input(panel, prices, d)
    past, future = x["past_covariates"], x["future_covariates"]
    assert set(past) == set(future) == set(VARS)  # A3_WX: the 5 zone means, no calendar, no PCA score, no load
    np.testing.assert_allclose(future["ws100"], w[d], rtol=1e-6)
    grid = pd.date_range(end=idx[0] - a3.STEP, periods=CTX, freq=a3.STEP)
    days = grid.tz_convert("Europe/Berlin").date
    run_day = np.array([w[day] if day != NO_WX else np.nan for day in days])
    np.testing.assert_allclose(past["ws100"], run_day, rtol=1e-6)  # D-k carries D-k's run, over the 25-h day too
    assert used == panel.loc[panel["delivery_date"] == d, "avail_nwp"].iloc[0] > a3.model_input(
        a3.series(prices), d, set(), CTX, False)[2]  # the weather run is the latest input, later than any price
    both = wx_input(panel, prices, d, calendar=True)[0]
    assert set(both["future_covariates"]) == {*VARS, "slot", "weekday", "holiday"}  # A3_WXT
    np.testing.assert_array_equal(both["past_covariates"]["t2m"], past["t2m"])


def test_context_day_without_a_run_stays_nan(wx_data):
    w, prices, panel = wx_data
    d = NO_WX + timedelta(days=5)
    x, idx, _ = wx_input(panel, prices, d)
    grid = pd.date_range(end=idx[0] - a3.STEP, periods=CTX, freq=a3.STEP)
    gone = np.asarray(grid.isin(target_index(NO_WX)))
    assert gone.sum() == 96
    for v in VARS:
        np.testing.assert_array_equal(np.isnan(x["past_covariates"][v]), gone)
        assert np.isfinite(x["future_covariates"][v]).all()
    assert np.isfinite(x["target"]).all()


def test_day_without_its_own_run_is_still_forecast(wx_data):
    w, prices, panel = wx_data
    x, _, used = wx_input(panel, prices, NO_WX)
    assert all(np.isnan(v).all() for v in x["future_covariates"].values())  # unknown, never filled
    assert used < decision_ts(NO_WX)
    fc, skipped = a3.run(prices, [NO_WX], WindChronos(), "A3_WX", False, CTX, weather=panel)
    assert skipped == [] and len(fc) == 96 and set(fc["model"]) == {"A3_WX"} and a1.checks(fc, [NO_WX], 1) == []


@pytest.mark.parametrize("calendar", [False, True])
def test_future_weather_never_changes_a_forecast(wx_data, calendar):
    w, prices, panel = wx_data
    d = date(2025, 10, 24)
    go = lambda p: a3.run(prices, DAYS, WindChronos(), "X", calendar, CTX, weather=p)[0]  # noqa: E731
    pick = lambda f: f[f["delivery_date"] == d].reset_index(drop=True)  # noqa: E731
    clean = go(panel)
    assert a1.checks(clean, DAYS, zones=1) == []
    run = panel.drop_duplicates("delivery_date").set_index("delivery_date")["avail_nwp"]
    assert (clean["inputs_available_max"] >= clean["delivery_date"].map(run)).all()
    later = panel_of(prices, {k: (v if k <= d else 99.0) for k, v in w.items()})
    pd.testing.assert_frame_equal(pick(clean), pick(go(later)))
    for changed in (d, d - timedelta(days=3)):  # positive controls: D's own run and a past one do matter
        other = panel_of(prices, {k: (v if k != changed else 30.0) for k, v in w.items()})
        assert not np.allclose(pick(clean)[QCOLS], pick(go(other))[QCOLS])


def test_weather_arm_refuses_leaky_weather_and_the_fcr_stage(wx_data):
    _, prices, panel = wx_data
    leaky = panel.assign(avail_nwp=panel["decision_ts"].where(panel["avail_nwp"].notna(), panel["avail_nwp"]))
    with pytest.raises(features.LeakageError):
        a3.run(prices, DAYS, WindChronos(), "A3_WX", False, CTX, weather=leaky)
    with pytest.raises(ValueError, match="stages"):
        a3.run(prices, DAYS, WindChronos(), "A3_WX", False, CTX, weather=panel.assign(stage="FCR"))


def test_chronos2_forecasts_each_input_on_its_own_by_default():
    """A batch holds several delivery days: with cross_learning a later day's context leaks into an earlier one."""
    from chronos import Chronos2Pipeline
    assert inspect.signature(Chronos2Pipeline.predict).parameters["cross_learning"].default is False


def test_arms_of_a_run():
    parser, table = argparse.ArgumentParser(), ["A3_WX", "A3_WXT"]
    pick = lambda models, warmup: a3.pick_arms(  # noqa: E731
        parser, argparse.Namespace(models=models, warmup=warmup), table, ["A3_WX"])
    assert pick(None, False) == table and pick(None, True) == ["A3_WX"] and pick(["A3_WXT"], True) == ["A3_WXT"]
    for bad in ((["A3_WX"], False), (["A3"], True)):  # a validation table with an arm missing; an arm of another table
        with pytest.raises(SystemExit):
            pick(*bad)


# ---------------------------------------------------------------- real weights (only if cached)

def test_real_chronos2_forecasts_a_clean_periodic_series():
    # A wiring check, not a benchmark: on daily + weekly shape with noise sd 1, a correctly aligned forecast has a
    # median error near the noise; a one-hour shift or a wrong quantile index would not.
    try:
        pipe = a3.load_pipeline(local_only=True)
    except Exception:
        pytest.skip("Chronos-2 weights not in the local Hugging Face cache")
    rng = np.random.default_rng(0)
    law = lambda d, t: (60 + 15 * (d.weekday() >= 5) + 20 * np.sin(2 * np.pi * a3.slots([t])[0] / 96)  # noqa: E731
                        + rng.normal(0, 1))
    prices = make_prices(date(2025, 10, 1), date(2025, 11, 4), law)
    days = scoring.days_between(date(2025, 10, 29), date(2025, 11, 4))
    fc, skipped = a3.run(prices, days, pipe, context=CTX)
    assert skipped == [] and a1.checks(fc, days, zones=1) == []
    m = fc.merge(prices[["event_ts", "price_eur_mwh"]], on="event_ts")
    assert (m["q50"] - m["price_eur_mwh"]).abs().mean() < 1.5
    inside = (m["q10"] <= m["price_eur_mwh"]) & (m["price_eur_mwh"] <= m["q90"])
    assert inside.mean() > 0.5
