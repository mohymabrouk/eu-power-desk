"""A3 Chronos-2 zero-shot: context and covariates, contract, no look-ahead (fake model); the real model only if
its pinned weights are already in the local Hugging Face cache (never downloaded in tests)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a1, a3, scoring
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import G21, QCOLS
from test_a0 import make_prices
from test_a1 import structured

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
