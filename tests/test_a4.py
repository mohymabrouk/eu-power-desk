"""A4 Chronos-3 zero-shot: A3's inputs, the options that keep the backtest honest, quantile picking (fake model); the
real model only if its pinned weights are already in the local Hugging Face cache (never downloaded in tests)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a1, a3, a4, scoring
from eu_power_desk.scoring import G21, QCOLS
from test_a3 import CTX, FakeChronos
from test_weather_arms import DAYS, panel_of, prices_from, wind

LEVELS = [0.001, 0.005, *(round(k / 100, 2) for k in range(1, 100)), 0.995, 0.999]  # Chronos-3's 103


class FakeChronos3(FakeChronos):
    """The raw library pipeline: 103 levels, and it records the options of every call."""
    quantiles = LEVELS

    def __init__(self):
        super().__init__()
        self.options = []

    def predict(self, inputs, prediction_length, batch_size, **options):
        self.options.append(options)
        return super().predict(inputs, prediction_length, batch_size)


@pytest.fixture(scope="module")
def data():
    w = wind()
    prices = prices_from(w)
    return w, prices, panel_of(prices, w)


def test_days_of_a_batch_are_forecast_separately_and_prices_may_go_negative(data):
    _, prices, panel = data
    fake = FakeChronos3()
    a3.run(prices, DAYS, a4.Chronos3(fake), "A4_WX", False, CTX, weather=panel)
    assert fake.options and all(
        o == {"cross_learning": False, "clip_nonnegative": False, "snap_integers": False} for o in fake.options)


def test_options_exist_in_the_installed_library():
    import inspect
    from chronos import Chronos3Pipeline
    params = inspect.signature(Chronos3Pipeline.predict).parameters
    assert set(a4.OPTIONS) <= set(params)
    assert params["trend_differencing"].default is False  # the other adjustment that would change the forecasts


def test_g21_is_picked_from_the_103_levels(data):
    _, prices, panel = data
    assert len(LEVELS) == 103 and set(G21) <= set(LEVELS)
    fc, skipped = a3.run(prices, DAYS, a4.Chronos3(FakeChronos3()), "A4_WX", False, CTX, weather=panel)
    assert skipped == [] and a1.checks(fc, DAYS, zones=1) == [] and set(fc["model"]) == {"A4_WX"}
    np.testing.assert_allclose(fc[QCOLS].iloc[0].diff().dropna(), np.diff(G21) * 40)


def test_every_a4_arm_gets_the_inputs_of_its_a3_twin(data):
    _, prices, panel = data
    assert a4.arm_names() == {"A4_NOCOV": "A3_NOCOV", "A4_WX": "A3_WX"}
    assert list(a4.arm_names("base")) == ["A4_BASE_NOCOV", "A4_BASE_WX"]  # never mixed up with small
    for twin in a4.arm_names().values():
        calendar, weather = a3.ARMS[twin]
        two, three = FakeChronos(), FakeChronos3()
        for pipe in (two, a4.Chronos3(three)):
            a3.run(prices, DAYS[:3], pipe, "X", calendar, CTX, weather=panel if weather else None)
        assert len(two.calls) == len(three.calls) == 3
        for a, b in zip(two.calls, three.calls):
            np.testing.assert_equal(a, b)


# ---------------------------------------------------------------- real weights (only if cached)

@pytest.fixture(scope="module")
def real():
    try:
        return a4.load_pipeline(local_only=True)
    except Exception:
        pytest.skip("Chronos-3 small weights not in the local Hugging Face cache")


def test_real_chronos3_has_the_g21_levels(real):
    assert list(real.quantiles) == LEVELS


def test_real_chronos3_reads_the_weather_and_not_the_other_days_of_the_batch(real, data):
    """Prices driven by a wind they do not reveal: the weather arm must beat the price-only one. And D's forecast must
    not move when everything public only after D's decision changes, although later days share D's batch."""
    w, prices, panel = data
    days = DAYS[2:5]  # 27 to 29 October: equal length, so one batch
    kw = dict(with_covariates=False, context=14 * 96)
    plain, _ = a3.run(prices, days, real, "A4_NOCOV", **kw)
    wx, skipped = a3.run(prices, days, real, "A4_WX", weather=panel, **kw)
    assert skipped == [] and a1.checks(wx, days, zones=1) == []
    loss = lambda f: scoring.score(f, prices)["crps"].mean()  # noqa: E731
    assert loss(wx) < 0.6 * loss(plain)

    d = days[0]
    poisoned = prices.assign(price_eur_mwh=prices["price_eur_mwh"].where(prices["delivery_date"] < d, 900.0))
    dirty, _ = a3.run(poisoned, days, real, "A4_WX", weather=panel_of(poisoned, {
        k: (v if k <= d else 40.0) for k, v in w.items()}), **kw)
    pick = lambda f, day: f.loc[f["delivery_date"] == day, QCOLS].to_numpy()  # noqa: E731
    np.testing.assert_allclose(pick(dirty, d), pick(wx, d), atol=0.01)
    assert np.abs(pick(dirty, days[2]) - pick(wx, days[2])).max() > 10  # positive control: later days do see it
