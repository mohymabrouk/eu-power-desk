"""A2 LightGBM-q on small synthetic data: refit calendar, contract, skill over a naive, no look-ahead."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a0, a2, features, scoring
from eu_power_desk.features import decision_ts
from eu_power_desk.scoring import QCOLS
from test_a0 import make_prices
from test_a1 import structured
from test_features import make_load

FAST = {**a2.PARAMS, "n_estimators": 60, "min_child_samples": 20}
FIRST, LAST = date(2025, 7, 1), date(2025, 11, 5)
DAYS = scoring.days_between(date(2025, 10, 20), date(2025, 11, 3))  # 25-h day 2025-10-26, refit on 11-01


def panel_of(prices):
    return features.build(prices, make_load(FIRST, LAST), scoring.days_between(FIRST, LAST), stages=("DA",))


def run(prices, days=DAYS):
    return a2.run(panel_of(prices), prices, days, params=FAST, workers=1)


@pytest.fixture(scope="module")
def small_run():
    prices = make_prices(FIRST, LAST, structured())
    fc, skipped = run(prices)
    return prices, fc, skipped


def test_refit_days_are_the_first_day_and_each_month_start():
    days = scoring.days_between(date(2025, 10, 1), date(2026, 2, 28))
    assert a2.refit_days(days) == [date(2025, 10, 1), date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1),
                                   date(2026, 2, 1)]
    assert a2.refit_days(DAYS) == [date(2025, 10, 20), date(2025, 11, 1)]


def test_forecast_contract_on_small_run(small_run):
    prices, fc, skipped = small_run
    assert skipped == [] and a2.a1.checks(fc, DAYS, zones=1) == []
    assert fc.groupby("delivery_date").size()[date(2025, 10, 26)] == 100
    assert (fc["issued_ts"] == fc["delivery_date"].map(decision_ts)).all()
    # the block from 11-01 was trained on labels up to 10-31, published 13:00 on 10-30
    nov = fc[fc["delivery_date"] >= date(2025, 11, 1)]
    label_ts = a2.label_availability(prices).loc["DE-LU"]
    assert (nov["inputs_available_max"] >= label_ts[date(2025, 10, 31)]).all()


def test_a2_beats_a_naive_on_learnable_prices(small_run):
    prices, fc, _ = small_run
    base, _ = a0.run(prices, DAYS, models={"A0_EPF": a0.MODELS["A0_EPF"]})
    actual = prices[prices["delivery_date"].isin(DAYS)]
    s = scoring.evaluate(pd.concat([base, fc]), actual, DAYS, references=["A0_EPF"])["summary"].set_index("model")
    assert s.loc["A2", "crps"] < s.loc["A0_EPF", "crps"]


def test_no_look_ahead_poison():
    # Garbage in every price not yet public at 11:30 on D-1 (features and training labels alike) must not change
    # A2's forecast for D, here a refit day, so the month's model is trained right up to the cutoff.
    prices = make_prices(FIRST, LAST, structured(seed=5))
    d = date(2025, 11, 1)
    poisoned = prices.copy()
    future = poisoned["available_ts"] >= decision_ts(d)
    assert poisoned.loc[future, "delivery_date"].min() == d
    poisoned.loc[future, "price_eur_mwh"] = 1e6
    clean, _ = run(prices)
    dirty, _ = run(poisoned)
    pick = lambda f, day: f[f["delivery_date"] == day].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(pick(clean, d), pick(dirty, d))
    later = d + timedelta(days=2)
    assert not np.allclose(pick(clean, later)[QCOLS], pick(dirty, later)[QCOLS])  # positive control


def test_a2_refuses_the_test_window():
    prices = make_prices(date(2026, 1, 1), date(2026, 3, 5), structured())
    with pytest.raises(RuntimeError, match="pre-registration"):
        a2.run(pd.DataFrame(), prices, [date(2026, 3, 2)], params=FAST, workers=1)
