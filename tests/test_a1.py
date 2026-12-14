"""A1 LEAR-QRA on small synthetic data: scaling, a known law, QRA calibration, no look-ahead, clock changes."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a1, scoring
from eu_power_desk.common import BERLIN
from eu_power_desk.features import decision_ts
from eu_power_desk.scoring import G21, QCOLS
from test_a0 import make_prices

SMALL = {"windows": (28, 56), "qra_window": 14}  # fast settings; the real run uses (182, 364) and 182


def structured(seed=0):
    """Weekly and daily shape plus AR(1) day noise and quarter-hour noise: something LEAR can learn."""
    rng = np.random.default_rng(seed)
    level, cache = {}, {}

    def value(d, t):
        if d not in level:
            prev = level.get(d - timedelta(days=1), 0.0)
            level[d] = 0.7 * prev + rng.normal(0, 8)
        if t not in cache:
            local = t.tz_convert(BERLIN)
            shape = 20 * np.sin(2 * np.pi * (local.hour * 4 + local.minute // 15) / 96)
            cache[t] = 80 + 15 * (d.weekday() >= 5) * -1 + shape + level[d] + rng.normal(0, 3)
        return cache[t]
    return value


def test_asinh_scaling_round_trip():
    x = np.random.default_rng(1).normal(50, 40, (200, 5))
    s = a1.fit_scaler(x)
    np.testing.assert_allclose(a1.from_asinh(a1.to_asinh(x, s), s), x, rtol=1e-12, atol=1e-9)
    const = np.full((10, 1), 7.0)
    assert a1.fit_scaler(const)[1][0] == 1.0  # a zero MAD does not divide by zero


def test_refit_days_cover_the_qra_window():
    days = scoring.days_between(date(2025, 10, 1), date(2025, 10, 20))
    lear, qra = a1.anchors(days, qra_window=14)
    assert lear[0] == date(2025, 9, 17) and qra == [date(2025, 10, 1), date(2025, 10, 8), date(2025, 10, 15)]
    assert all((b - a).days == 7 for a, b in zip(lear, lear[1:]))


def test_lear_learns_a_noise_free_weekly_law():
    # Price = weekday level + hourly shape, exactly: LEAR (weekday dummies + D-7 lag) must get close.
    law = lambda d, t: 60 + 5 * d.weekday() + 10 * np.cos(2 * np.pi * t.tz_convert(BERLIN).hour / 24)  # noqa: E731
    z = a1.ZoneData(make_prices(date(2025, 6, 1), date(2025, 9, 30), law), set())
    P = np.arange(z.pos[date(2025, 7, 1)], z.pos[date(2025, 9, 1)])
    lear = a1.fit_lear(z, z.usable(P, z.known(pd.Timestamp("2030-01-01", tz="UTC"))))
    test = np.arange(z.pos[date(2025, 9, 1)], z.pos[date(2025, 9, 30)])
    err = np.abs(a1.predict_lear(z, lear, test) - z.m[test])
    # AIC with noise variance = var(y) shrinks on purpose, so not exact: within 10% of the price spread
    assert err.mean() < 0.1 * z.m[test].std() and np.isfinite(err).all()


def test_lasso_drops_near_duplicate_columns_and_the_fallback_agrees():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 6))
    X[:, 3] = X[:, 0] * (1 + 1e-15)  # the hourly-era case: a slot's lag equals its hour's mean up to rounding
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.1, 300)
    assert list(a1.distinct_columns(X)) == [0, 1, 2, 4, 5]
    coef, icpt, fb = a1.lasso_aic(X, y)
    assert not fb and coef[3] == 0 and abs(coef[0] - 2) < 0.1 and abs(coef[1] + 1) < 0.1
    c2, i2 = a1.aic_on_cd_path(X[:, [0, 1, 2, 4, 5]], y, np.var(y))
    np.testing.assert_allclose(c2[:2], coef[:2], atol=0.05)


def test_qra_quantiles_are_calibrated():
    rng = np.random.default_rng(3)
    f = rng.normal(80, 20, 2000)
    X = np.column_stack([f + rng.normal(0, 2, f.size), f + rng.normal(0, 2, f.size)])
    y = f + rng.normal(0, 10, f.size)
    beta = a1.fit_qra(X[:1000], y[:1000])
    q = beta[:, :1] + beta[:, 1:] @ X[1000:].T  # 21 x 1000
    hit = (y[1000:] <= q).mean(axis=1)
    assert np.abs(hit - G21).max() < 0.05


@pytest.fixture(scope="module")
def small_run():
    prices = make_prices(date(2025, 7, 1), date(2025, 11, 5), structured())
    days = scoring.days_between(date(2025, 10, 20), date(2025, 10, 30))  # contains the 25-h day 2025-10-26
    fc, points, skipped, fallbacks = a1.run_zone("DE-LU", prices, set(), days, **SMALL)
    assert fallbacks == 0
    return prices, days, fc, points, skipped


def test_forecast_contract_on_small_run(small_run):
    prices, days, fc, points, skipped = small_run
    assert skipped == [] and a1.checks(fc, days, zones=1) == []
    assert (fc.groupby("delivery_date").size()[date(2025, 10, 26)]) == 100
    assert {"lear_28", "lear_56"} <= set(points.columns)


def test_a1_beats_a_naive_on_learnable_prices(small_run):
    prices, days, fc, _, _ = small_run
    from eu_power_desk import a0
    base, _ = a0.run(prices, days, models={"A0_EPF": a0.MODELS["A0_EPF"]})
    actual = prices[prices["delivery_date"].isin(days)]
    s = scoring.evaluate(pd.concat([base, fc]), actual, days, references=["A0_EPF"])["summary"].set_index("model")
    assert s.loc["A1", "crps"] < s.loc["A0_EPF", "crps"]


def test_no_look_ahead_poison():
    # Garbage in every price not yet public at 11:30 on D-1 must not change A1's forecast for D.
    prices = make_prices(date(2025, 7, 1), date(2025, 11, 5), structured(seed=5))
    d = date(2025, 10, 24)
    days = scoring.days_between(date(2025, 10, 21), date(2025, 10, 28))
    clean, *_ = a1.run_zone("DE-LU", prices, set(), days, **SMALL)
    poisoned = prices.copy()
    future = poisoned["available_ts"] >= decision_ts(d)
    assert poisoned.loc[future, "delivery_date"].min() == d
    poisoned.loc[future, "price_eur_mwh"] = 1e6
    dirty, *_ = a1.run_zone("DE-LU", poisoned, set(), days, **SMALL)
    pick = lambda f: f[f["delivery_date"] == d].reset_index(drop=True)  # noqa: E731
    pd.testing.assert_frame_equal(pick(clean), pick(dirty))
    later = lambda f: f.loc[f["delivery_date"] == d + timedelta(days=2), QCOLS].to_numpy()  # noqa: E731
    assert not np.allclose(later(clean), later(dirty))  # positive control: later days do see the garbage


def test_a1_refuses_the_test_window():
    prices = make_prices(date(2026, 1, 1), date(2026, 3, 5), structured())
    with pytest.raises(RuntimeError, match="pre-registration"):
        a1.run(prices, [date(2026, 3, 2)], workers=1, **SMALL)
