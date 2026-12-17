"""A1_WX and A2_WX on synthetic data: prices driven by a wind signal that past prices do not reveal."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a1, a2, features, scoring, weather
from eu_power_desk.common import UTC, berlin_ts
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import QCOLS
from test_a0 import make_prices
from test_features import make_load

FIRST, LAST = date(2025, 7, 1), date(2025, 11, 5)
ALL = scoring.days_between(FIRST, LAST)
DAYS = scoring.days_between(date(2025, 10, 25), date(2025, 10, 31))  # one LEAR week, with the 25-h day 2025-10-26
NO_WX = date(2025, 9, 10)  # a training day whose run was late
SMALL = {"windows": (28, 56), "qra_window": 14, "workers": 1}
FAST = {**a2.PARAMS, "n_estimators": 60, "min_child_samples": 20}


def wind(seed=0):
    rng = np.random.default_rng(seed)
    return {d: float(v) for d, v in zip(ALL, rng.uniform(2, 14, len(ALL)))}  # independent from day to day


def prices_from(w, seed=1):
    rng = np.random.default_rng(seed)
    return make_prices(FIRST, LAST, lambda d, t: 120 - 6 * w[d] + rng.normal(0, 2))


def wx_table(w):
    """DA-stage weather rows: ws100 = the day's wind, constant temperature, a sunlit midday, public 07:34 UTC on D-1."""
    frames = []
    for d in ALL:
        ev = target_index(d)
        hour = np.asarray(ev.tz_convert("Europe/Berlin").hour)
        late = berlin_ts(d - timedelta(days=1), 12) if d == NO_WX else None
        pub = late or (pd.Timestamp(d, tz=UTC) - pd.Timedelta(days=1) + pd.Timedelta("7h34min"))
        f = pd.DataFrame({c: 0.0 for c in weather.FEATURES}, index=range(len(ev)))
        f = f.assign(ws100=w[d], ws100_cube=w[d] ** 3, ws10=0.6 * w[d], t2m=10.0, ws100_pc1=w[d],
                     ssrd_flux=np.where((hour >= 9) & (hour < 17), 200.0, 0.0))
        frames.append(f.assign(stage="DA", zone="DE-LU", event_ts=ev, available_ts=pd.Timestamp(pub)))
    return pd.concat(frames, ignore_index=True)


def panel_of(prices, w):
    base = features.build(prices, make_load(FIRST, LAST), ALL, stages=("DA",))
    return features.add_weather(base, wx_table(w))


@pytest.fixture(scope="module")
def data():
    w = wind()
    prices = prices_from(w)
    return w, prices, panel_of(prices, w)


def loss(fc, prices, model):
    actual = prices[prices["delivery_date"].isin(DAYS)]
    s = scoring.evaluate(fc, actual, DAYS, references=[model])["summary"].set_index("model")
    return s.loc[model, "crps"]


def contract(fc, panel):
    assert a1.checks(fc, DAYS, zones=1) == []
    run = panel.drop_duplicates("delivery_date").set_index("delivery_date")["avail_nwp"]
    assert (fc["inputs_available_max"] >= fc["delivery_date"].map(run)).all()  # the weather run is counted as an input
    assert (fc["inputs_available_max"] < fc["issued_ts"]).all()


def test_a1_with_weather_uses_the_wind(data):
    w, prices, panel = data
    plain, *_ = a1.run(prices, DAYS, **SMALL)
    wx, _, skipped, _ = a1.run(prices, DAYS, weather=panel, **SMALL)
    assert set(plain["model"]) == {"A1"} and set(wx["model"]) == {"A1_WX"} and skipped == []
    contract(wx, panel)
    assert loss(wx, prices, "A1_WX") < 0.6 * loss(plain, prices, "A1")


def test_a2_with_weather_uses_the_wind(data):
    w, prices, panel = data
    plain, _ = a2.run(panel, prices, DAYS, params=FAST, workers=1)
    wx, skipped = a2.run(panel, prices, DAYS, params=FAST, workers=1, with_weather=True)
    assert set(plain["model"]) == {"A2"} and set(wx["model"]) == {"A2_WX"} and skipped == []
    contract(wx, panel)
    assert loss(wx, prices, "A2_WX") < 0.6 * loss(plain, prices, "A2")


def test_a_day_without_weather_is_left_out_of_the_lear_fits(data):
    w, prices, panel = data
    z = a1.ZoneData(prices, set(), panel)
    P = np.array([z.pos[NO_WX - timedelta(days=1)], z.pos[NO_WX]])
    known = z.known(pd.Timestamp("2030-01-01", tz="UTC"))
    assert list(z.usable(P, known)) == [z.pos[NO_WX - timedelta(days=1)]]
    common, own, _ = z.inputs(P[:1])
    assert common.shape[1] == 24 * 4 + 8 * len(weather.VARS) and own.shape[2] == 4 + len(weather.VARS)
    assert np.allclose(common[0, 96::len(weather.VARS)], w[NO_WX - timedelta(days=1)])  # ws100 in all 8 blocks


def test_future_weather_never_changes_a_forecast(data):
    # Other weather for every day after D (not public at D's decision) must leave D's forecast untouched; D's own must not.
    w, prices, panel = data
    d = date(2025, 10, 27)
    later = {k: (v if k <= d else 99.0) for k, v in w.items()}
    same_day = {k: (v if k != d else 30.0) for k, v in w.items()}
    pick = lambda f: f[f["delivery_date"] == d].reset_index(drop=True)  # noqa: E731
    for run in (lambda p: a1.run(prices, DAYS, weather=p, **SMALL)[0],
                lambda p: a2.run(p, prices, DAYS, params=FAST, workers=1, with_weather=True)[0]):
        clean = pick(run(panel))
        pd.testing.assert_frame_equal(clean, pick(run(panel_of(prices, later))))
        assert not np.allclose(clean[QCOLS], pick(run(panel_of(prices, same_day)))[QCOLS])  # positive control


def test_weather_arms_refuse_leaky_weather(data):
    w, prices, panel = data
    leaky = panel.assign(avail_nwp=panel["decision_ts"].where(panel["avail_nwp"].notna(), panel["avail_nwp"]))
    with pytest.raises(features.LeakageError):
        a1.run(prices, DAYS, weather=leaky, **SMALL)
    with pytest.raises(features.LeakageError):
        a2.run(leaky, prices, DAYS, params=FAST, workers=1, with_weather=True)
    assert decision_ts(DAYS[0]) == panel.loc[panel["delivery_date"] == DAYS[0], "decision_ts"].iloc[0]


def test_training_holes_and_recent_windows_drop_the_right_labels(data):
    """--gap and --recent: a wild label inside the hole (or before the recent window) must not reach the model."""
    w, prices, _ = data
    hole = (date(2025, 9, 1), date(2025, 10, 10))
    wild = prices.assign(price_eur_mwh=prices["price_eur_mwh"].where(~prices["delivery_date"].between(
        hole[0], hole[1] - timedelta(days=8)), 2000.0))  # ends 8 days early, so no lag of a later row sees it
    run = lambda p, **kw: a2.run(panel_of(p, w), p, DAYS, params=FAST, workers=1, with_weather=True, **kw)[0]  # noqa: E731
    for kw in ({"hole": hole}, {"train_days": (DAYS[0] - hole[1]).days}):
        pd.testing.assert_frame_equal(run(prices, **kw), run(wild, **kw))
    assert not np.allclose(run(prices)[QCOLS], run(wild)[QCOLS])  # positive control: the full window does see it


def test_gap_mirrors_the_locked_test_window():
    assert (a2.GAP[1] - a2.GAP[0]) == (scoring.TEST[1] - scoring.TEST[0])
    assert a2.GAP[1] == scoring.VALIDATION[0] - timedelta(days=1)
    assert scoring.WARMUP[1] == a2.GAP[1] and scoring.WARMUP[0] > features.FIRST_DAY


def fcr_panel(prices, w, morning):
    """FCR-stage panel of the 12z D-2 runs (wind w, public the evening before); morning: the wind of the 00z D-1 runs."""
    base = features.build(prices, make_load(FIRST, LAST), ALL, stages=("FCR",))
    night = wx_table(w).assign(stage="FCR", available_ts=lambda f: f["available_ts"] - pd.Timedelta(hours=11))
    return features.add_weather(base, pd.concat([night, wx_table(morning)], ignore_index=True))


def test_fcr_stage_forecast_is_issued_at_0730_without_the_0z_run(data):
    """A2_WX_FCR: decision 07:30, the 12z D-2 run; the 00z D-1 run must not be used."""
    w, prices, _ = data
    kw = dict(params=FAST, workers=1, with_weather=True, stage="FCR", name="A2_WX_FCR")
    fc, skipped = a2.run(fcr_panel(prices, w, w), prices, DAYS, **kw)
    assert skipped == [] and set(fc["model"]) == {"A2_WX_FCR"}
    assert (fc["issued_ts"] == fc["delivery_date"].map(lambda d: decision_ts(d, "FCR"))).all()
    assert (fc["inputs_available_max"] < fc["issued_ts"]).all()
    other = a2.run(fcr_panel(prices, w, {k: 99.0 for k in w}), prices, DAYS, **kw)[0]
    pd.testing.assert_frame_equal(fc, other)
    with pytest.raises(ValueError, match="stages"):
        a2.run(fcr_panel(prices, w, w), prices, DAYS, params=FAST, workers=1, with_weather=True)
