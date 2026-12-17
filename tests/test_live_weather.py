"""The morning weather forecast on small synthetic data, no network: run handling, monthly model, test-window lock,
calibration, stamping, its own decision log. Downloads, stamps and Telegram are faked; every path is in tmp_path."""

import json
import logging
import shutil
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import a2, a3, a4, daily, features, live_weather as lw, recal, scoring, stamp, weather
from eu_power_desk.common import berlin_ts
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import G21, QCOLS
from test_a0 import make_prices, noisy
from test_a3 import WindChronos
from test_features import make_load
from test_weather import MASK, write_run

LOG = logging.getLogger("test_live_weather")
ZONES = {"DE-LU": "x", "NL": "y"}  # the zones of the synthetic grid mask
D = date(2026, 12, 4)  # live delivery day; 12-01 .. 12-03 are its live training days
PANEL_DAYS = scoring.days_between(date(2025, 9, 20), date(2025, 10, 20))  # train and validation
HISTORY = scoring.days_between(date(2025, 10, 21), date(2025, 11, 20))  # validation forecasts the calibration learns from
FAST = {**a2.PARAMS, "n_estimators": 15, "min_child_samples": 20}


def morning(h, m, d=D):
    return berlin_ts(d - timedelta(days=1), h, m)


def prices_for(first, last, seed):
    return pd.concat([make_prices(first, last, noisy(seed + i), zone=z) for i, z in enumerate(ZONES)], ignore_index=True)


def live_run(root, d, hour="07:41", **kw):
    """The 00z run of d-1 on disk, published 07:34 UTC and fetched at `hour` UTC that morning."""
    return write_run(root, d, "DA", seed=d.toordinal() % 1000, ingested=f"{d - timedelta(days=1)} {hour}", **kw)


def raw_rows(days, prices, width=5.0):
    """Raw A2_WX rows around the actual price with a band that is too narrow."""
    frames = []
    for (z, d), p in prices[prices["delivery_date"].isin(days)].groupby(["zone", "delivery_date"]):
        mid = p.set_index("event_ts")["price_eur_mwh"].reindex(target_index(d)).to_numpy() + 10
        q = pd.DataFrame(mid[:, None] + width * (G21 - 0.5), columns=QCOLS)
        frames.append(pd.concat([pd.DataFrame({
            "model": "A2_WX", "zone": z, "delivery_date": d, "event_ts": target_index(d), "issued_ts": decision_ts(d),
            "inputs_available_max": decision_ts(d) - pd.Timedelta(hours=2)}), q], axis=1))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Data folder with runs, stored PCA, weather panel (plus a poisoned test-window row set), prices, a December model."""
    root = tmp_path_factory.mktemp("desk")
    (root / "zones").mkdir()
    MASK.to_parquet(root / "zones" / "grid_mask.parquet")
    for d in PANEL_DAYS:
        write_run(root, d, "DA", seed=d.toordinal() % 1000)
    table = weather.build(root)["table"]
    prices = pd.concat([prices_for(date(2025, 9, 10), HISTORY[-1], 1),
                        prices_for(date(2026, 10, 20), D - timedelta(days=1), 5)], ignore_index=True)
    panel = features.add_weather(features.build(prices[prices["delivery_date"] <= HISTORY[-1]],
                                                make_load(PANEL_DAYS[0], PANEL_DAYS[-1]), PANEL_DAYS, stages=("DA",)), table)
    locked = panel[panel["delivery_date"] == PANEL_DAYS[-1]].assign(split="test", delivery_date=date(2026, 3, 5), y=1e6)
    pd.concat([panel, locked]).to_parquet(root / "panel_weather.parquet")
    prices.to_parquet(root / "da_price.parquet")
    for d in scoring.days_between(lw.LIVE_FROM, D - timedelta(days=1)):
        live_run(root, d)
    (root / "live").mkdir()
    raw_rows(HISTORY, prices).assign(origin="validation").to_parquet(root / "live" / "wx_history_seed.parquet")
    with pytest.MonkeyPatch.context() as m:
        point_at(root, m)
        lw.fit_month(D, daily.asof_prices(decision_ts(D)), LOG)
    return root


def point_at(root, m):
    m.setattr(daily, "LIVE", root / "live")
    m.setattr(daily, "BACKFILL_PRICES", root / "da_price.parquet")
    m.setattr(daily, "FCR_DE", root / "none.parquet")
    m.setattr(daily.entsoe, "ZONES", ZONES)
    m.setattr(features, "PANEL_WEATHER", root / "panel_weather.parquet")
    m.setattr(lw, "DATA", root)
    m.setattr(lw, "MODELS", root / "models" / "a2_wx")
    m.setattr(lw, "VALIDATION_FC", root / "a2_weather_validation.parquet")
    m.setattr(lw, "PARAMS", FAST)
    m.setattr(lw, "WORKERS", 1)


APPLY = recal.apply


@pytest.fixture
def desk(base, tmp_path, monkeypatch):
    """A private copy of `base`, the clock at 09:40 on D-1, D's run not downloaded yet but complete in the 'bucket'."""
    root = tmp_path / "data"
    shutil.copytree(base, root)
    point_at(root, monkeypatch)
    s = SimpleNamespace(root=root, now=morning(9, 40), bucket=True, fetched=[], stamps=0, tokens=True)
    for module in (daily, lw):
        monkeypatch.setattr(module, "now_utc", lambda: s.now)

    def fetch(delivery, stage, log):
        s.fetched.append((delivery, stage))
        if not s.bucket:
            return "4 of 20 files not in the bucket"
        live_run(root, delivery, f"{s.now:%H:%M}")
        return ""

    def fake_stamp(path, log=None):
        s.stamps += 1
        return {"sha256": stamp.sha256_file(path), "first_gen_time": s.now + timedelta(seconds=5) if s.tokens else None,
                "tsa_ok": ["digicert"] if s.tokens else [], "tsa_failed": {} if s.tokens else {"digicert": "HTTP 500"},
                "ots_calendars": 4}

    monkeypatch.setattr(lw, "fetch", fetch)
    monkeypatch.setattr(daily.stamp, "stamp", fake_stamp)
    return s


def wx_log():
    return daily.read_log("decision_log_wx.csv")


def issued_rows(n=-1):
    return daily.read_forecast(daily.LIVE / wx_log()["file"].iloc[n])


# ---------------------------------------------------------------- the normal morning

def test_forecast_is_issued_once_with_both_models_and_its_own_log(desk):
    assert daily.forecast_wx_job(D, LOG) == []
    dl = wx_log()
    r = dl.iloc[0]
    assert len(dl) == 1 and r["on_time"] == True and r["zones_complete"] == 2  # noqa: E712
    assert r["models"] == "A2_WX+A2_WX_CAL" and r["file"].startswith(f"forecasts/{D}/forecast_wx_{D}_")
    assert r["run_id"] == "20261203_00z" and r["refit_day"] == str(D)
    assert r["pca_id"] == pd.read_parquet(desk.root / "weather" / "pca.parquet")["pca_id"].iloc[0]
    assert not (daily.LIVE / "decision_log.csv").exists()  # the main record is untouched
    fc = issued_rows()
    assert fc.groupby(["model", "zone"]).size().tolist() == [96] * 4 and set(fc["delivery_date"]) == {D}
    assert (fc["inputs_available_max"] < fc["issued_ts"]).all() and (fc["issued_ts"] == decision_ts(D)).all()

    desk.now = morning(9, 50)  # the next timer run finds it and does nothing
    assert daily.forecast_wx_job(D, LOG) == [] and desk.stamps == 1 and desk.fetched == [(D, "DA")]


def test_availability_is_the_later_of_publication_and_fetch(desk):
    desk.now = morning(10, 20)
    daily.forecast_wx_job(D, LOG)
    raw = issued_rows().query("model == 'A2_WX'")
    assert (raw["inputs_available_max"] == pd.Timestamp(morning(10, 20))).all()  # published 08:34 Berlin, here at 10:20
    r = wx_log().iloc[0]
    assert pd.Timestamp(r["run_published_ts"]) == pd.Timestamp("2026-12-03 07:34", tz="UTC")
    assert pd.Timestamp(r["run_fetched_ts"]) == pd.Timestamp(morning(10, 20))


def test_a_run_fetched_after_the_decision_is_refused(desk):
    live_run(desk.root, D, "10:30")  # 11:30 Berlin, not strictly before
    run = weather.run_info(desk.root, D, "DA")
    meta, _ = lw.month_model(D, daily.asof_prices(decision_ts(D)), LOG)
    with pytest.raises(RuntimeError, match="not here before the decision"):
        lw.forecast(D, run, meta, daily.asof_prices(decision_ts(D)))


def test_live_path_gives_the_forecast_of_the_backtest(desk):
    """Saved, reloaded and applied models = a2.run on the same panel with D as a refit day."""
    daily.forecast_wx_job(D, LOG)
    live = issued_rows().query("model == 'A2_WX'").sort_values(["zone", "event_ts"], ignore_index=True)
    prices = daily.asof_prices(decision_ts(D))
    panel, _ = lw.training_panel(prices, D)
    back, skipped = a2.run(panel, prices, [D], params=FAST, workers=1, with_weather=True)
    back = back.sort_values(["zone", "event_ts"], ignore_index=True)
    assert skipped == [] and (live["event_ts"] == back["event_ts"]).all()
    assert np.allclose(live[QCOLS], back[QCOLS], atol=1e-4)


def test_prices_seen_after_the_decision_change_nothing(desk):
    """Yesterday's prices revised, and D's published, from 11:30 on: same forecast, and no alert about missing prices."""
    daily.forecast_wx_job(D, LOG)
    clean = issued_rows()
    (daily.LIVE / "decision_log_wx.csv").unlink()
    late = prices_for(D - timedelta(days=1), D, 9).assign(price_eur_mwh=1e6, available_ts=decision_ts(D))
    late.to_parquet(daily.LIVE / "price.parquet")
    assert daily.forecast_wx_job(D, LOG) == []
    pd.testing.assert_frame_equal(clean, issued_rows())


def test_missing_prices_of_yesterday_are_reported(desk):
    p = daily.BACKFILL_PRICES
    df = pd.read_parquet(p)
    df[(df["zone"] != "NL") | (df["delivery_date"] != D - timedelta(days=1))].to_parquet(p)
    assert daily.forecast_wx_job(D, LOG) == ["forecast-wx 2026-12-04: issued without the prices of 2026-12-03 for NL"]
    assert wx_log()["on_time"].tolist() == [True]


# ---------------------------------------------------------------- run late, partial, missing

def test_no_forecast_without_a_complete_run_and_no_alert_before_eleven(desk):
    desk.bucket = False
    assert daily.forecast_wx_job(D, LOG) == [] and wx_log().empty and desk.stamps == 0
    desk.now = morning(11, 0)
    alerts = daily.forecast_wx_job(D, LOG)
    assert len(alerts) == 1 and "00z run of 2026-12-03 is not complete (4 of 20 files not in the bucket)" in alerts[0]
    desk.now = morning(11, 10)
    assert daily.forecast_wx_job(D, LOG) == []  # the same problem is not reported twice
    desk.bucket, desk.now = True, morning(11, 12)
    daily.forecast_wx_job(D, LOG)
    assert wx_log()["on_time"].tolist() == [True]


def test_a_partial_download_is_not_used_and_is_fetched_again(desk, monkeypatch):
    def half(delivery, stage, log):
        desk.fetched.append((delivery, stage))
        live_run(desk.root, delivery)
        for p in weather.run_paths(desk.root, delivery - timedelta(days=1), 0):
            df = pd.read_parquet(p)
            df[df["step"] != 39].to_parquet(p)
        return "step 39: index missing"

    whole = lw.fetch
    monkeypatch.setattr(lw, "fetch", half)
    assert daily.forecast_wx_job(D, LOG) == [] and wx_log().empty
    assert not weather.run_info(desk.root, D, "DA")["complete"]
    monkeypatch.setattr(lw, "fetch", whole)
    daily.forecast_wx_job(D, LOG)
    assert len(wx_log()) == 1 and desk.fetched == [(D, "DA")] * 2


def test_the_12z_run_never_replaces_the_00z_run(desk):
    desk.bucket = False
    write_run(desk.root, D, "FCR", ingested="2026-12-03 06:00")
    daily.forecast_wx_job(D, LOG)
    assert wx_log().empty


def test_a_bucket_that_is_down_is_a_run_that_is_not_there_yet(desk, monkeypatch):
    def down(*a):
        raise RuntimeError("gcs: gave up after 4 tries")
    monkeypatch.setattr(lw, "fetch", down)
    assert daily.forecast_wx_job(D, LOG) == []
    desk.now = morning(11, 0)
    assert "gave up after 4 tries" in daily.forecast_wx_job(D, LOG)[0]


def test_implausible_weather_is_not_used(desk, monkeypatch):
    real = weather.stored_slots
    monkeypatch.setattr(weather, "stored_slots", lambda *a: (lambda t, i: (t.assign(t2m=300.0), i))(*real(*a)))
    alerts = daily.forecast_wx_job(D, LOG)
    assert "FAILED (RuntimeError: weather of the 2026-12-03 run is missing or implausible: ['t2m']" in alerts[0]
    assert wx_log().empty


def test_after_the_decision_nothing_happens(desk):
    desk.now = morning(11, 30)
    assert daily.forecast_wx_job(D, LOG) == [] and desk.fetched == [] and wx_log().empty


# ---------------------------------------------------------------- monthly model and the locked test window

def test_no_test_window_label_can_enter_a_fit(desk, monkeypatch):
    seen = []
    fit_zone = lw._fit_zone
    monkeypatch.setattr(lw, "_fit_zone", lambda job: seen.append(job[1]) or fit_zone(job))
    lw.fit_month(D, daily.asof_prices(decision_ts(D)), LOG)  # the panel file holds a test-window day with y = 1e6
    train = pd.concat(seen)
    assert not train["delivery_date"].between(*scoring.TEST).any() and train["y"].max() < 1e6
    assert train["delivery_date"].max() == D - timedelta(days=1) and lw.LIVE_FROM in set(train["delivery_date"])

    leaky = pd.read_parquet(desk.root / "panel_weather.parquet")
    price = prices_for(date(2026, 3, 5), date(2026, 3, 5), 3)  # makes the planted day a label like any other
    for name, module, broken in (("load", features, lambda *a, **k: leaky), ("training_panel", lw, lambda *a: (leaky, "x"))):
        with monkeypatch.context() as m:  # caught when loaded, and again right before the fit
            m.setattr(module, name, broken)
            with pytest.raises(RuntimeError, match="rows from the locked test window"):
                lw.fit_month(D, pd.concat([daily.asof_prices(decision_ts(D)), price]), LOG)


@pytest.mark.parametrize("day, refused", [(scoring.VALIDATION[1], False), (scoring.TEST[0], True), (scoring.TEST[1], True),
                                          (lw.LIVE_FROM, False)])
def test_the_lock_covers_exactly_the_test_window(day, refused, unlocked_test_window):
    rows = pd.DataFrame({"delivery_date": [day]})  # even with a confirmed pre-registration stamp
    if refused:
        with pytest.raises(RuntimeError, match="locked test window"):
            lw.refuse_test_days(rows, "x")
    else:
        lw.refuse_test_days(rows, "x")


def test_labels_public_only_after_the_decision_are_not_trained_on(desk):
    prices = daily.asof_prices(decision_ts(D))
    last = D - timedelta(days=1)
    late = prices.assign(available_ts=prices["available_ts"].where(prices["delivery_date"] != last, decision_ts(D)))
    meta = lw.fit_month(D, late, LOG)
    assert meta["zones"]["NL"]["last_day"] == str(last - timedelta(days=1))
    assert pd.Timestamp(meta["zones"]["NL"]["label_available_max"]) < decision_ts(D)


def test_one_refit_on_the_first_live_day_and_one_per_month(desk, monkeypatch):
    calls = []
    monkeypatch.setattr(lw, "fit_month", lambda d, *a: calls.append(d) or {"refit_day": str(d)})
    for d in (D, D + timedelta(days=1), date(2026, 12, 31)):
        assert lw.month_model(d, None, LOG)[0]["refit_day"] == str(D)  # fitted for D in `base`
    assert calls == []
    assert lw.month_model(date(2027, 1, 1), None, LOG) == ({"refit_day": "2027-01-01"}, []) and calls == [date(2027, 1, 1)]
    assert lw.month_model(D - timedelta(days=1), None, LOG)[0]["refit_day"] == str(D - timedelta(days=1))  # none before D


def test_without_time_or_a_working_fit_an_older_model_serves_with_an_alert(desk, monkeypatch):
    jan = date(2027, 1, 2)
    meta, alerts = lw.month_model(jan, None, LOG, time_left=pd.Timedelta(minutes=11))
    assert meta["refit_day"] == str(D) and "too close to the decision to fit one; using the one of 2026-12-04" in alerts[0]

    def broken(*a):
        raise OSError("disk full")
    monkeypatch.setattr(lw, "fit_month", broken)
    meta, alerts = lw.month_model(jan, None, LOG)
    assert meta["refit_day"] == str(D) and "the fit failed (OSError: disk full); using the one of" in alerts[0]
    shutil.rmtree(lw.MODELS)
    assert lw.month_model(jan, None, LOG) == (None, ["fit-wx 2027-01-02: no A2_WX model for this month, the fit failed "
                                                     "(OSError: disk full); and there is no older one"])


def test_a_missing_model_is_fitted_by_the_forecast_job_or_reported(desk):
    shutil.rmtree(lw.MODELS)
    desk.now = morning(11, 20)
    alerts = daily.forecast_wx_job(D, LOG)
    assert len(alerts) == 1 and "too close to the decision" in alerts[0] and wx_log().empty
    desk.now = morning(9, 40)
    assert daily.forecast_wx_job(D, LOG) == [] and wx_log()["on_time"].tolist() == [True]
    assert (lw.MODELS / str(D) / "meta.json").exists()


def test_a_model_folder_without_meta_is_not_a_model(desk):
    (lw.MODELS / str(D) / "meta.json").unlink()  # as after a fit that was killed
    pca_id = pd.read_parquet(desk.root / "weather" / "pca.parquet")["pca_id"].iloc[0]
    assert lw.find_model(D, pca_id) is None


def test_another_pca_retires_the_model_and_needs_a_rebuilt_panel(desk):
    p = desk.root / "weather" / "pca.parquet"
    pca = pd.read_parquet(p)
    pca.assign(load1=-pca["load1"], pca_id="other").to_parquet(p)
    alerts = daily.forecast_wx_job(D, LOG)
    assert "panel_weather.parquet does not match the stored PCA other" in alerts[0] and wx_log().empty


def test_a_live_job_never_refits_the_pca_or_rebuilds_the_tables(desk):
    before = {p: p.read_bytes() for p in (desk.root / "weather").iterdir()}
    daily.fit_wx_job(D, LOG)
    daily.forecast_wx_job(D, LOG)
    assert {p: p.read_bytes() for p in (desk.root / "weather").iterdir()} == before


def test_fit_job_fetches_the_missing_runs_first_and_names_those_it_cannot_get(desk):
    alerts = daily.fit_wx_job(D, LOG)
    assert desk.fetched == [(d, "FCR") for d in scoring.days_between(lw.LIVE_FROM, D - timedelta(days=1))]
    assert len(alerts) == 3 and all(a.startswith("fit-wx: run missing, 2026-") for a in alerts)  # the fake writes 00z only
    assert daily.fit_wx_job(D, LOG) == []


# ---------------------------------------------------------------- calibration history

def test_calibration_gets_the_past_raw_forecasts_and_only_public_prices(desk, monkeypatch):
    got = {}

    def spy(fc, actual, days):
        got.update(fc=fc, actual=actual, days=days)
        return APPLY(fc, actual, days)
    monkeypatch.setattr(recal, "apply", spy)
    daily.forecast_wx_job(D, LOG)
    assert got["days"] == [D] and set(got["fc"]["delivery_date"]) == {*HISTORY, D} and set(got["fc"]["model"]) == {"A2_WX"}
    assert (got["actual"]["available_ts"] < decision_ts(D)).all() and D not in set(got["actual"]["delivery_date"])
    assert set(daily.wx_history(D + timedelta(days=1))["delivery_date"]) == {*HISTORY, D}  # tomorrow learns from today
    assert set(daily.wx_history(D)["delivery_date"]) == set(HISTORY)


@pytest.mark.parametrize("broken, message", [
    (lambda fc, a, days: 1 / 0, "ZeroDivisionError"),
    (lambda fc, a, days: APPLY(fc, a, days).assign(inputs_available_max=decision_ts(D)), "LeakageError"),
    (lambda fc, a, days: APPLY(fc, a, days).assign(q50=np.nan), "quantiles contain NaN")])
def test_a_failed_calibration_costs_only_the_calibrated_model(desk, monkeypatch, broken, message):
    monkeypatch.setattr(recal, "apply", broken)
    alerts = daily.forecast_wx_job(D, LOG)
    assert len(alerts) == 1 and "A2_WX_CAL failed" in alerts[0] and message in alerts[0]
    r = wx_log().iloc[0]
    assert r["on_time"] == True and r["models"] == "A2_WX" and r["zones_complete"] == 2  # noqa: E712 (not retried)


def shorten_history(zones, days):
    """Keep only the last `days` history days of some zones."""
    p = daily.LIVE / "wx_history_seed.parquet"
    df = pd.read_parquet(p)
    df[~df["zone"].isin(zones) | (df["delivery_date"] > HISTORY[-1] - timedelta(days=days))].to_parquet(p)


def test_calibrated_rows_are_recal_apply_on_the_history(desk):
    """The history sits before the locked window: its days count however old they are."""
    daily.forecast_wx_job(D, LOG)
    fc = issued_rows()
    raw, cal = (fc[fc["model"] == m].reset_index(drop=True) for m in ("A2_WX", "A2_WX_CAL"))
    want = APPLY(pd.concat([daily.wx_history(D), raw]), daily.asof_prices(decision_ts(D)), [D])
    assert np.allclose(cal[QCOLS], want[QCOLS], atol=2e-4) and not np.allclose(cal[QCOLS], raw[QCOLS])


def test_too_little_history_gives_the_raw_model_and_an_alert(desk):
    shorten_history(["NL"], recal.MIN_DAYS - 1)
    assert daily.forecast_wx_job(D, LOG) == ["forecast-wx 2026-12-04: A2_WX_CAL for only 1/2 zones"]
    assert issued_rows().groupby("model")["zone"].nunique().to_dict() == {"A2_WX": 2, "A2_WX_CAL": 1}
    (daily.LIVE / "decision_log_wx.csv").unlink()
    shorten_history(list(ZONES), recal.MIN_DAYS - 1)
    alerts = daily.forecast_wx_job(D, LOG)
    assert len(alerts) == 1 and "no calibrated forecast: 20 past days in the history); raw model only" in alerts[0]
    assert wx_log()["models"].tolist() == ["A2_WX"] and wx_log()["on_time"].tolist() == [True]


def test_seed_is_marked_backfilled_and_stays_out_of_the_decision_log(desk):
    seed = daily.LIVE / "wx_history_seed.parquet"
    seed.unlink()
    raw_rows(HISTORY, daily.asof_prices()).to_parquet(lw.VALIDATION_FC)
    for d in scoring.days_between(lw.LIVE_FROM, D - timedelta(days=1)):
        write_run(desk.root, d, "FCR", ingested="2026-12-03 06:00")
    n = len(HISTORY) + 3
    assert daily.seed_wx_job(D, LOG) == [f"seed-wx: {z} has {n} history days, the calibration uses 91" for z in ZONES]
    s = pd.read_parquet(seed)
    by = s.groupby("origin")["delivery_date"].agg(lambda x: sorted(set(x)))
    assert by["validation"] == HISTORY and by["backfill"] == scoring.days_between(lw.LIVE_FROM, D - timedelta(days=1))
    back = s[s["origin"] == "backfill"]
    assert (back["inputs_available_max"] < back["issued_ts"]).all() and set(back["model"]) == {"A2_WX"}
    assert not s["delivery_date"].between(*scoring.TEST).any() and wx_log().empty
    changed = seed.stat().st_mtime_ns
    assert daily.seed_wx_job(D, LOG) == [] and seed.stat().st_mtime_ns == changed  # only once


# ---------------------------------------------------------------- stamps, scores, heartbeat

def test_no_token_means_not_on_time_and_another_attempt(desk):
    desk.tokens = False
    alerts = daily.forecast_wx_job(D, LOG)
    assert len(alerts) == 1 and "forecast-wx 2026-12-04: MISSED, no verified token" in alerts[0]
    desk.now, desk.tokens = morning(9, 50), True
    assert daily.forecast_wx_job(D, LOG) == []
    assert wx_log()["on_time"].tolist() == [False, True] and desk.fetched == [(D, "DA")]  # the run is not fetched twice


def test_both_logs_are_scored_into_one_file_and_the_heartbeat_has_one_more_line(desk, monkeypatch):
    monkeypatch.setattr(daily, "chronos_pipeline", lambda: 1 / 0)
    daily.forecast_job(D, LOG, fetch=False)
    daily.forecast_wx_job(D, LOG)
    prices_for(D, D, 11).assign(available_ts=pd.Timestamp(morning(13, 17))).to_parquet(daily.LIVE / "price.parquet")
    desk.now = morning(15, 32)
    alerts, beat = daily.score_job(LOG, upgrade=False)
    sc = pd.read_csv(daily.LIVE / "scores.csv")
    assert alerts == [] and sc["file"].nunique() == 2 and len(sc) == sc.groupby(["model", "zone"]).ngroups
    lines = beat.splitlines()
    main = next(x for x in lines if x.startswith("CRPS"))
    assert "A0_EPF" in main and "A2_WX" not in main
    wx = lines[-1]
    assert wx.startswith("weather forecasts since 2026-12-04: 1/1 on time; 2026-12-04: margin 110 min, 2/10 zones; "
                         "CRPS 2026-12-04")
    assert "A2_WX " in wx and "A2_WX_CAL " in wx


def test_a_missing_or_broken_weather_forecast_never_stops_the_heartbeat(desk, monkeypatch):
    monkeypatch.setattr(daily, "chronos_pipeline", lambda: 1 / 0)
    daily.forecast_job(D, LOG, fetch=False)
    desk.now = morning(15, 32)
    alerts, beat = daily.score_job(LOG, upgrade=False)
    assert alerts == [] and "weather" not in beat and "1/1 on time" in beat  # before its first day: no line

    desk.now = morning(9, 40)
    daily.forecast_wx_job(D, LOG)
    path = daily.LIVE / wx_log()["file"].iloc[0]
    path.write_text(path.read_text() + "x")  # changed after the stamp
    prices_for(D, D, 11).assign(available_ts=pd.Timestamp(morning(13, 17))).to_parquet(daily.LIVE / "price.parquet")
    desk.now = morning(15, 32)
    alerts, beat = daily.score_job(LOG, upgrade=False)
    assert len(alerts) == 1 and "weather forecast not scored" in alerts[0] and "1/1 on time" in beat
    assert set(pd.read_csv(daily.LIVE / "scores.csv")["model"]) == {"A0", "A0_EPF"}


# ---------------------------------------------------------------- A4_WX, the Chronos-3 forecast (job forecast-c3)

@pytest.fixture
def c3(desk, monkeypatch):
    """desk with a fake Chronos-3; D's run already fetched by forecast-wx. Yields the calls the model got."""
    desk.pipe = WindChronos()
    monkeypatch.setattr(a4, "load_pipeline", lambda: desk.pipe)
    live_run(desk.root, D)
    return desk


def c3_rows():
    return daily.read_forecast(daily.LIVE / daily.read_log(daily.C3_LOG)["file"].iloc[-1])


def test_c3_has_its_own_file_stamp_and_log_and_is_issued_once(c3):
    assert daily.forecast_c3_job(D, LOG) == []
    r = daily.read_log("decision_log_c3.csv").iloc[0]
    assert r["models"] == "A4_WX" and r["on_time"] == True and r["zones_complete"] == 2  # noqa: E712
    assert r["file"].startswith(f"forecasts/{D}/forecast_c3_{D}_") and r["run_id"] == "20261203_00z"
    assert wx_log().empty and not (daily.LIVE / "decision_log.csv").exists()
    fc = c3_rows()
    assert fc.groupby(["model", "zone"]).size().tolist() == [96] * 2 and (fc["issued_ts"] == decision_ts(D)).all()
    assert (fc["inputs_available_max"] == pd.Timestamp("2026-12-03 07:41", tz="UTC")).all()  # the run, when it was here
    c3.now = morning(9, 53)
    assert daily.forecast_c3_job(D, LOG) == [] and c3.stamps == 1
    c3.now = morning(11, 30)
    assert daily.forecast_c3_job(D + timedelta(days=0), LOG) == [] and c3.stamps == 1


def test_c3_gets_the_inputs_of_the_backtest(c3):
    """Prices and, for every day of the context with a run, the weather its own decision had: as a3.run on a panel."""
    daily.forecast_c3_job(D, LOG)
    prices = daily.asof_prices(decision_ts(D))
    days = scoring.days_between(lw.LIVE_FROM, D)
    table, _ = weather.stored_slots(c3.root, [weather.run_info(c3.root, d, "DA") for d in days])
    panel = features.add_weather(features.build(prices[prices["delivery_date"] >= date(2026, 10, 20)], lw.NO_LOAD, days,
                                                stages=("DA",)), table)
    back = WindChronos()
    fc, _ = a3.run(prices[prices["delivery_date"] >= date(2026, 9, 1)], [D], back, "A4_WX", False, weather=panel)
    for live, want in zip(c3.pipe.calls, back.calls, strict=True):
        np.testing.assert_equal(live, want)
    past = c3.pipe.calls[0]["past_covariates"]["ws100"]
    assert np.isfinite(past[-3 * 96:]).all() and np.isnan(past[:-3 * 96]).all()  # runs on disk: 12-01 .. 12-03
    key = ["zone", "event_ts"]
    assert np.allclose(c3_rows().sort_values(key)[QCOLS], fc.sort_values(key)[QCOLS], atol=1e-4)


def test_c3_uses_the_12z_run_for_past_days_whose_00z_run_is_missing_but_not_for_tomorrow(c3):
    shutil.rmtree(weather.run_paths(c3.root, D - timedelta(days=2), 0)[0].parent)  # the 00z run behind 12-03
    write_run(c3.root, D - timedelta(days=1), "FCR", seed=5, ingested="2026-12-02 06:00")
    assert daily.forecast_c3_job(D, LOG) == []
    assert np.isfinite(c3.pipe.calls[0]["past_covariates"]["ws100"][-96:]).all()
    shutil.rmtree(weather.run_paths(c3.root, D - timedelta(days=1), 0)[0].parent)
    (daily.LIVE / daily.C3_LOG).unlink()
    c3.bucket = False
    write_run(c3.root, D, "FCR", seed=6, ingested="2026-12-03 06:00")
    assert daily.forecast_c3_job(D, LOG) == [] and c3.stamps == 1  # no run, no forecast; forecast-wx alerts


def test_c3_refuses_implausible_or_late_weather_and_says_so_once(c3, monkeypatch):
    live_run(c3.root, D, "10:30")  # fetched at 11:30 Berlin
    alerts = daily.forecast_c3_job(D, LOG)
    assert len(alerts) == 1 and "forecast-c3 2026-12-04: FAILED" in alerts[0] and "not here before" in alerts[0]
    assert daily.forecast_c3_job(D, LOG) == [] and c3.stamps == 0
    live_run(c3.root, D)
    monkeypatch.setitem(weather.RANGES, "t2m", (1000, 2000))
    assert "implausible: ['t2m']" in daily.forecast_c3_job(D, LOG)[0] and c3.stamps == 0


def test_c3_with_a_zone_without_prices_is_reported_and_prices_seen_late_change_nothing(c3):
    daily.forecast_c3_job(D, LOG)
    clean = c3_rows()
    (daily.LIVE / daily.C3_LOG).unlink()
    prices_for(D - timedelta(days=1), D, 9).assign(price_eur_mwh=1e6, available_ts=decision_ts(D)).to_parquet(
        daily.LIVE / "price.parquet")
    daily.forecast_c3_job(D, LOG)
    pd.testing.assert_frame_equal(clean, c3_rows())
    (daily.LIVE / daily.C3_LOG).unlink()
    df = pd.read_parquet(daily.BACKFILL_PRICES)
    df[(df["zone"] != "NL") | (df["delivery_date"] != D - timedelta(days=1))].to_parquet(daily.BACKFILL_PRICES)
    (daily.LIVE / "price.parquet").unlink()
    assert daily.forecast_c3_job(D, LOG) == [f"forecast-c3 {D}: 1/2 zones complete (1 model-zone forecasts skipped)"]


def test_c3_is_scored_and_has_its_own_heartbeat_line_even_if_the_other_forecast_is_broken(c3, monkeypatch):
    monkeypatch.setattr(daily, "chronos_pipeline", lambda: 1 / 0)
    daily.forecast_job(D, LOG, fetch=False)
    daily.forecast_wx_job(D, LOG)
    daily.forecast_c3_job(D, LOG)
    path = daily.LIVE / wx_log()["file"].iloc[0]
    path.write_text(path.read_text() + "x")  # changed after its stamp
    prices_for(D, D, 11).assign(available_ts=pd.Timestamp(morning(13, 17))).to_parquet(daily.LIVE / "price.parquet")
    c3.now = morning(15, 32)
    alerts, beat = daily.score_job(LOG, upgrade=False)
    assert len(alerts) == 1 and "weather forecast not scored" in alerts[0]
    assert beat.splitlines()[-1].startswith("Chronos-3 forecasts since 2026-12-04: 1/1 on time; 2026-12-04: margin 110 min, "
                                            "2/10 zones; CRPS 2026-12-04, mean of zones: A4_WX ")


def test_the_seed_alone_fills_the_calibration_window():
    assert lw.SEED_DAYS >= recal.WINDOW and len(scoring.days_between(*scoring.VALIDATION)) >= lw.SEED_DAYS


def test_meta_records_what_a_model_was_trained_on(desk):
    meta = json.loads((lw.MODELS / str(D) / "meta.json").read_text())
    assert meta["params"] == FAST and meta["inputs"] == a2.WX_INPUTS and set(meta["zones"]) == set(ZONES)
    assert meta["live_training_days"] == ["2026-12-01", "2026-12-02", "2026-12-03"]
    assert {"a2", "features", "weather", "live_weather"} == set(meta["code_sha256"])
    z = meta["zones"]["NL"]
    assert z["rows"] == 96 * (len(PANEL_DAYS) + 3) and z["sha256"] == stamp.sha256_file(lw.MODELS / str(D) / "NL.json.gz")
