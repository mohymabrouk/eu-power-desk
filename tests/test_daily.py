"""Daily jobs on synthetic data, no network: first-seen store, as-of prices, stamped forecasts, scores, alerts."""

import logging
from datetime import date, timedelta

import pandas as pd
import pytest

from eu_power_desk import daily, scoring, stamp
from eu_power_desk.common import UTC, berlin_ts
from eu_power_desk.features import decision_ts
from test_a0 import make_prices, noisy
from test_a3 import FakeChronos
from test_entsoe import a44_xml

LOG = logging.getLogger("test_daily")
D = date(2026, 12, 16)  # live delivery day (a Wednesday: A0_EPF uses D-1)


@pytest.fixture
def live(tmp_path, monkeypatch):
    """Backfill and live store in tmp_path; the clock at 09:47 Berlin on D-1; stamps faked (no network)."""
    monkeypatch.setattr(daily, "LIVE", tmp_path / "live")
    monkeypatch.setattr(daily, "BACKFILL_PRICES", tmp_path / "da_price.parquet")
    monkeypatch.setattr(daily, "FCR_DE", tmp_path / "fcr_de_price.parquet")
    make_prices(date(2026, 10, 1), D - timedelta(days=1), noisy()).to_parquet(tmp_path / "da_price.parquet")
    clock = {"now": berlin_ts(D - timedelta(days=1), 9, 47)}
    monkeypatch.setattr(daily, "now_utc", lambda: clock["now"])
    token = {"delay": timedelta(seconds=5), "calls": 0}

    def fake_stamp(path, tsas=None, ots=True, log=None):
        token["calls"] += 1
        return {"sha256": stamp.sha256_file(path), "first_gen_time": clock["now"] + token["delay"],
                "tsa_ok": ["digicert", "sectigo"], "tsa_failed": {"freetsa": "HTTP 500"}, "ots_calendars": 4}

    monkeypatch.setattr(daily.stamp, "stamp", fake_stamp)
    monkeypatch.setattr(daily, "chronos_pipeline", FakeChronos)  # never load the real weights in tests
    return clock, token


def price_rows(d, value, seen):
    return make_prices(d, d, lambda day, t: value).assign(available_ts=pd.Timestamp(seen))


def test_store_keeps_first_seen_time_and_revisions(tmp_path):
    path = tmp_path / "price.parquet"
    t1, t2 = pd.Timestamp("2026-12-15 12:17", tz=UTC), pd.Timestamp("2026-12-15 13:07", tz=UTC)
    first = price_rows(D, 80.0, t1)
    assert len(daily.append_new(path, first, ["zone", "event_ts"], "price_eur_mwh")) == 96
    assert len(daily.append_new(path, first.assign(available_ts=t2), ["zone", "event_ts"], "price_eur_mwh")) == 0
    revised = first.assign(available_ts=t2)
    revised.loc[5, "price_eur_mwh"] = 81.0
    added = daily.append_new(path, revised, ["zone", "event_ts"], "price_eur_mwh")
    assert len(added) == 1 and added["available_ts"].iloc[0] == t2
    store = pd.read_parquet(path)
    assert len(store) == 97 and (store.loc[store["available_ts"] == t1, "price_eur_mwh"] == 80.0).all()


def test_asof_prices_ignores_what_was_not_seen_yet(live, tmp_path):
    # Same hour seen twice: 80 early, revised to 90 after the cutoff. Before the cutoff we must get 80.
    d = D + timedelta(days=5)
    store = pd.concat([price_rows(d, 80.0, berlin_ts(d - timedelta(days=1), 13, 17)),
                       price_rows(d, 90.0, berlin_ts(d - timedelta(days=1), 14, 7))])
    store.to_parquet(tmp_path / "live_price.parquet")
    daily.LIVE.mkdir(parents=True)
    store.to_parquet(daily.LIVE / "price.parquet")
    at = lambda h, m: pd.Timestamp(berlin_ts(d - timedelta(days=1), h, m))  # noqa: E731
    assert d not in set(daily.asof_prices(at(13, 17))["delivery_date"])  # strictly before
    assert set(daily.asof_prices(at(13, 18)).query("delivery_date == @d")["price_eur_mwh"]) == {80.0}
    assert set(daily.asof_prices(at(14, 8)).query("delivery_date == @d")["price_eur_mwh"]) == {90.0}
    assert set(daily.asof_prices().query("delivery_date == @d")["price_eur_mwh"]) == {90.0}


def test_forecast_is_written_stamped_logged_and_not_repeated(live, monkeypatch):
    monkeypatch.setattr(daily.entsoe, "ZONES", {"DE-LU": "10Y1001A1001A82H"})  # the synthetic data has one zone
    clock, token = live
    alerts = daily.forecast_job(D, LOG, fetch=False)
    dl = daily.read_log()
    assert len(dl) == 1 and dl["on_time"].iloc[0] == True  # noqa: E712
    r = dl.iloc[0]
    assert r["margin_s"] == pytest.approx((decision_ts(D) - clock["now"]).total_seconds() - 5)
    fc = daily.read_forecast(daily.LIVE / r["file"])
    assert set(fc["model"]) == {"A0", "A0_EPF", "A3_NOCOV"} and len(fc) == 3 * 96
    assert r["models"] == "A0+A0_EPF+A3_NOCOV" and r["zones_complete"] == 1
    assert (fc["inputs_available_max"] < decision_ts(D)).all()
    assert stamp.sha256_file(daily.LIVE / r["file"]) == r["sha256"]
    assert alerts == []

    clock["now"] += timedelta(minutes=30)  # the 10:17 retry finds the on-time forecast and does nothing
    assert daily.forecast_job(D, LOG, fetch=False) == [] and token["calls"] == 1 and len(daily.read_log()) == 1


def test_forecast_day_skips_a_decision_already_past(monkeypatch):
    for (h, m), expected in (((9, 47), D), ((11, 29), D), ((11, 30), D + timedelta(days=1)),
                             ((13, 25), D + timedelta(days=1))):
        monkeypatch.setattr(daily, "now_utc", lambda: berlin_ts(D - timedelta(days=1), h, m))
        assert daily.next_forecast_day() == expected


def test_chronos_failure_still_stamps_the_baselines_and_alerts(live, monkeypatch):
    monkeypatch.setattr(daily.entsoe, "ZONES", {"DE-LU": "10Y1001A1001A82H"})

    def broken():
        raise OSError("weights not found")
    monkeypatch.setattr(daily, "chronos_pipeline", broken)
    alerts = daily.forecast_job(D, LOG, fetch=False)
    r = daily.read_log().iloc[0]
    assert r["on_time"] == True and r["models"] == "A0+A0_EPF" and r["zones_complete"] == 0  # noqa: E712
    assert any("A3_NOCOV failed (OSError: weights not found); baselines only" in a for a in alerts)
    assert any("0/1 zones complete" in a for a in alerts)  # so the next run tries again


def test_incomplete_forecast_is_retried_and_the_best_one_scored(live):
    clock, token = live
    assert daily.forecast_job(D, LOG, fetch=False) == [
        "forecast 2026-12-16: 1/10 zones complete (0 model-zone forecasts skipped)"]
    clock["now"] += timedelta(minutes=30)
    daily.forecast_job(D, LOG, fetch=False)  # 10:17: still incomplete, so it runs again
    dl = daily.read_log()
    assert token["calls"] == 2 and len(dl) == 2
    assert daily.best_on_time(dl)["file"].tolist() == [dl["file"].iloc[1]]  # ties: the latest


def test_late_or_tight_forecasts_raise_alerts(live):
    clock, token = live
    clock["now"] = berlin_ts(D - timedelta(days=1), 11, 20)
    alerts = daily.forecast_job(D, LOG, fetch=False)
    assert any("on time but only 595 s" in a for a in alerts)

    clock["now"] = decision_ts(D + timedelta(days=1))
    token["delay"] = timedelta(seconds=1)  # token at 11:30:01, after the decision
    alerts = daily.forecast_job(D + timedelta(days=1), LOG, fetch=False)
    assert any("MISSED" in a for a in alerts)
    assert daily.read_log()["on_time"].tolist() == [True, False]


def test_live_prices_seen_after_the_decision_are_not_used(live):
    # Poison: tomorrow's price file shows D-1 at 1e6, but only from 11:31. The forecast must not change.
    clock, _ = live
    daily.forecast_job(D, LOG, fetch=False)
    clean = daily.read_forecast(daily.LIVE / daily.read_log()["file"].iloc[0])

    daily.LIVE.joinpath("decision_log.csv").unlink()
    late = price_rows(D - timedelta(days=1), 1e6, decision_ts(D) + pd.Timedelta(minutes=1))
    late.to_parquet(daily.LIVE / "price.parquet")
    clock["now"] += timedelta(seconds=1)
    daily.forecast_job(D, LOG, fetch=False)
    again = daily.read_forecast(daily.LIVE / daily.read_log()["file"].iloc[0])
    pd.testing.assert_frame_equal(clean, again)


def test_score_matches_direct_crps_and_runs_once(live, monkeypatch):
    clock, _ = live
    daily.forecast_job(D, LOG, fetch=False)
    assert daily.score_job(LOG, upgrade=False)[0] == [] and not (daily.LIVE / "scores.csv").exists()  # no prices yet

    actual = make_prices(D, D, noisy(seed=7)).assign(available_ts=pd.Timestamp(berlin_ts(D - timedelta(days=1), 13, 17)))
    actual.to_parquet(daily.LIVE / "price.parquet")
    clock["now"] = berlin_ts(D - timedelta(days=1), 14, 17)
    alerts, beat = daily.score_job(LOG, upgrade=False)
    sc = pd.read_csv(daily.LIVE / "scores.csv")
    fc = daily.read_forecast(daily.LIVE / daily.read_log()["file"].iloc[0])
    for model, g in fc.groupby("model"):
        y = actual.set_index("event_ts").loc[g["event_ts"], "price_eur_mwh"].to_numpy()
        expect = scoring.crps(y, g[scoring.QCOLS].to_numpy()).mean()
        assert sc.set_index("model").loc[model, "loss"] == pytest.approx(expect, rel=1e-9)
    assert alerts == [] and "1/1 on time" in beat and "CRPS 2026-12-16" in beat
    assert "2026-12-16 in the live store: prices 1/10 zones, load forecasts 0/10 zones, FCR 0/6" in beat

    daily.score_job(LOG, upgrade=False)
    assert len(pd.read_csv(daily.LIVE / "scores.csv")) == 3  # one row per model, not scored twice


def test_a_forecast_edited_after_stamping_is_refused(live):
    daily.forecast_job(D, LOG, fetch=False)
    path = daily.LIVE / daily.read_log()["file"].iloc[0]
    path.write_text(path.read_text().replace("A0_EPF", "A0_EPX", 1))
    make_prices(D, D, noisy()).to_parquet(daily.LIVE / "price.parquet")
    with pytest.raises(RuntimeError, match="changed after it was stamped"):
        daily.score_job(LOG, upgrade=False)


def test_alert_never_leaks_the_bot_token(monkeypatch, caplog):
    fake = "123456789:AAH" + "y" * 32
    monkeypatch.setattr(daily, "env", lambda name: {"TELEGRAM_BOT_TOKEN": fake, "TELEGRAM_CHAT_ID": "42"}[name])

    def boom(url, **kw):
        raise daily.httpx.ConnectError(f"cannot reach {url}")

    monkeypatch.setattr(daily.httpx, "post", boom)
    with caplog.at_level(logging.WARNING):
        assert daily.notify("hello", LOG) is False
    assert fake not in caplog.text and "bot***" in caplog.text


@pytest.mark.parametrize("delivered", [True, False])
def test_heartbeat_is_marked_only_when_it_reached_telegram(tmp_path, monkeypatch, delivered):
    # deploy/alert.sh --check-heartbeat alerts at 16:00 unless the mark holds the Berlin date of a delivered heartbeat.
    mark = tmp_path / "logs" / "last_heartbeat.txt"
    monkeypatch.setattr(daily, "HEARTBEAT_MARK", mark)
    monkeypatch.setattr(daily, "setup_logging", lambda name: LOG)
    monkeypatch.setattr(daily, "now_utc", lambda: berlin_ts(D, 15, 33))
    monkeypatch.setattr(daily, "score_job", lambda log: ([], "eu_power_desk heartbeat"))
    monkeypatch.setattr(daily, "notify", lambda text, log: delivered)
    monkeypatch.setattr("sys.argv", ["daily", "score"])
    daily.main()
    assert (mark.read_text().strip() == D.isoformat()) if delivered else not mark.exists()


@pytest.mark.parametrize("job, handler, morning, afternoon", [
    ("forecast", "forecast_job", D, D + timedelta(days=1)), ("fit-wx", "fit_wx_job", D, D + timedelta(days=1)),
    ("seed-wx", "seed_wx_job", D, D + timedelta(days=1)), ("forecast-wx", "forecast_wx_job", D, D),
    ("forecast-c3", "forecast_c3_job", D, D),
    ("seed-bids", "seed_bids_job", D, D + timedelta(days=1)), ("bid-fcr", "bid_job", ("FCR", D), ("FCR", D)),
    ("bid-da", "bid_job", ("DA", D), ("DA", D))])
def test_each_job_gets_its_delivery_day(monkeypatch, job, handler, morning, afternoon):
    got = []
    monkeypatch.setattr(daily, "setup_logging", lambda name: LOG)
    monkeypatch.setattr(daily, handler, lambda *a: got.append(a[0] if len(a) == 2 else a[:2]) or [])  # (stage,) day, log
    monkeypatch.setattr("sys.argv", ["daily", job])
    for h, m in ((9, 40), (15, 0)):
        monkeypatch.setattr(daily, "now_utc", lambda: berlin_ts(D - timedelta(days=1), h, m))
        daily.main()
    assert got == [morning, afternoon]


def test_the_same_weather_problem_is_reported_once(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "LIVE", tmp_path / "live")
    assert daily.first_time("forecast-wx 2026-12-16: FAILED\n(x)") and not daily.first_time("forecast-wx 2026-12-16: FAILED\n(x)")
    assert daily.first_time("forecast-wx 2026-12-17: FAILED\n(x)")


def test_first_seen_is_when_each_response_arrived(tmp_path, monkeypatch):
    # The API answers slowly: each zone's rows must carry the time its own response arrived, never earlier.
    monkeypatch.setattr(daily, "RAW_LIVE", tmp_path / "raw")
    monkeypatch.setattr(daily, "env", lambda name: "not-a-real-key")
    monkeypatch.setattr(daily.entsoe, "ZONES", {"DE-LU": "10Y1001A1001A82H", "FR": "10YFR-RTE------C"})
    clock = {"now": pd.Timestamp("2026-12-15 12:00", tz=UTC)}
    monkeypatch.setattr(daily, "now_utc", lambda: clock["now"])
    xml = a44_xml({1: 10.0}, "2026-12-15T23:00Z", "2026-12-16T23:00Z")

    class SlowFetcher:
        def __init__(self, *a, **k):
            pass

        def get(self, url, params=None, final=()):
            clock["now"] += pd.Timedelta(minutes=2)  # two minutes per answer
            return type("R", (), {"text": xml, "content": xml.encode()})()

    monkeypatch.setattr(daily, "Fetcher", SlowFetcher)
    rows, problems = daily.fetch_entsoe("price", D, D, LOG)
    seen = rows.groupby("zone")["available_ts"].first()
    assert problems == {} and len(rows) == 2 * 96
    assert seen["DE-LU"] == pd.Timestamp("2026-12-15 12:02", tz=UTC) and seen["FR"] == pd.Timestamp("2026-12-15 12:04", tz=UTC)
    assert len(list((tmp_path / "raw").rglob("*.xml.gz"))) == 2


def test_prices_job_stops_fetching_once_tomorrow_is_in_for_every_zone(live, monkeypatch):
    calls = []
    monkeypatch.setattr(daily, "fetch_entsoe", lambda *a: calls.append(a) or (pd.DataFrame(), {"FR": "no data"}))
    zones = list(daily.entsoe.ZONES)
    daily.LIVE.mkdir(parents=True)
    pd.concat([make_prices(D, D, noisy(), zone=z) for z in zones[:-1]]).to_parquet(daily.LIVE / "price.parquet")
    assert daily.prices_job(LOG) and len(calls) == 1  # one zone still missing: fetch (and report what came back)
    pd.concat([make_prices(D, D, noisy(), zone=z) for z in zones]).to_parquet(daily.LIVE / "price.parquet")
    assert daily.prices_job(LOG) == [] and len(calls) == 1  # all in: the 15-min retries do nothing
