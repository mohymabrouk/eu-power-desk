"""The daily battery bids on synthetic data, no network: both stages, fallbacks, stamps, log, settlement, heartbeat.
Stamps and Telegram are faked; every path is in tmp_path. No real prices or FCR results."""

import json
import logging
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import battery, daily, live_battery as lb, scoring, settle, stamp, stochastic
from eu_power_desk.common import ROOT, berlin_ts
from eu_power_desk.features import decision_ts, target_index
from eu_power_desk.scoring import QCOLS
from test_a3 import FakeChronos
from test_battery import make_fcr
from test_stochastic import quantiles

LOG = logging.getLogger("test_live_battery")
D = date(2026, 12, 18)
HISTORY = 12  # days of past forecasts
CFG = replace(lb.CFG, n_scen=8)


def at(h, m, d=D):
    """Berlin time on the day before delivery day d."""
    return berlin_ts(d - timedelta(days=1), h, m)


def shape(d):
    return 80 + 50 * np.sin(np.arange(len(target_index(d))) / 8)


def price_rows(days, seed=3, zone="DE-LU"):
    rng = np.random.default_rng(seed)
    return pd.concat([pd.DataFrame({
        "zone": zone, "delivery_date": d, "event_ts": target_index(d), "resolution_min": 15,
        "price_eur_mwh": np.round(shape(d) + np.convolve(rng.normal(0, 8, len(shape(d)) + 7), np.ones(8), "valid") / 8 ** 0.5, 2),
        "available_ts": pd.Timestamp(at(13, 0, d))}) for d in days], ignore_index=True)


def forecast_rows(model, days, shift=0.0, zone="DE-LU"):
    out = []
    for d in days:
        wx = model.startswith("A2_WX")
        out.append(pd.DataFrame(quantiles(shape(d) + shift, np.full(len(shape(d)), 10.0)), columns=QCOLS).assign(
            model=model, zone=zone, delivery_date=d, event_ts=target_index(d), issued_ts=decision_ts(d),
            inputs_available_max=pd.Timestamp(at(8, 40, d) if wx else at(13, 20, d - timedelta(days=1)))))
    return pd.concat(out, ignore_index=True)[lb.HISTORY_COLS]


SHIFT = {"A3_NOCOV": 0.0, "A0_EPF": 9.0, "A2_WX": 3.0, "A2_WX_CAL": 1.0}


def set_up(tmp_path, monkeypatch, d=D, history=HISTORY):
    """Stores for delivery day d in tmp_path and a faked clock and stamp server, controlled through the returned object."""
    s = SimpleNamespace(now=at(5, 17, d), tokens=True, stamped=[], upgraded=[], d=d, past=[d - timedelta(days=k) for k in range(history, 0, -1)])
    monkeypatch.setattr(daily, "LIVE", tmp_path / "live")
    monkeypatch.setattr(daily, "BACKFILL_PRICES", tmp_path / "da_price.parquet")
    monkeypatch.setattr(daily, "FCR_DE", tmp_path / "fcr_de_price.parquet")
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 10)
    monkeypatch.setattr(stochastic, "BIDS", tmp_path / "backtest")
    monkeypatch.setattr(lb, "CFG", CFG)
    for module in (daily, lb):
        monkeypatch.setattr(module, "now_utc", lambda: s.now)

    def fake_stamp(path, log=None):
        s.stamped.append(path.name)
        return {"sha256": stamp.sha256_file(path), "first_gen_time": s.now + timedelta(seconds=5) if s.tokens else None,
                "tsa_ok": ["digicert"] if s.tokens else [], "tsa_failed": {} if s.tokens else {"digicert": "HTTP 500"}, "ots_calendars": 4}

    monkeypatch.setattr(daily.stamp, "stamp", fake_stamp)
    monkeypatch.setattr(daily.stamp, "ots_upgrade", lambda path, log=None: s.upgraded.append(path.name))
    daily.LIVE.mkdir()
    price_rows(s.past).to_parquet(tmp_path / "da_price.parquet")
    rng = np.random.default_rng(5)
    make_fcr(d - timedelta(days=35), d - timedelta(days=1), lambda day, b: 20 + 5 * b + rng.uniform(0, 30)).to_parquet(daily.FCR_DE)
    pd.concat([forecast_rows(m, s.past, x) for m, x in SHIFT.items()]).assign(origin="backfill").to_parquet(
        daily.LIVE / "bids_history_seed.parquet")
    return s


def issue_forecast(s, models=("A0_EPF", "A3_NOCOV"), wx=False, when=None):
    """A live forecast file for s.d with its log row, as the forecast jobs leave them."""
    now, s.now = s.now, when or (at(9, 2, s.d) if wx else at(14, 22, s.d - timedelta(days=1)))
    fc = pd.concat([forecast_rows(m, [s.d], SHIFT[m], z) for m in models for z in ("DE-LU", "FR")])
    daily.issue(fc, s.d, "forecast-wx" if wx else "forecast", [models[-1]], 0, "decision_log_wx.csv" if wx else "decision_log.csv", LOG)
    s.now = now
    s.stamped.clear()


@pytest.fixture
def desk(tmp_path, monkeypatch):
    s = set_up(tmp_path, monkeypatch)
    issue_forecast(s)
    return s


def bid_log():
    return daily.read_log(daily.BID_LOG)


def bid_file(stage, strategy, d=D):
    return json.loads((daily.LIVE / "bids" / str(d) / f"{stage}_{strategy}.json").read_text())


def run(s, stage, h, m):
    s.now = at(h, m, s.d)
    return daily.bid_job(stage, s.d, LOG)


def both_stages(s):
    issue_forecast(s, ("A2_WX", "A2_WX_CAL"), wx=True)
    return run(s, "FCR", 5, 17) + run(s, "DA", 9, 5)


# ---------------------------------------------------------------- the normal day

def test_both_stages_are_issued_once_per_strategy_before_their_decisions(desk):
    assert both_stages(desk) == []
    dl = bid_log()
    assert dl[["stage", "strategy"]].apply(tuple, axis=1).tolist() == [("FCR", "PTO"), ("FCR", "SP-COP"), ("DA", "PTO"), ("DA", "SP-COP")]
    assert dl["on_time"].all() and (dl["fallback_level"] == 0).all() and dl["primary"].tolist() == [False, True] * 2
    assert dl["forecast_model"].tolist() == ["A3_NOCOV"] * 2 + ["A2_WX_CAL"] * 2
    assert dl["deadline"].tolist() == [decision_ts(D, "FCR")] * 2 + [decision_ts(D, "DA")] * 2
    for r in dl.itertuples():
        assert r.sha256 == stamp.sha256_file(daily.LIVE / r.file) and pd.Timestamp(r.inputs_available_max) < r.deadline
        art = bid_file(r.stage, r.strategy)
        source = art["forecast"]
        assert source["sha256"] == stamp.sha256_file(daily.LIVE / source["file"]) and len(art["fcr_price_expected"]) == 6
        assert art["settings"]["asset"]["c_deg"] == 10 and art["settings"]["asset"]["n_cyc"] == 1.5
        assert art["settings"]["rule"]["name"] == "de2026" and set(art["code_sha256"]) == {"battery", "stochastic", "settle", "live_battery"}
        if r.stage == "FCR":
            assert art["da_orders"] == [] and sum(b["mw"] for b in art["fcr_mw"]) > 0 and art["fcr_bid"] is None
        else:
            fcr = bid_file("FCR", r.strategy)
            assert art["fcr_mw"] == fcr["fcr_mw"] and art["da_orders"]
            assert art["fcr_bid"]["sha256"] == stamp.sha256_file(daily.LIVE / art["fcr_bid"]["file"])

    before = {p: p.read_bytes() for p in daily.LIVE.rglob("*") if p.is_file()}
    assert run(desk, "DA", 9, 15) == [] and run(desk, "FCR", 5, 47) == [] and len(desk.stamped) == 4
    assert {p: p.read_bytes() for p in daily.LIVE.rglob("*") if p.is_file()} == before  # a rerun changes nothing


def test_sp_cop_is_the_backtest_bid_and_pto_the_backtest_schedule(desk, monkeypatch):
    """Same inputs, same bids as stochastic.py and battery.py; the live files hold forecasts with four decimals."""
    both_stages(desk)
    prices, fcr = daily.asof_prices(decision_ts(D)), pd.read_parquet(daily.FCR_DE)
    today = pd.concat([daily.bid_forecast(m, D, "DE-LU")[0] for m in ("A3_NOCOV", "A2_WX_CAL")])
    fc = pd.concat([pd.read_parquet(daily.LIVE / "bids_history_seed.parquet"), today])
    jobs, skipped = stochastic.make_jobs(prices, fcr, fc, [D], {"x": ("SP-COP-", "A3_NOCOV", "A2_WX_CAL")}, CFG)
    back, live = stochastic.read_bid(stochastic.solve_job(jobs[0]))[1], lb.read_bid(bid_file("DA", "SP-COP"))
    assert skipped == [] and back.fcr.tolist() == live.fcr.tolist()
    key = ["event_ts", "limit_eur_mwh", "sell_mw", "buy_mw"]
    a, b = (x.da[key].sort_values(key, ignore_index=True) for x in (back, live))
    assert (a["event_ts"] == b["event_ts"]).all() and np.allclose(a[key[1:]], b[key[1:]], equal_nan=True)

    actual = price_rows([D], seed=9)
    blocks = make_fcr(D, D, lambda day, b: 40 + b)
    pto = battery.run(pd.concat([prices, actual]), pd.concat([fcr, blocks]), fc, [D], CFG.asset, CFG.rule,
                      {"x": ("A3_NOCOV", "A2_WX_CAL")})[0].set_index("arm").loc["PTO-x"]
    rows, alerts = lb.settle_day(D, {"PTO": (lb.read_bid(bid_file("DA", "PTO")), {})}, actual, blocks)
    assert alerts == [] and rows["pnl_eur"].iloc[0] == pytest.approx(pto["pnl_eur"], abs=1e-6)


def test_nothing_seen_after_a_decision_changes_its_bid(desk, tmp_path):
    def fingerprint():
        return [{k: bid_file(stage, s)[k] for k in ("fcr_mw", "da_orders")} for stage in ("FCR", "DA") for s in lb.STRATEGIES]

    both_stages(desk)
    clean = fingerprint()
    for p in [*daily.LIVE.glob("bids/*/*"), daily.LIVE / daily.BID_LOG, daily.LIVE / "decision_log_wx.csv"]:
        p.unlink()
    late = price_rows([D - timedelta(days=1), D], seed=8).assign(price_eur_mwh=3000.0, available_ts=decision_ts(D))
    late.to_parquet(daily.LIVE / "price.parquet")  # yesterday's prices revised and D's published, seen from 11:30
    fcr = pd.read_parquet(daily.FCR_DE)
    pd.concat([fcr, make_fcr(D, D, lambda day, b: 900.0)]).to_parquet(daily.FCR_DE)  # D's auction: public at 08:30
    desk.now = at(9, 1)
    both_stages(desk)
    assert fingerprint() == clean


@pytest.mark.parametrize("d, n, first_block_h", [(date(2027, 3, 28), 92, 3), (date(2027, 10, 31), 100, 5)])
def test_days_with_a_clock_change(d, n, first_block_h, tmp_path, monkeypatch):
    s = set_up(tmp_path, monkeypatch, d)
    issue_forecast(s)
    assert both_stages(s) == [] and bid_log()["on_time"].all() and (bid_log()["fallback_level"] == 0).all()
    for strategy in lb.STRATEGIES:
        bid = lb.read_bid(bid_file("DA", strategy, d))
        assert bid.da["event_ts"].isin(target_index(d)).all() and len(bid.fcr) == 6
        assert bid.fcr.index[1] - bid.fcr.index[0] == pd.Timedelta(hours=first_block_h)
    actual, blocks = price_rows([d], seed=9), make_fcr(d, d, lambda day, b: 40.0)
    assert len(actual) == n
    rows, alerts = lb.settle_day(d, {x: (lb.read_bid(bid_file("DA", x, d)), {}) for x in lb.STRATEGIES}, actual, blocks)
    assert alerts == [] and len(rows) == 2 and (rows["pnl_eur"] <= rows["pf_eur"] + 1e-6).all()


# ---------------------------------------------------------------- fallbacks

def test_the_day_ahead_stage_waits_for_the_weather_then_goes_on_without(desk):
    run(desk, "FCR", 5, 17)
    assert run(desk, "DA", 8, 55) == [] and run(desk, "DA", 10, 45) == [] and len(bid_log()) == 2
    alerts = run(desk, "DA", 10, 55)
    assert alerts == ["bid-da 2026-12-18 PTO, SP-COP: level 2 (A3_NOCOV): no A2_WX_CAL forecast; no A2_WX forecast"]
    dl = bid_log().query("stage == 'DA'")
    assert dl["forecast_model"].tolist() == ["A3_NOCOV"] * 2 and dl["fallback_level"].tolist() == [2, 2] and dl["on_time"].all()
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True, when=at(11, 2))
    assert run(desk, "DA", 11, 5) == [] and len(bid_log()) == 4  # the bid stands


@pytest.mark.parametrize("main, wx, model, level", [
    (("A0_EPF", "A3_NOCOV"), ("A2_WX",), "A2_WX", 1), (("A0_EPF", "A3_NOCOV"), None, "A3_NOCOV", 2), (("A0_EPF",), None, "A0_EPF", 3)])
def test_each_missing_forecast_costs_one_level(tmp_path, monkeypatch, main, wx, model, level):
    s = set_up(tmp_path, monkeypatch)
    issue_forecast(s, main)
    if wx:
        issue_forecast(s, wx, wx=True)
    run(s, "FCR", 5, 17)
    alerts = run(s, "DA", 10, 55)
    dl = bid_log()
    assert dl.loc[dl["stage"] == "DA", ["forecast_model", "fallback_level"]].drop_duplicates().to_numpy().tolist() == [[model, level]]
    assert len(alerts) == 1 and f"level {level} ({model})" in alerts[0]
    fcr = dl[dl["stage"] == "FCR"].iloc[0]
    assert (fcr["forecast_model"], fcr["fallback_level"]) == (("A3_NOCOV", 0) if "A3_NOCOV" in main else ("A0_EPF", 1))


def solver_gives_up(*a, **k):
    nan = np.full((96, 8), np.nan)
    return stochastic.Curves(nan, nan, np.zeros(6, dtype=int), np.nan, "time_limit", np.nan, 0, 1, 0, 0.0, 120.0)


@pytest.mark.parametrize("broken", [solver_gives_up, lambda *a, **k: 1 / 0])
def test_sp_cop_without_a_solution_bids_the_schedule_and_pto_is_untouched(desk, monkeypatch, broken):
    monkeypatch.setattr(stochastic, "solve_curves", broken)
    alerts = both_stages(desk)
    dl = bid_log()
    assert len(dl) == 4 and dl["on_time"].all() and dl["fallback_level"].tolist() == [0, 5, 0, 5]
    assert len(alerts) == 2 and all("SP-COP: level 5" in a and "so its bid is the schedule on the median" in a for a in alerts)
    for stage in ("FCR", "DA"):
        assert bid_file(stage, "SP-COP")["fcr_mw"] == bid_file(stage, "PTO")["fcr_mw"]
        assert bid_file(stage, "SP-COP")["da_orders"] == bid_file(stage, "PTO")["da_orders"]


def test_a_failed_schedule_costs_only_pto_until_the_last_call(desk, monkeypatch):
    monkeypatch.setattr(battery, "solve_day", lambda *a, **k: 1 / 0)
    alerts = both_stages(desk)
    assert bid_log()[["stage", "strategy"]].apply(tuple, axis=1).tolist() == [("FCR", "SP-COP"), ("DA", "SP-COP")]
    assert bid_log()["on_time"].all() and "bid-fcr 2026-12-18 PTO: no bid yet: A3_NOCOV: ZeroDivisionError" in alerts[0]
    assert len(run(desk, "DA", 9, 15)) == 0  # the same problem is reported once
    run(desk, "DA", 11, 25)
    last = bid_log().iloc[-1]
    assert (last["strategy"], last["stage"], last["fallback_level"], last["orders"]) == ("PTO", "DA", 6, 0)


def test_too_little_history_gives_the_schedule_on_the_median(desk, monkeypatch):
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 60)
    alerts = run(desk, "FCR", 5, 17)
    assert len(alerts) == 1 and f"RuntimeError: {HISTORY} past days with a forecast and prices, 60 needed" in alerts[0]
    (daily.LIVE / daily.BID_LOG).unlink()
    for p in daily.LIVE.glob("bids/*/*"):
        p.unlink()
    (daily.LIVE / "bids_history_seed.parquet").unlink()
    assert "run seed-bids once" in run(desk, "FCR", 5, 47)[0] and bid_log()["fallback_level"].tolist() == [0, 5]


def test_a_bid_that_breaks_a_limit_or_is_worth_something_else_is_not_issued(desk, monkeypatch):
    real = battery.solve_day

    def wrong(change):
        return lambda *a, **k: change(real(*a, **k))

    for change, text in ((lambda s: replace(s, d=s.d + 3), "breaks a limit"), (lambda s: replace(s, objective=s.objective + 1), "the optimiser says")):
        with monkeypatch.context() as m:
            m.setattr(battery, "solve_day", wrong(change))
            with pytest.raises(RuntimeError, match=text):
                lb.on_median(D, quantiles(shape(D), np.full(96, 10.0)), np.full(6, 30.0), None)


def test_without_any_forecast_the_fcr_stage_ends_with_zero_mw(tmp_path, monkeypatch):
    s = set_up(tmp_path, monkeypatch)
    alerts = run(s, "FCR", 5, 17)
    assert alerts == ["bid-fcr 2026-12-18 PTO, SP-COP: no bid yet: no A3_NOCOV forecast; no A0_EPF forecast"]
    assert run(s, "FCR", 5, 47) == [] and bid_log().empty
    alerts = run(s, "FCR", 6, 47)
    assert len(alerts) == 1 and "PTO, SP-COP: level 6 (no trade)" in alerts[0]
    assert bid_log()["fcr_mw"].tolist() == ["0-0-0-0-0-0"] * 2 and bid_log()["on_time"].all()


@pytest.mark.parametrize("table", [None, "short", "broken"])
def test_no_fcr_price_expectation_stops_stage_1_only(desk, table):
    if table is None:
        daily.FCR_DE.unlink()
    elif table == "short":
        fcr = pd.read_parquet(daily.FCR_DE)
        fcr[fcr["delivery_date"] > D - timedelta(days=10)].to_parquet(daily.FCR_DE)
    else:
        daily.FCR_DE.write_bytes(b"not a table")
    assert "no FCR price expectation" in run(desk, "FCR", 6, 47)[0]
    assert bid_log()["fallback_level"].tolist() == [6, 6]
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True)
    assert run(desk, "DA", 9, 5) == []
    dl = bid_log().query("stage == 'DA'")
    assert dl["fallback_level"].tolist() == [0, 0] and dl["fcr_mw"].tolist() == ["0-0-0-0-0-0"] * 2 and (dl["orders"] > 0).all()


def test_no_fcr_bid_on_time_means_no_fcr_in_the_day_ahead_bid(desk):
    desk.tokens = False
    assert "MISSED, no verified token before 07:30 Berlin" in run(desk, "FCR", 6, 47)[0]
    desk.tokens = True
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True)
    alerts = run(desk, "DA", 9, 5)
    assert alerts == ["bid-da 2026-12-18 PTO, SP-COP: no FCR bid on time, so the day-ahead bid is made without FCR"]
    for strategy in lb.STRATEGIES:
        art = bid_file("DA", strategy)
        assert all(b["mw"] == 0 for b in art["fcr_mw"]) and art["fcr_bid"] is None and art["da_orders"]


def test_the_last_call_is_no_trade_with_the_fcr_kept_and_feasible(desk):
    run(desk, "FCR", 5, 17)
    (daily.LIVE / "decision_log.csv").unlink()  # no forecast of any kind
    assert "no bid yet" in run(desk, "DA", 11, 15)[0]
    alerts = run(desk, "DA", 11, 25)
    assert any("level 6 (no trade)" in a for a in alerts)
    for strategy in lb.STRATEGIES:
        art = bid_file("DA", strategy)
        assert art["da_orders"] == [] and art["fcr_mw"] == bid_file("FCR", strategy)["fcr_mw"] and sum(b["mw"] for b in art["fcr_mw"])
        rows, more = lb.settle_day(D, {strategy: (lb.read_bid(art), {})}, price_rows([D], 9), make_fcr(D, D, lambda day, b: 50.0))
        assert more == [] and rows["violations"].iloc[0] == "" and rows["soc_end_mwh"].iloc[0] == CFG.asset.e_target
        assert rows["pnl_eur"].iloc[0] == 50 * sum(b["mw"] for b in art["fcr_mw"])
    with pytest.raises(RuntimeError, match="not feasible"):
        lb.no_trade("PTO", D, "DA", [9] * 6)  # more than the battery may ever offer


def test_doing_nothing_is_feasible_with_any_fcr_the_battery_may_offer():
    for mw in range(CFG.rule.r_max(CFG.asset.p_mw) + 1):
        assert lb.no_trade("PTO", D, "DA", [mw] * 6)["fallback_level"] == 6


# ---------------------------------------------------------------- stamps, retries, time

def test_a_bid_without_a_token_is_stamped_again_not_made_again(desk, monkeypatch):
    desk.tokens = False
    alerts = run(desk, "FCR", 5, 17)
    assert len(alerts) == 2 and all("MISSED, no verified token" in a for a in alerts)
    first = {p: p.read_bytes() for p in daily.LIVE.glob("bids/*/*")}
    monkeypatch.setattr(lb, "make", lambda *a: 1 / 0)
    assert run(desk, "FCR", 5, 47) == []  # still no token: already reported
    desk.tokens = True
    assert run(desk, "FCR", 6, 17) == []
    assert {p: p.read_bytes() for p in daily.LIVE.glob("bids/*/*")} == first
    dl = bid_log()
    assert dl["on_time"].tolist() == [False] * 4 + [True] * 2 and dl["sha256"].nunique() == 2
    assert daily.on_time_bids(dl)["strategy"].tolist() == ["PTO", "SP-COP"]


def test_after_the_decision_nothing_is_issued_and_the_miss_is_reported_once(desk):
    assert run(desk, "FCR", 7, 30) == ["bid-fcr 2026-12-18: MISSED, no bid with a token before 07:30 Berlin for PTO, SP-COP"]
    assert run(desk, "FCR", 9, 0) == [] and bid_log().empty and desk.stamped == []
    assert "MISSED, no bid with a token before 11:30" in run(desk, "DA", 14, 0)[0]
    assert not (daily.LIVE / "bids").exists()


def test_no_day_ahead_bid_while_the_fcr_stage_is_open(desk):
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True, when=at(6, 0))
    assert run(desk, "DA", 7, 29) == [] and bid_log().empty  # it would fix 0 MW of FCR
    assert run(desk, "FCR", 7, 5) == [] and run(desk, "DA", 7, 31) == [] and len(bid_log()) == 4


def test_a_late_start_after_a_reboot_still_makes_the_fcr_bid(desk):
    assert run(desk, "FCR", 7, 5) == [] and bid_log()["on_time"].tolist() == [True, True]


def test_one_strategys_crash_never_costs_the_other_its_bid(desk, monkeypatch):
    real = lb.make
    monkeypatch.setattr(lb, "make", lambda strategy, *a: 1 / 0 if strategy == "PTO" else real(strategy, *a))
    assert run(desk, "FCR", 5, 17) == ["bid-fcr 2026-12-18 PTO: FAILED (ZeroDivisionError: division by zero)"]
    assert bid_log()["strategy"].tolist() == ["SP-COP"] and bid_log()["on_time"].all()


def test_a_forecast_changed_after_its_stamp_is_not_used(desk):
    path = daily.LIVE / daily.read_log()["file"].iloc[0]
    path.write_text(path.read_text() + "\n")
    alerts = run(desk, "FCR", 5, 17)
    assert bid_log().empty and "changed after it was stamped" in alerts[0]


def test_a_forecast_whose_own_stamp_failed_serves_if_there_is_no_other(tmp_path, monkeypatch):
    s = set_up(tmp_path, monkeypatch)
    s.tokens = False
    issue_forecast(s)
    s.tokens = True
    assert run(s, "FCR", 5, 17) == [] and bid_log()["on_time"].all()
    unproven = bid_file("FCR", "PTO")["forecast"]["file"]
    issue_forecast(s, when=at(15, 22, D - timedelta(days=1)))
    issue_forecast(s, when=at(14, 0, D - timedelta(days=1)))
    s.tokens = False
    issue_forecast(s, when=at(16, 0, D - timedelta(days=1)))
    assert "20261216T142200Z" in daily.bid_forecast("A3_NOCOV", D, "DE-LU")[1]["file"] != unproven  # newest on-time one


def test_proofs_of_earlier_days_are_completed_once_there_is_nothing_else_to_do(desk):
    old = daily.LIVE / "bids" / str(D - timedelta(days=1)) / "DA_PTO.json.ots"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    run(desk, "FCR", 5, 17)
    (daily.LIVE / "bids" / str(D) / "FCR_PTO.json.ots").write_bytes(b"x")
    assert desk.upgraded == [] and run(desk, "FCR", 5, 47) == [] and desk.upgraded == ["DA_PTO.json"]


def test_the_forecast_logs_and_stores_are_only_read(desk):
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True)
    before = {p: p.read_bytes() for p in [*daily.LIVE.rglob("*"), daily.FCR_DE, daily.BACKFILL_PRICES] if p.is_file()}
    both_stages(desk)
    after = {p: p.read_bytes() for p in before}
    changed = {p.name for p in before if before[p] != after[p]} - {"decision_log_wx.csv"}  # both_stages issues a second one
    assert changed == set()


# ---------------------------------------------------------------- past forecasts

def test_history_is_the_seed_then_the_live_files_and_never_the_day_itself(desk):
    h = daily.bid_history("A3_NOCOV", D, "DE-LU")
    assert set(h["delivery_date"]) == set(desk.past) and set(h["model"]) == {"A3_NOCOV"} and set(h["zone"]) == {"DE-LU"}
    later = daily.bid_history("A3_NOCOV", D + timedelta(days=1), "DE-LU")
    assert set(later["delivery_date"]) == {*desk.past, D} and not later["event_ts"].duplicated().any()


def test_the_test_window_is_refused(desk, unlocked_test_window):
    rows = forecast_rows("A3_NOCOV", [scoring.TEST[1]])  # even with a confirmed pre-registration stamp
    with pytest.raises(RuntimeError, match="locked test window"):
        lb.refuse_test_days(rows)
    lb.refuse_test_days(forecast_rows("A3_NOCOV", [scoring.VALIDATION[1], lb.LIVE_FROM]))
    seed = daily.LIVE / "bids_history_seed.parquet"
    pd.concat([pd.read_parquet(seed), rows.assign(origin="backfill")]).to_parquet(seed)
    alerts = run(desk, "FCR", 5, 17)
    assert "locked test window" in alerts[0] and bid_log()["fallback_level"].tolist() == [0, 5]


def test_seed_holds_validation_and_the_days_since_the_test_window(desk, tmp_path, monkeypatch):
    """Validation tables plus a backfill of LIVE_FROM .. d-1 by the live code, every input public before its decision."""
    (daily.LIVE / "bids_history_seed.parquet").unlink()
    val = [date(2026, 1, 1) + timedelta(days=i) for i in range(25)]
    monkeypatch.setattr(lb, "FORECASTS", tmp_path / "forecasts")
    (tmp_path / "forecasts").mkdir()
    for model, table in lb.SEED.items():
        pd.concat([forecast_rows(model, val, z, zone) for z, zone in ((0.0, "DE-LU"), (1.0, "FR"))]).to_parquet(
            tmp_path / "forecasts" / f"{table}.parquet")
    d = date(2026, 12, 5)
    dec = scoring.days_between(lb.LIVE_FROM, d - timedelta(days=1))
    prices = price_rows([*val, *scoring.days_between(date(2026, 9, 1), dec[-1])])
    prices.to_parquet(daily.BACKFILL_PRICES)
    pd.concat([forecast_rows("A2_WX", [*val, *dec], 2.0, z) for z in ("DE-LU", "FR")]).to_parquet(daily.LIVE / "wx_history_seed.parquet")
    monkeypatch.setattr(daily, "chronos_pipeline", FakeChronos)
    assert daily.seed_bids_job(d, LOG) == []
    out = pd.read_parquet(daily.LIVE / "bids_history_seed.parquet")
    assert set(out["zone"]) == {"DE-LU"} and set(out["model"]) == set(lb.SEED) and not out["delivery_date"].between(*scoring.TEST).any()
    for model, g in out.groupby("model"):
        days = g.groupby("origin")["delivery_date"].agg(lambda x: sorted(set(x)))
        assert days["validation"] == val and days["backfill"] == dec, model
    assert (out["inputs_available_max"] < out["issued_ts"]).all() and bid_log().empty
    changed = (daily.LIVE / "bids_history_seed.parquet").stat().st_mtime_ns
    assert daily.seed_bids_job(d, LOG) == [] and (daily.LIVE / "bids_history_seed.parquet").stat().st_mtime_ns == changed
    (daily.LIVE / "bids_history_seed.parquet").unlink()
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 60)
    assert len(daily.seed_bids_job(d, LOG)) == 4  # too short for the scenarios: said once per model


# ---------------------------------------------------------------- settlement and heartbeat

def publish(s, seed=9, fcr_price=40.0):
    """D's prices and FCR results arrive."""
    price_rows([s.d], seed).to_parquet(daily.LIVE / "price.parquet")
    pd.concat([pd.read_parquet(daily.FCR_DE), make_fcr(s.d, s.d, lambda day, b: fcr_price + b)]).to_parquet(daily.FCR_DE)


def score(s, h=15, m=32):
    s.now = at(h, m, s.d)
    return daily.score_job(LOG, upgrade=False)


def test_on_time_bids_are_settled_once_next_to_perfect_foresight(desk):
    both_stages(desk)
    alerts, beat = score(desk)
    assert alerts == [] and not (daily.LIVE / "battery_pnl.csv").exists()  # nothing published yet
    assert beat.splitlines()[-1] == "battery bids since 2026-12-18: SP-COP 1/1 days on time, PTO 1/1 days on time"
    publish(desk)
    alerts, beat = score(desk)
    pnl = pd.read_csv(daily.LIVE / "battery_pnl.csv").set_index("strategy")
    assert alerts == [] and set(pnl.index) == {"PTO", "SP-COP"} and (pnl["pnl_eur"] <= pnl["pf_eur"] + 1e-6).all()
    actual, blocks = price_rows([D], 9), make_fcr(D, D, lambda day, b: 40.0 + b)
    lam = actual.set_index("event_ts")["price_eur_mwh"]
    pf = battery.solve_day(lam, battery.blocks_of(lam.index), 40.0 + np.arange(6), CFG.asset, CFG.rule)
    for s in lb.STRATEGIES:
        tot = settle.settle(lb.read_bid(bid_file("DA", s)), lam, blocks, CFG.asset, CFG.rule)[1]
        assert pnl.loc[s, "pnl_eur"] == pytest.approx(tot["pnl_eur"]) and pnl.loc[s, "pf_eur"] == pytest.approx(pf.objective)
        assert pnl.loc[s, "pnl_eur_mw"] == pytest.approx(tot["pnl_eur"] / 10) and pnl.loc[s, "curtailed_mwh"] == tot["curtailed_mwh"]
        assert f"{s} {tot['pnl_eur'] / 10:.0f} EUR/MW = {100 * tot['pnl_eur'] / pf.objective:.0f}% of perfect foresight, curtailed" in beat
    assert "2026-12-18 (simulated): SP-COP" in beat.splitlines()[-1]  # the primary strategy first
    score(desk)
    assert len(pd.read_csv(daily.LIVE / "battery_pnl.csv")) == 2


def test_curtailed_volume_is_visible(desk):
    both_stages(desk)
    path = daily.LIVE / "bids" / str(D) / "DA_SP-COP.json"
    art = json.loads(path.read_text())
    art["da_orders"] = [{"event_ts": target_index(D)[k].isoformat(), "side": "sell", "mw": 1.0, "limit_eur_mwh": None} for k in range(80)]
    path.write_bytes(lb.to_bytes(art))  # sells 20 MWh and never buys: not deliverable
    dl = pd.read_csv(daily.LIVE / daily.BID_LOG)
    dl.loc[dl["file"].str.endswith("DA_SP-COP.json"), "sha256"] = stamp.sha256_file(path)
    dl.to_csv(daily.LIVE / daily.BID_LOG, index=False)
    publish(desk)
    alerts, beat = score(desk)
    pnl = pd.read_csv(daily.LIVE / "battery_pnl.csv").set_index("strategy")
    assert alerts == [] and pnl.loc["SP-COP", "curtailed_mwh"] > 5 and pnl.loc["SP-COP", "curtail_eur"] < 0
    assert f"curtailed {pnl.loc['SP-COP', 'curtailed_mwh']:.1f} MWh" in beat and pnl.loc["SP-COP", "violations"]


def test_a_late_stage_counts_as_not_bid(desk):
    """FCR on time, day-ahead late: the FCR is delivered and nothing is traded. The late file is never settled."""
    run(desk, "FCR", 5, 17)
    issue_forecast(desk, ("A2_WX", "A2_WX_CAL"), wx=True)
    desk.tokens = False
    run(desk, "DA", 11, 15)
    publish(desk)
    alerts, beat = score(desk)
    pnl = pd.read_csv(daily.LIVE / "battery_pnl.csv").set_index("strategy")
    assert alerts == [] and (pnl["da_eur"] == 0).all() and (pnl["pnl_eur"] == pnl["fcr_eur"]).all() and (pnl["fcr_eur"] > 0).all()
    assert pnl["fcr_on_time"].all() and not pnl["da_on_time"].any()
    assert "SP-COP 0/1 days on time, PTO 0/1 days on time" in beat


def test_days_are_counted_with_misses_and_fallbacks(desk):
    run(desk, "FCR", 5, 17)
    run(desk, "DA", 10, 55)  # no weather forecast: level 2
    desk.now = at(15, 32, D + timedelta(days=1))  # no bids at all for D + 1
    alerts, beat = daily.score_job(LOG, upgrade=False)
    assert "SP-COP 1/2 days on time (1 with a fallback), PTO 1/2 days on time (1 with a fallback)" in beat
    desk.now = at(8, 0, D + timedelta(days=1))  # before its decision D + 1 is not due yet
    assert "SP-COP 1/1 days on time" in daily.score_job(LOG, upgrade=False)[1]


def test_problems_with_the_bids_never_stop_the_scores_or_the_heartbeat(desk, monkeypatch):
    both_stages(desk)
    publish(desk)
    path = daily.LIVE / "bids" / str(D) / "DA_PTO.json"
    path.write_text(path.read_text() + " ")
    alerts, beat = score(desk)
    assert len(alerts) == 1 and "battery: 2026-12-18 not settled (RuntimeError: bids/2026-12-18/DA_PTO.json changed after it was stamped)" in alerts[0]
    assert "battery bids since" in beat
    monkeypatch.setattr(daily, "read_log", lambda name="decision_log.csv", real=daily.read_log: 1 / 0 if name == daily.BID_LOG else real(name))
    alerts, beat = score(desk)
    assert len(alerts) == 1 and "battery bids not settled (ZeroDivisionError" in alerts[0] and "heartbeat" in beat


def test_perfect_foresight_below_a_strategy_is_an_alert(desk, monkeypatch):
    both_stages(desk)
    publish(desk)
    real = battery.solve_day
    monkeypatch.setattr(battery, "solve_day", lambda lam, block, pi, *a, **k: real(-np.asarray(lam), block, pi, *a, **k))
    alerts, _ = score(desk)
    assert any("perfect foresight settles at" in a for a in alerts) and any("with perfect foresight" in a for a in alerts)


# ---------------------------------------------------------------- configuration

def test_settings_are_the_decided_ones():
    live = stochastic.Config()
    assert (live.asset.p_mw, live.asset.e_mwh, live.asset.c_deg, live.asset.n_cyc, live.rule.name) == (10, 20, 10, 1.5, "de2026")
    assert live.n_scen == 50 and lb.PRIMARY in lb.STRATEGIES and set(lb.SEED) == {m for ms in lb.LADDER.values() for m in ms}
    assert decision_ts(D, "FCR") == pd.Timestamp(at(7, 30)) and decision_ts(D, "DA") == pd.Timestamp(at(11, 30))


def test_timers_run_before_the_decisions_and_leave_the_forecasts_alone():
    units = ROOT / "deploy" / "systemd"
    service = (units / "eu-bid@.service").read_text()
    for line in ("Slice=eudesk.slice", "OnFailure=eu-alert@%N.service", "TimeoutStartSec=8min", "data/.bid.lock"):
        assert line in service
    assert ".daily.lock" not in service and ".wx.lock" not in service
    for name, hours in (("bid-fcr", {"05:17,47", "06:17,47"}), ("bid-da", {"08:55", "09,10:05,15,25,35,45,55", "11:05,15,25"})):
        timer = (units / f"eu-{name}.timer").read_text()
        assert {x.split("*-*-* ")[1].removesuffix(":00 Europe/Berlin") for x in timer.splitlines() if x.startswith("OnCalendar")} == hours
        assert f"Unit=eu-bid@{name}.service" in timer
    last_fcr, last_da = at(6, 47), at(11, 25)
    assert decision_ts(D, "FCR") - last_fcr <= lb.LAST_CALL["FCR"] and decision_ts(D, "DA") - last_da <= lb.LAST_CALL["DA"]
    assert decision_ts(D, "FCR") - at(6, 17) > lb.LAST_CALL["FCR"] and decision_ts(D, "DA") - at(11, 15) > lb.NO_SOLVE
