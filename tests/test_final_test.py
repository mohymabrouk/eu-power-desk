"""The final-test command on synthetic data: what refuses it, what a rehearsal may read, the whole run, a resumed run.

The "test window" here is 20 synthetic days (with the 23-hour day and a missing price day) under a synthetic stamp in
the test's own folder; results/, data/ and the real pre-registration are never touched."""

import itertools
import json
import logging
from datetime import date, timedelta
from functools import cache, partial

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from conftest import write_ots
from eu_power_desk import battery, features, final_test, scoring, stochastic
from eu_power_desk.common import berlin_ts
from eu_power_desk.features import decision_ts, target_index, to_quarter_hours
from eu_power_desk.final_test import Arm, Run
from eu_power_desk.scoring import G21, QCOLS

ZONES = ["DE-LU", "NL"]
VALIDATION, TEST = (date(2025, 12, 1), date(2026, 3, 15)), (date(2026, 3, 16), date(2026, 4, 4))
TEST_DAYS = scoring.days_between(*TEST)
GAP = date(2026, 3, 20)  # no DE-LU price; arms that need D-1, D-2, D-3 and D-7 miss four more days
LOST = [GAP + timedelta(days=k) for k in (0, 1, 2, 3, 7)]
P = "A4_WX"  # the headline model
ERROR = {P: 3, "A4_WX_FCR": 4, "A3_WX": 6, "A4_NOCOV": 7, "A1_WX": 6, "A1": 9, "A2": 10, "A2_WX": 8, "A2_WX_FCR": 8,
         "A3_NOCOV": 8, "A0_EPF": 12, "A0": 16}  # EUR/MWh: standard deviation of each fake arm's error


@cache
def prices() -> pd.DataFrame:
    rng, out = np.random.default_rng(0), []
    for zone in ZONES:
        for d in scoring.days_between(VALIDATION[0], TEST[1]):
            ts = target_index(d)
            h = np.arange(len(ts)) / 4
            y = 70 + 35 * np.sin((h - 5) / 24 * 4 * np.pi) + rng.normal(0, 10) + rng.normal(0, 6, len(ts))
            out.append(pd.DataFrame({"zone": zone, "delivery_date": d, "event_ts": ts, "resolution_min": 15,
                                     "price_eur_mwh": np.round(y, 2),
                                     "available_ts": pd.Timestamp(berlin_ts(d - timedelta(days=1), 13))}))
    px = pd.concat(out, ignore_index=True)
    return px[~((px["zone"] == "DE-LU") & (px["delivery_date"] == GAP))]


@cache
def fcr_prices() -> pd.DataFrame:
    rng, rows = np.random.default_rng(1), []
    for d in scoring.days_between(VALIDATION[0] - timedelta(days=40), TEST[1]):
        starts = [pd.Timestamp(x) for x in battery.block_starts(d)] + [pd.Timestamp(berlin_ts(d, 24))]
        seen = pd.Timestamp(berlin_ts(d - timedelta(days=1), 8, 30))
        rows += [{"delivery_date": d, "block_start_ts": a, "block_end_ts": b, "available_ts": seen,
                  "settlement_price_eur_mw": rng.uniform(20, 60)} for a, b in zip(starts, starts[1:])]
    return pd.DataFrame(rows)


@cache
def every_forecast(name: str) -> pd.DataFrame:
    """The price itself with an error of the arm's size (30% of its variance common to the day) and bands to match; days
    without a price on D or a lag day of A1 are left out."""
    px, out = prices(), []
    whole = {z: set(g["delivery_date"]) for z, g in px.groupby("zone")}
    for (zone, d), g in px.groupby(["zone", "delivery_date"]):
        lags = [d - timedelta(days=k) for k in (1, 2, 3, 7) if d - timedelta(days=k) >= VALIDATION[0]]
        if not set(lags) <= whole[zone]:
            continue
        rng, sd = np.random.default_rng([d.toordinal(), ZONES.index(zone), list(ERROR).index(name)]), ERROR[name]
        mid = g["price_eur_mwh"].to_numpy() + sd * (0.3**0.5 * rng.normal() + 0.7**0.5 * rng.normal(size=len(g)))
        q = pd.DataFrame(mid[:, None] + sd * stats.norm.ppf(G21), columns=QCOLS)
        keys = pd.DataFrame({"model": name, "zone": zone, "delivery_date": d, "event_ts": g["event_ts"].to_numpy(),
                             "issued_ts": decision_ts(d),
                             "inputs_available_max": pd.Timestamp(berlin_ts(d - timedelta(days=2), 13))})
        out.append(pd.concat([keys, q], axis=1))
    return pd.concat(out, ignore_index=True)


def fake_forecast(name: str, days: list[date]) -> pd.DataFrame:
    fc = every_forecast(name)
    return fc[fc["delivery_date"].isin(days)].reset_index(drop=True)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """data/ with prices, FCR, weather panel and validation forecasts; every arm of the test is a fake one."""
    data, made = tmp_path / "data", []
    for module in (final_test, battery):
        monkeypatch.setattr(module, "DATA", data)
    monkeypatch.setattr(final_test, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(final_test, "setup_logging", logging.getLogger)
    monkeypatch.setattr(final_test, "HOLIDAY_COUNTRY", ZONES)  # the real command always takes every zone
    monkeypatch.setattr(scoring, "VALIDATION", VALIDATION)
    monkeypatch.setattr(scoring, "TEST", TEST)
    monkeypatch.setattr(scoring, "PREREG", tmp_path / "v1.yaml")
    monkeypatch.setattr(features, "PANEL_WEATHER", data / "features" / "panel_weather.parquet")
    monkeypatch.setattr(stochastic, "BIDS", data / "unused")
    monkeypatch.setattr(stochastic, "Config", partial(stochastic.Config, n_scen=3, n_levels=3))
    (tmp_path / "v1.yaml").write_text("status: DRAFT\n", encoding="utf-8")

    px, fcr = prices(), fcr_prices()
    days = scoring.days_between(VALIDATION[0], TEST[1])
    wx = pd.DataFrame([{"zone": z, "stage": s, "delivery_date": d, "nwp_missing": False}
                       for z in ZONES for s in ("FCR", "DA") for d in days])
    for path, table in (("entsoe/da_price", px), ("fcr/fcr_de_price", fcr), ("features/panel_weather", wx)):
        (data / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(data / f"{path}.parquet")

    def make(name):
        def run_arm(x: Run):
            made.append(name)
            assert x.prices["delivery_date"].max() == x.days[-1]
            assert x.zones == (["DE-LU"] if "_FCR" in name else ZONES)  # 07:30 forecasts: for the battery alone
            fc = fake_forecast(name, x.days)
            return fc[fc["zone"].isin(x.zones)].reset_index(drop=True)
        return run_arm

    old = final_test.ARMS
    assert set(old) == set(ERROR)
    arms = {m: Arm(old[m].stem, make(m)) for m in ERROR}
    monkeypatch.setattr(final_test, "ARMS", arms)
    (data / "forecasts").mkdir()
    for stem in {a.stem for a in arms.values()}:
        names = [m for m, a in arms.items() if a.stem == stem]
        tables = [fake_forecast(m, scoring.days_between(*VALIDATION)) for m in names]
        pd.concat(tables).to_parquet(data / "forecasts" / f"{stem}_validation.parquet")
    return {"tmp": tmp_path, "data": data, "prices": px, "made": made, "arms": arms}


def freeze(tmp_path, text: str | None = None) -> None:
    """A frozen pre-registration with the right code hashes and a synthetic Bitcoin proof, in the test's folder."""
    sha = final_test.code_hashes()["src/eu_power_desk/scoring.py"]
    text = text or f"status: FROZEN\ncode: {{file: src/eu_power_desk/scoring.py, commit: 0000000, sha256: {sha}}}\n"
    scoring.PREREG.write_text(text, encoding="utf-8")
    write_ots(scoring.PREREG)


# ---------------------------------------------------------------- what refuses the test

def test_the_test_is_refused_until_every_condition_holds(store, monkeypatch):
    monkeypatch.setattr(final_test, "execute", lambda *a: pytest.fail("the test must not start"))
    with pytest.raises(RuntimeError, match="no Bitcoin-confirmed"):  # no proof
        final_test.main([])
    write_ots(scoring.PREREG, height=None)  # submitted, not in a block
    with pytest.raises(RuntimeError, match="pending"):
        final_test.main([])
    write_ots(scoring.PREREG)  # a stamped draft must not count either
    with pytest.raises(RuntimeError, match="draft"):
        final_test.main([])
    freeze(store["tmp"], "status: FROZEN\n")
    with pytest.raises(RuntimeError, match="no code hash"):
        final_test.main([])
    freeze(store["tmp"], f"code: {{file: src/eu_power_desk/a1.py, commit: 1234567, sha256: {'0' * 64}}}\n")
    with pytest.raises(RuntimeError, match=r"differs from the pre-registration: \['src/eu_power_desk/a1.py'\]"):
        final_test.main([])
    freeze(store["tmp"])
    final_test.open_the_test()  # everything holds
    (store["tmp"] / "results").mkdir()
    (store["tmp"] / "results" / "test_v1.parquet").write_bytes(b"")
    with pytest.raises(RuntimeError, match="runs once"):
        final_test.main([])


def test_every_arm_the_test_uses_exists_and_every_arm_is_used():
    used = {*final_test.SCORED, *(m for pair in final_test.PAIRS.values() for m in pair)}
    assert {m.removesuffix("_CAL") for m in used} == set(final_test.ARMS)
    assert {m for pair in final_test.HYPOTHESES.values() for m in pair} <= set(final_test.SCORED)


def test_the_chronos_arms_get_their_own_weights_inputs_and_stage(monkeypatch):
    """The real arms: which weights, covariates and panel stage reach a3.run."""
    got = {}
    monkeypatch.setattr(final_test.a4, "load_pipeline", lambda: "Chronos-3")
    monkeypatch.setattr(final_test.a3, "run", lambda prices, days, pipe, model, with_covariates, weather, stage: (
        got.update({model: (pipe, with_covariates, weather, stage)}), None))
    run = type("Run", (), {"prices": None, "days": [], "panel": lambda self, stage="DA", weather=False: (stage, weather)})()
    for name in ("A3_NOCOV", "A3_WX", "A4_NOCOV", "A4_WX", "A4_WX_FCR"):
        final_test.ARMS[name].make(run)
    assert got == {"A3_NOCOV": (None, False, None, "DA"), "A3_WX": (None, False, ("DA", True), "DA"),
                   "A4_NOCOV": ("Chronos-3", False, None, "DA"), "A4_WX": ("Chronos-3", False, ("DA", True), "DA"),
                   "A4_WX_FCR": ("Chronos-3", False, ("FCR", True), "FCR")}


def test_settings_are_the_decided_ones():
    assert final_test.HYPOTHESES == {"H1": ("A4_WX", "A1_WX"),  # the regression gets the same weather
                                     "H2": ("A4_WX", "A3_WX"), "H3": ("A4_WX", "A4_NOCOV")}
    assert final_test.PAIRS["A4_WX"] == ("A4_WX_FCR", "A4_WX")
    assert final_test.H5 == ("SP-COP-A4_WX", "SP-COP-A1_WX")
    assert final_test.H6 == ("SP-COP-A4_WX", "DA-COP-A4_WX") and not stochastic.FAMILIES["DA-COP-"][1]  # against FCR = 0
    cfg = stochastic.Config()
    assert (cfg.asset.c_deg, cfg.asset.n_cyc, cfg.n_scen) == (10, 1.5, 50)
    assert decision_ts(date(2026, 3, 2), "FCR") == pd.Timestamp("2026-03-01 07:30", tz="Europe/Berlin")


# ---------------------------------------------------------------- what a rehearsal may read

def run_of(store, first, last, rehearsal=True) -> Run:
    return Run(scoring.days_between(first, last), ZONES, store["data"] / "run", store["tmp"] / "out", 1, rehearsal)


def test_rehearsal_days_must_be_validation_days_even_after_the_stamp(store):
    freeze(store["tmp"])  # the lock is open: a rehearsal still may not go there
    for first in ("2026-03-10", "2026-03-16", "2025-11-20"):
        with pytest.raises(RuntimeError, match="is not inside"):
            final_test.main(["--rehearse", "--first", first, "--days", "14"])
    for args in (["--days", "14"], ["--zones", "NL"], ["--rehearse", "--days", "13"]):
        with pytest.raises(SystemExit):
            final_test.main(args)


def test_every_table_is_cut_at_the_last_day(store):
    run = run_of(store, date(2026, 2, 20), date(2026, 3, 5))
    assert run.prices["delivery_date"].max() == date(2026, 3, 5)
    assert run.stored("A1")["delivery_date"].max() == date(2026, 2, 19)
    with pytest.raises(RuntimeError, match="after the last day"):
        run.checked(store["prices"])
    with pytest.raises(RuntimeError, match="is not inside"):
        run_of(store, *TEST)
    with pytest.raises(RuntimeError, match="pre-registration"):  # and the real run needs the stamp
        run_of(store, *TEST, rehearsal=False)


def test_rehearsal_runs_the_whole_command_and_ignores_later_prices(store, monkeypatch, caplog):
    """The prices after the last rehearsed day are poisoned: nothing may notice."""
    caplog.set_level(logging.INFO)
    px, (first, last) = store["prices"], (date(2026, 3, 2), date(2026, 3, 15))
    px.assign(price_eur_mwh=px["price_eur_mwh"].where(px["delivery_date"] <= last, 3999.0)).to_parquet(
        store["data"] / "entsoe" / "da_price.parquet")
    cal = [fake_forecast(m, scoring.days_between(*VALIDATION)).assign(model=f"{m}_CAL")
           for m in ("A2", "A2_WX", "A2_WX_FCR")]
    pd.concat(cal).to_parquet(store["data"] / "forecasts" / "recal_validation.parquet")
    final_test.main(["--rehearse", "--first", str(first), "--days", "14", "--workers", "1"])

    folder = store["data"] / "rehearsal" / f"{first}_{last}_all"
    out = pd.read_parquet(folder / "results" / "test_v1.parquet").set_index(
        ["table", "zone", "model", "vs", "item", "metric"])["value"]
    assert not (store["tmp"] / "results").exists()
    text = (folder / "results" / "test_v1.log").read_text()
    assert "REHEARSAL" in text
    distance = json.loads(text.split("stored validation forecasts, EUR/MWh: ")[1].split("\n")[0])
    assert distance["A1"] == distance["A0"] == distance["A4_WX_FCR"] == 0 and distance["A2_WX_CAL"] > 0  # stored: raw
    days = scoring.days_between(first, last)
    for zone in ZONES:
        loss = scoring.daily_losses(scoring.score(fake_forecast("A1_WX", days), px))
        mean = loss.loc[loss["zone"] == zone, "loss"].mean()
        assert out["scores", zone, "A1_WX", "", "", "crps"] == pytest.approx(mean)
    assert 0 < out["battery", "", "PF", "", "", "eur_per_mw_day"] < 1500  # 3999 EUR/MWh would give far more


# ---------------------------------------------------------------- the whole run on the (synthetic) test window

@pytest.fixture
def opened(store, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    freeze(store["tmp"])
    return store


def test_whole_test_run(opened, monkeypatch, caplog):
    """A crash before the results, the same command again, the results, and no second run."""
    tmp, made = opened["tmp"], opened["made"]
    with monkeypatch.context() as m:
        m.setattr(scoring, "benjamini_hochberg", lambda p: 1 / 0)  # the last step of the scoring
        with pytest.raises(ZeroDivisionError):
            final_test.main(["--workers", "1"])
    assert sorted(made) == sorted(ERROR) and not (tmp / "results").exists()
    assert "REPORT" not in caplog.text and "CRPS" not in caplog.text  # no score is shown before the results are written
    final_test.main(["--workers", "1"])
    assert len(made) == len(ERROR)  # nothing finished was made again
    assert "resuming, changed since the first start: none" in caplog.text
    with pytest.raises(RuntimeError, match="runs once"):
        final_test.main([])

    out = pd.read_parquet(tmp / "results" / "test_v1.parquet")
    assert "REPORT FINAL TEST" in caplog.text
    assert "eu_power_desk.stamp results/test_v1.parquet results/test_v1.log" in caplog.text
    assert list(out.columns) == ["table", "zone", "model", "vs", "item", "metric", "value"]
    assert {"scores", "H1", "H2", "H3", "H4", "H5", "H6", "secondary", "mcs", "crps_by_period", "pit", "battery",
            "battery_differences", "kendall", "energy_score", "checks"} == set(out["table"])
    value = out.set_index(["table", "zone", "model", "vs", "item", "metric"])["value"]
    assert value.index.is_unique

    # H1 again from the forecasts themselves, with the days the gap costs
    px, z = opened["prices"], {}
    for name in (P, "A1_WX"):
        fc = fake_forecast(name, TEST_DAYS)
        day = scoring.daily_losses(scoring.score(fc, px))
        z[name] = day.pivot(index="delivery_date", columns="zone", values="loss")
        assert sorted(set(TEST_DAYS) - set(z[name]["DE-LU"].dropna().index)) == LOST
    p = {zone: scoring.ewc_test(*(z[m][zone].dropna() for m in ("A1_WX", P))) for zone in ZONES}
    pooled = scoring.ewc_test(*(z[m].dropna().mean(axis=1) for m in ("A1_WX", P)))
    assert [p["DE-LU"]["T"], p["NL"]["T"], pooled["T"]] == [15, 20, 15]
    for zone, test in {**p, "POOLED": pooled}.items():
        assert value["H1", zone, P, "A1_WX", "", "p_better"] == pytest.approx(test["p_b_better"])
        assert value["H1", zone, P, "A1_WX", "", "T"] == test["T"]
        assert value["H1", zone, P, "A1_WX", "", "reject"] == 1  # half the error: found even on 15 days
    holm = scoring.holm([p[zone]["p_b_better"] for zone in ZONES])
    np.testing.assert_allclose([value["H1", zone, P, "A1_WX", "", "p_holm"] for zone in ZONES], holm)
    assert [value["scores", z, "A0", "", "", "days"] for z in ("DE-LU", "NL", "POOLED")] == [15, 20, 15]
    assert value["crps_by_period", "NL", P, "", "clock-change days", "days"] == 1  # 2026-03-29, 92 quarter-hours
    both = fake_forecast(P, TEST_DAYS).merge(px, on=["zone", "delivery_date", "event_ts"])
    both = both[both["delivery_date"].isin(z[P]["DE-LU"].dropna().index) | (both["zone"] == "NL")]
    off = pd.DataFrame({k: both["price_eur_mwh"].between(both[lo], both[hi]) - nominal
                        for k, lo, hi, nominal in (("PI80", "q10", "q90", 0.8), ("PI90", "q05", "q95", 0.9))})
    off = off.groupby(both["zone"]).mean()
    for zone, k in itertools.product(ZONES, off):
        assert value["H4", zone, P, "", "", f"off_{k}"] == pytest.approx(off.loc[zone, k])
    within = (off.abs() <= 0.03).all(axis=1).sum()
    assert value["H4", "ALL", P, "", "", "within"] == within
    assert value["H4", "ALL", P, "", "", "reject"] == (within == 2)  # 8 of 10 zones: here both

    # battery: H5 and H6 again from the daily P&L, and the checks
    daily = pd.read_parquet(opened["data"] / "forecasts" / "test_v1" / "battery_daily.parquet")
    pnl = daily[daily["status"] == "ok"].pivot(index="delivery_date", columns="arm", values="pnl_eur").dropna() / 10
    assert len(pnl) == 15
    for h, a, b in (("H5", f"SP-COP-{P}", "SP-COP-A1_WX"), ("H6", f"SP-COP-{P}", f"DA-COP-{P}")):
        x = pnl[a] - pnl[b]
        lo, hi = scoring.block_bootstrap_ci(x, np.ones(len(x)))
        got = [value[h, "", a, b, "", m] for m in ("diff_eur_mw_day", "ci_lo", "ci_hi", "reject")]
        np.testing.assert_allclose(got, [x.mean(), lo, hi, lo > 0])
    assert value["H6", "", f"SP-COP-{P}", f"DA-COP-{P}", "", "reject"] == 1  # FCR pays 20-60 EUR/MW per block
    assert (value["checks"] == 0).all()

    # secondary: Benjamini-Hochberg over every p-value in the table
    second = out[out["table"] == "secondary"].pivot(index=["item", "zone", "model", "vs"], columns="metric",
                                                    values="value")
    assert len(second) == 9 + 8 + 3 + 1 + 2  # GW 3 x (2 zones + pooled); DM P vs 8 others; weather 3; H6; energy 2
    assert second["p"].notna().all()  # so SP-COP's scenarios are not SP-IND's
    np.testing.assert_allclose(second["p_bh"], scoring.benjamini_hochberg(second["p"]))

    # nothing private: no price, no day's value, no arm that gives the FCR price away
    log = (tmp / "results" / "test_v1.log").read_text()
    assert "FCR-MAX" not in set(out["model"]) | set(out["vs"]) and "FCR-MAX" not in log
    assert not out["item"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").any()
    assert not out["metric"].str.contains("price|settlement|fcr_eur|da_eur|event_ts").any()
    assert "price_eur_mwh" not in log and "settlement_price" not in log


def test_a_forecast_missing_without_a_reason_stops_the_run(opened, monkeypatch):
    broken = dict(opened["arms"])
    make = broken["A1"].make

    def lazy(x):
        fc = make(x)
        return fc[~((fc["zone"] == "NL") & (fc["delivery_date"] == date(2026, 3, 18)))]

    monkeypatch.setattr(final_test, "ARMS", broken | {"A1": Arm("a1", lazy)})
    with pytest.raises(SystemExit, match="A1: forecast contract failed: 1 zone-days without a forecast and"):
        final_test.main(["--workers", "1"])
    assert not (opened["data"] / "forecasts" / "test_v1" / "A1.parquet").exists()  # a broken table is not kept


@pytest.mark.parametrize("what", ["prices", "weather", "history"])
def test_incomplete_inputs_stop_the_run_before_any_forecast(opened, what):
    data = opened["data"]
    if what == "prices":
        px = opened["prices"]
        px[px["delivery_date"] < TEST[1]].to_parquet(data / "entsoe" / "da_price.parquet")
    elif what == "weather":
        wx = pd.read_parquet(features.PANEL_WEATHER)
        wx.assign(nwp_missing=wx["delivery_date"] > date(2026, 4, 1)).to_parquet(features.PANEL_WEATHER)
    else:
        a2 = pd.read_parquet(data / "forecasts" / "a2_weather_validation.parquet")
        a2[a2["delivery_date"] < date(2026, 3, 1)].to_parquet(data / "forecasts" / "a2_weather_validation.parquet")
    with pytest.raises(SystemExit, match="not started: .*" + {"history": "A2_WX has stored forecasts"}.get(what, what)):
        final_test.main(["--workers", "1"])
    assert opened["made"] == []


# ---------------------------------------------------------------- pieces

def test_scenarios_are_those_the_bids_were_optimised_on(opened):
    """Settling a saved bid on them gives back the value the solver reported."""
    days, px = [date(2026, 3, 29)], opened["prices"]  # the 23-hour day
    de = px[px["zone"] == "DE-LU"]
    fcr = pd.read_parquet(opened["data"] / "fcr" / "fcr_de_price.parquet")
    fc = fake_forecast(P, scoring.days_between(VALIDATION[0], days[0]))
    jobs, _ = stochastic.make_jobs(de, fcr, fc[fc["zone"] == "DE-LU"], days, {f"SP-COP-{P}": ("SP-COP-", P, P)},
                                   stochastic.Config())
    bid = stochastic.solve_job(jobs[0])
    paths, w = final_test.scenarios(jobs[0])
    assert paths.shape == (3, 92) and w.sum() == pytest.approx(1)
    blocks = fcr[fcr["delivery_date"] == days[0]].assign(settlement_price_eur_mw=jobs[0]["pi"])
    cfg, real = jobs[0]["cfg"], stochastic.read_bid(bid)[1]
    ts = target_index(days[0])
    value = [stochastic.settle(real, pd.Series(x, index=ts), blocks, cfg.asset, cfg.rule)[1]["pnl_eur"] for x in paths]
    assert w @ value == pytest.approx(bid["obj_exante_eur"])


def test_periods_and_pooled_losses():
    got = final_test.periods(scoring.days_between(date(2026, 5, 31), date(2026, 6, 1)))
    assert list(got) == ["2026-05", "2026-06", "Mar-May", "Jun-Nov", "before the ECMWF packing change"]
    assert got["Mar-May"] == [date(2026, 5, 31)]
    days = [date(2026, 1, 1), date(2026, 1, 2)]
    daily = pd.DataFrame([("M", "A", days[0], 1.0), ("M", "B", days[0], 3.0), ("M", "A", days[1], 5.0)],
                         columns=["model", "zone", "delivery_date", "loss"])
    losses = final_test.wide_losses(daily)
    assert losses["POOLED"]["M"].to_dict() == {days[0]: 2.0}  # a day counts only if every zone has it
    assert losses["A"]["M"].to_dict() == dict(zip(days, [1.0, 5.0]))


def test_quarter_hours_of_the_gap_are_really_missing(store):
    lam = to_quarter_hours(store["prices"].query("zone == 'DE-LU'")).set_index("event_ts")["price_eur_mwh"]
    assert lam.reindex(target_index(GAP)).isna().all() and lam.reindex(target_index(date(2026, 3, 29))).notna().all()
