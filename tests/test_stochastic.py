"""Copula scenarios, bid-curve MILP and the two-stage arms on synthetic inputs (quant-dev spec sections 3 and 5).
No real prices or FCR results."""

import json
from dataclasses import replace
from datetime import date, timedelta
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from eu_power_desk import battery, settle, stochastic
from eu_power_desk.common import berlin_ts
from eu_power_desk.features import decision_ts, slots, target_index
from eu_power_desk.scoring import G21, QCOLS
from eu_power_desk.settle import Asset
from eu_power_desk.stochastic import Config
from test_battery import make_fcr, random_day, toy


def curves(lam, w, block, pi, cfg=Config(), r_fixed=None):
    """Solve on these scenarios with the arms' own price levels: (levels, solution)."""
    lam = np.round(np.atleast_2d(lam), 2)
    grid = stochastic.price_grid(lam, np.asarray(w, dtype=float), cfg.n_levels)
    sol = stochastic.solve_curves(lam, w, grid, block, pi, cfg, r_fixed)
    assert sol.status == "optimal"
    return grid, sol


def settled(grid, sol, lam, block, pi, cfg):
    ts, fcr = toy(lam, block, pi)
    bid = stochastic.curve_bid(ts[0].date(), ts, fcr["block_start_ts"], grid, sol.r, sol.sell, sol.buy)
    return settle.settle(bid, pd.Series(np.asarray(lam, dtype=float), index=ts), fcr, cfg.asset, cfg.rule)[1]


def random_scenarios(rng, s, n_max=32):
    lam, block, pi, asset, rule = random_day(rng, n_max)
    lam = np.round(lam + rng.normal(0, 30, (s, 1)) + rng.normal(0, 25, (s, len(lam))), 2)
    return lam, rng.dirichlet(np.ones(s)), block, pi, Config(asset=asset, rule=rule, mip_gap=1e-7)


# ---------------------------------------------------------------- the stochastic MILP

def test_one_scenario_equal_to_the_truth_is_perfect_foresight():
    rng = np.random.default_rng(1)
    for _ in range(25):
        lam, block, pi, asset, rule = random_day(rng)
        cfg = Config(asset=asset, rule=rule, mip_gap=0)
        pf = battery.solve_day(lam, block, pi, asset, rule)
        grid, sol = curves(lam, [1.0], block, pi, cfg)
        assert sol.objective == pytest.approx(pf.objective, abs=1e-5)
        tot = settled(grid, sol, lam, block, pi, cfg)
        assert tot["pnl_eur"] == pytest.approx(pf.objective, abs=1e-5) and tot["violations"] == ""


def test_identical_scenarios_give_the_deterministic_schedule():
    rng = np.random.default_rng(2)
    for _ in range(10):
        lam, block, pi, asset, rule = random_day(rng)
        cfg = Config(asset=asset, rule=rule, mip_gap=0)
        det = battery.solve_day(lam, block, pi, asset, rule)
        grid, sol = curves(np.tile(lam, (7, 1)), np.full(7, 1 / 7), block, pi, cfg)
        assert sol.objective == pytest.approx(det.objective, abs=1e-5)
        ts, fcr = toy(lam, block, pi)
        bid = stochastic.curve_bid(ts[0].date(), ts, fcr["block_start_ts"], grid, sol.r, sol.sell, sol.buy)
        assert bid.da["limit_eur_mwh"].isna().all()  # nothing to hedge: price-independent orders only
        other = settled(grid, sol, lam + rng.normal(0, 50, len(lam)), block, pi, cfg)
        assert other["violations"] == ""  # so the schedule is delivered whatever the price


def test_expected_value_beats_every_schedule_on_the_same_scenarios():
    # A schedule is a curve with price-independent orders only, so the curves can never be worth less (ex ante).
    rng = np.random.default_rng(3)
    better = 0
    for _ in range(12):
        lam, w, block, pi, cfg = random_scenarios(rng, 8)
        grid, sol = curves(lam, w, block, pi, cfg)
        for point in (w @ lam, np.median(lam, axis=0)):
            det = battery.solve_day(point, block, pi, cfg.asset, cfg.rule)
            value = w @ ((lam - cfg.asset.c_deg) @ det.d - (lam + cfg.asset.c_deg) @ det.c) / 4 + pi @ det.r
            assert sol.objective >= value - 1e-4 * abs(value) - 1e-6
            better += sol.objective > value + 1
    assert better > 12  # and usually they are worth more


def test_ex_ante_identity_and_feasibility_in_every_scenario():
    rng = np.random.default_rng(4)
    for _ in range(10):
        lam, w, block, pi, cfg = random_scenarios(rng, 6)
        grid, sol = curves(lam, w, block, pi, cfg)
        tot = [settled(grid, sol, x, block, pi, cfg) for x in lam]
        assert all(t["violations"] == "" and t["curtailed_mwh"] == 0 for t in tot)
        assert w @ [t["pnl_eur"] for t in tot] == pytest.approx(sol.objective, abs=1e-5)
        fixed = stochastic.solve_curves(lam, w, grid, block, pi, cfg, r_fixed=sol.r)  # stage 2 at stage 1's FCR
        assert fixed.objective == pytest.approx(sol.objective, rel=1e-6) and (fixed.r == sol.r).all()


def test_price_independent_bids_are_the_deterministic_schedule_on_the_mean():
    # Two levels (-inf, +inf) leave only orders that always clear; the spec says this is optimising on the mean.
    rng = np.random.default_rng(12)
    for _ in range(8):
        lam, w, block, pi, cfg = random_scenarios(rng, 6)
        _, sol = curves(lam, w, block, pi, replace(cfg, n_levels=2))
        det = battery.solve_day(w @ lam, block, pi, cfg.asset, cfg.rule)
        assert sol.objective == pytest.approx(det.objective, abs=1e-4)


def negative_price_day():
    # Deep negative prices, free cycling, a small battery: without binaries the curves clear both sides to burn energy.
    lam = np.round(np.random.default_rng(5).normal(-60, 25, (5, 12)), 2)
    return lam, np.full(5, 0.2), np.zeros(12, dtype=int), [0.0], Config(asset=Asset(e_mwh=10, c_deg=0), mip_gap=1e-7)


def test_curves_are_monotone_and_never_clear_both_sides():
    rng = np.random.default_rng(6)
    cases = [negative_price_day(), *(random_scenarios(rng, 6) for _ in range(6))]
    for i, (lam, w, block, pi, cfg) in enumerate(cases):
        grid, sol = curves(lam, w, block, pi, cfg)
        assert (sol.sell >= 0).all() and (sol.buy >= 0).all() and not len(stochastic.crossing(sol.sell, sol.buy))
        assert i or (sol.rounds > 1 and sol.n_z > 0)  # the first case needs the binaries
        n = lam.shape[1]
        ts, fcr = toy(lam[0], block, pi)
        bid = stochastic.curve_bid(ts[0].date(), ts, fcr["block_start_ts"], grid, sol.r, sol.sell, sol.buy)
        sweep = np.unique(np.r_[-500, 4000, np.round(grid[1:-1].ravel(), 2), np.round(grid[1:-1].ravel() - 0.01, 2)])
        net = []
        for price in sweep:
            sell, buy = settle.clear(bid.da, pd.Series(np.full(n, price), index=ts))
            assert (np.minimum(sell, buy) == 0).all()
            assert (np.maximum(sell, buy) + sol.r[block] <= cfg.asset.p_mw + 1e-6).all()  # power at any price
            net.append(sell - buy)
        assert (np.diff(net, axis=0) >= -1e-9).all()  # a higher price never sells less


def test_lazy_binaries_give_the_full_milp_optimum(monkeypatch):
    lam, w, block, pi, cfg = negative_price_day()
    lazy = curves(lam, w, block, pi, cfg)[1]
    real = stochastic.crossing
    monkeypatch.setattr(stochastic, "crossing", lambda sell, buy: np.arange(len(sell)))  # binaries everywhere
    full = curves(lam, w, block, pi, cfg)[1]
    monkeypatch.setattr(stochastic, "crossing", lambda sell, buy: np.array([], dtype=int))  # nowhere
    relaxed = curves(lam, w, block, pi, cfg)[1]
    assert full.n_z == 12 and lazy.objective == pytest.approx(full.objective, abs=1e-4)
    assert relaxed.objective > full.objective + 1 and len(real(relaxed.sell, relaxed.buy))


def test_a_curve_settled_by_hand():
    # Sell 2 MW at any price and 3 MW more from 90; buy 4 MW below 50 (limit 49.99). 10 MW / 20 MWh, no FCR, phi 100.
    cfg = Config(asset=Asset(c_deg=10, soc_end=0.05))
    grid = np.array([[-np.inf] * 4, [50.0] * 4, [90.0] * 4, [np.inf] * 4])
    sell, buy = np.zeros((4, 4)), np.zeros((4, 4))
    sell[:2] = [2, 0, 3, 0]
    buy[2:, 1] = 4
    lam = [90.0, 89.99, 49.99, 50.0]  # 5 MW, 2 MW, buy 4 MW, nothing
    ts, fcr = toy(lam, [0] * 4, [20.0])
    bid = stochastic.curve_bid(ts[0].date(), ts, fcr["block_start_ts"], grid, [0], sell, buy)
    assert bid.da["limit_eur_mwh"].isna().sum() == 2
    assert (bid.da.loc[bid.da["buy_mw"] > 0, "limit_eur_mwh"] == 49.99).all()
    _, tot = settle.settle(bid, pd.Series(lam, index=ts), fcr, cfg.asset, cfg.rule)
    assert tot["da_eur"] == pytest.approx((5 * 90 + 2 * 89.99 - 4 * 49.99) / 4)
    assert tot["degr_eur"] == pytest.approx(-10 * (5 + 2 + 4) / 4) and tot["curtail_eur"] == 0
    assert tot["soc_end_mwh"] == pytest.approx(10 + (4 * 0.95 - 7 / 0.95) / 4) and tot["violations"] == ""


# ---------------------------------------------------------------- price levels, scenario reduction

def test_price_levels_cut_the_scenarios_into_equal_groups():
    lam = np.random.default_rng(7).permuted(np.tile(np.arange(70.0)[:, None], (1, 5)), axis=0)
    grid = stochastic.price_grid(lam, np.full(70, 1 / 70), 8)
    assert (grid[0] == -np.inf).all() and (grid[-1] == np.inf).all() and (np.diff(grid[1:-1], axis=0) > 0).all()
    share = [(lam >= g).mean(axis=0) for g in grid]
    assert np.allclose(share, 1 - np.arange(8)[:, None] / 7)
    one_heavy = stochastic.price_grid(np.array([[10.0], [20.0], [30.0]]), np.array([0.1, 0.8, 0.1]), 4)
    assert one_heavy[:, 0].tolist() == [-np.inf, 25.0, 25.0, np.inf]  # both thirds fall on the heavy scenario


def transport_cost(dist, kept):
    return dist[:, list(kept)].min(axis=1).mean()


def test_fast_forward_selection_against_brute_force():
    rng = np.random.default_rng(8)
    for _ in range(20):
        paths = rng.normal(0, 1, (9, 3))
        dist = np.linalg.norm(paths[:, None] - paths[None], axis=2)
        kept, w = stochastic.fast_forward(paths, 3)
        for i in range(3):  # each step is the best single addition
            costs = [transport_cost(dist, [*kept[:i], j]) if j not in kept[:i] else np.inf for j in range(9)]
            assert kept[i] == np.argmin(costs)
        assert w.sum() == pytest.approx(1) and (w >= 1 / 9 - 1e-12).all()
        best = min(transport_cost(dist, c) for c in combinations(range(9), 3))
        assert best <= transport_cost(dist, kept) + 1e-12 <= 1.5 * best  # greedy, so not always the optimum
    centres = np.repeat([[0.0, 0], [100, 0], [0, 100]], [5, 3, 2], axis=0)
    paths = centres + rng.normal(0, 0.1, (10, 2))  # three clear groups: greedy finds one path of each
    dist = np.linalg.norm(paths[:, None] - paths[None], axis=2)
    kept, w = stochastic.fast_forward(paths, 3)
    assert transport_cost(dist, kept) <= 1.05 * min(transport_cost(dist, c) for c in combinations(range(10), 3))
    assert sorted(w.round(9)) == [0.2, 0.3, 0.5]
    every, w = stochastic.fast_forward(paths, 10)
    assert every.tolist() == list(range(10)) and np.allclose(w, 0.1)


# ---------------------------------------------------------------- copula

def quantiles(centre, spread):
    """n x 21 quantiles of N(centre, spread)."""
    return np.asarray(centre)[:, None] + np.asarray(spread)[:, None] * norm.ppf(G21)


def test_scenario_marginals_match_the_quantiles():
    rng = np.random.default_rng(9)
    q = quantiles(rng.normal(80, 30, 96), rng.uniform(5, 40, 96))
    r = 0.9 ** np.abs(np.subtract.outer(np.arange(96), np.arange(96)))
    paths = stochastic.draw_paths(q, np.arange(96), r, seed=1, n_paths=40_000)
    inner = np.quantile(paths, G21[1:-1], axis=0).T
    assert np.abs((inner - q[:, 1:-1]) / (q[:, 12:13] - q[:, 8:9])).max() < 0.15  # in units of the q40-q60 width
    assert paths.min(axis=0) == pytest.approx(q[:, 0], abs=0.006)
    assert paths.max(axis=0) == pytest.approx(q[:, -1], abs=0.006)
    z = norm.ppf(np.column_stack([np.interp(paths[:, t], q[t], G21) for t in (0, 1, 10)]))
    assert np.corrcoef(z.T)[0, 1:] == pytest.approx([0.9, 0.9 ** 10], abs=0.02)  # and the dependence is r's


def test_correlation_is_recovered_on_autoregressive_scores():
    rng, truth = np.random.default_rng(10), 0.95 ** np.abs(np.subtract.outer(np.arange(96), np.arange(96)))
    z = rng.standard_normal((1000, 96)) @ np.linalg.cholesky(truth).T
    assert np.abs(stochastic.correlation(z) - truth).mean() < 0.03
    assert np.abs(stochastic.correlation(5 * z[:200] + 3) - truth).mean() < 0.07  # biased, too wide scores: no effect
    few = stochastic.correlation(z[:60])  # fewer days than slots: shrinkage keeps it positive definite
    assert np.allclose(np.diag(few), 1) and np.linalg.eigvalsh(few)[0] > 0
    assert few[0, 1] > 0.8 and abs(few[0, 95]) < 0.35
    clipped = stochastic.correlation(np.clip(1.4 * z, norm.ppf(0.01), norm.ppf(0.99)))  # flat tails: 10% of z clamped
    assert np.abs(clipped - truth).mean() < 0.04


def test_pit_scores_are_z_of_the_price_with_flat_tails():
    days = [date(2025, 10, 25), date(2025, 10, 26), date(2025, 10, 27)]  # the middle one has 100 quarter-hours
    fc, lam = [], []
    for d in days:
        ts = target_index(d)
        q = quantiles(np.full(len(ts), 50.0), np.full(len(ts), 10.0))
        fc.append(pd.DataFrame(q, columns=QCOLS).assign(delivery_date=d, event_ts=ts))
        x = np.full(len(ts), 50.0)
        x[:3] = [-400, 900, q[0, 15]]  # below q01, above q99, exactly q75
        lam.append(pd.Series(x, index=ts))
    z = stochastic.pit_scores(pd.concat(fc), pd.concat(lam))
    assert list(z.index) == [days[0], days[2]] and z.shape == (2, 96)
    assert z.iloc[0, :4].to_numpy() == pytest.approx([norm.ppf(0.01), norm.ppf(0.99), norm.ppf(0.75), 0.0])
    gap = pd.concat(lam)
    gap.iloc[5] = np.nan
    assert list(stochastic.pit_scores(pd.concat(fc), gap).index) == [days[2]]  # a day with a missing price is left out


def test_history_prefers_native_quarter_hours_and_public_prices(monkeypatch):
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 5)
    days = [date(2025, 9, 25) + timedelta(days=i) for i in range(12)]  # 6 hourly days, then 15-min ones
    z = pd.DataFrame(np.arange(12.0)[:, None] * np.ones(96), index=days)
    info = pd.DataFrame({"available_ts": [pd.Timestamp(berlin_ts(d - timedelta(days=1), 13)) for d in days],
                         "resolution_min": [60] * 6 + [15] * 6}, index=days)
    for stage in ("FCR", "DA"):
        assert list(stochastic.history(z, info, date(2025, 10, 3), stage).index) == days[3:8]  # topped up with hourly
        assert list(stochastic.history(z, info, date(2025, 10, 7), stage).index) == days[6:]  # enough 15-min days
        # 10-06's own price is public only after both decisions for 10-06: the newest label is 10-05
        assert stochastic.history(z, info, date(2025, 10, 6), stage).index[-1] == date(2025, 10, 5)
    late = info.copy()
    late.loc[date(2025, 10, 5), "available_ts"] = decision_ts(date(2025, 10, 6), "FCR")  # not strictly before 07:30
    assert stochastic.history(z, late, date(2025, 10, 6), "FCR").index[-1] == date(2025, 10, 4)
    assert stochastic.history(z, late, date(2025, 10, 6), "DA").index[-1] == date(2025, 10, 5)


# ---------------------------------------------------------------- arms, point-in-time inputs, runs

DAYS = [date(2025, 12, 1), date(2025, 12, 2)]
CFG = Config(n_scen=8)


def synthetic_inputs(days, n_history=12, models=("M1", "M2"), seed=11):
    """Prices, FCR results and quantile forecasts for n_history days before days[0] and for days."""
    rng = np.random.default_rng(seed)
    prices, fc = [], []
    for d in [days[0] - timedelta(days=k) for k in range(n_history, 0, -1)] + list(days):
        ts = target_index(d)
        x = np.arange(len(ts))
        centre = 80 + 50 * np.sin(x / 8)
        noise = np.convolve(rng.normal(0, 8, len(ts) + 7), np.ones(8), "valid") / 8 ** 0.5
        lam = np.round(centre + noise, 2)
        prices.append(pd.DataFrame({"delivery_date": d, "event_ts": ts, "resolution_min": 15, "price_eur_mwh": lam,
                                    "available_ts": pd.Timestamp(berlin_ts(d - timedelta(days=1), 13))}))
        for i, m in enumerate(models):
            q = quantiles(centre + 4 * i, np.full(len(ts), 10.0 + 3 * i))
            fc.append(pd.DataFrame(q, columns=QCOLS).assign(
                model=m, delivery_date=d, event_ts=ts,
                inputs_available_max=pd.Timestamp(berlin_ts(d - timedelta(days=2), 13))))
    fcr = make_fcr(days[0] - timedelta(days=35), days[-1], lambda day, b: 20 + 5 * b + rng.uniform(0, 30))
    return pd.concat(prices, ignore_index=True), fcr, pd.concat(fc, ignore_index=True)


@pytest.fixture
def small(monkeypatch, tmp_path):
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 10)
    monkeypatch.setattr(stochastic, "BIDS", tmp_path / "bids")
    return synthetic_inputs(DAYS)


def test_no_look_ahead(small):
    prices, fcr, fc = small
    arms = {"SP-COP-X": ("SP-COP-", "M1", "M2"), "DA-COP-X": ("DA-COP-", "M1", "M2")}
    d = DAYS[0]

    def keys(p=prices, f=fcr, q=fc):  # a job holds all a decision can read, and its key is a hash of it
        return {j["arm"]: j["key"] for j in stochastic.make_jobs(p, f, q, [d], arms, CFG)[0]}

    base = keys()
    poison = prices.assign(price_eur_mwh=prices["price_eur_mwh"].where(prices["delivery_date"] < d, 9999.0))
    later = fc.copy()
    later.loc[later["delivery_date"] > d, QCOLS] = 9999.0
    results = fcr.copy()  # results for d and for d - 1's block prices are known at 08:30 the day before each
    results.loc[results["delivery_date"] >= d, "settlement_price_eur_mw"] = 9999.0
    assert keys(p=poison, f=results, q=later) == base
    yesterday = prices.assign(price_eur_mwh=prices["price_eur_mwh"].where(
        prices["delivery_date"] != d - timedelta(days=1), 30.0))
    assert set(keys(p=yesterday).values()).isdisjoint(base.values())  # public 13:00 on D-2: used by both stages


def test_each_stage_refuses_a_forecast_with_late_inputs(small):
    prices, fcr, fc = small
    at_9 = [pd.Timestamp(berlin_ts(d - timedelta(days=1), 9)) for d in fc["delivery_date"]]
    late = fc.assign(inputs_available_max=np.where(fc["model"] == "M2", at_9, fc["inputs_available_max"]))
    late["inputs_available_max"] = pd.to_datetime(late["inputs_available_max"], utc=True)
    jobs, skipped = stochastic.make_jobs(prices, fcr, late, DAYS, {"a": ("SP-COP-", "M1", "M2")}, CFG)
    assert len(jobs) == 2 and not skipped  # 09:00 is before the DA decision
    with pytest.raises(RuntimeError, match="not before the FCR decision"):
        stochastic.make_jobs(prices, fcr, late, DAYS, {"a": ("SP-COP-", "M2", "M2")}, CFG)
    too_late = late.assign(inputs_available_max=late["inputs_available_max"] + pd.Timedelta(hours=2.5))
    with pytest.raises(RuntimeError, match="not before the DA decision"):
        stochastic.make_jobs(prices, fcr, too_late, DAYS, {"a": ("DA-COP-", "M1", "M2")}, CFG)
    with pytest.raises(RuntimeError, match="pre-registration"):
        stochastic.make_jobs(prices, fcr, fc, [date(2026, 3, 5)], {"a": ("SP-COP-", "M1", "M1")}, CFG)
    with pytest.raises(ValueError, match="no forecasts of"):
        stochastic.make_jobs(prices, fcr, fc, DAYS, {"a": ("SP-COP-", "M1", "M9")}, CFG)


def test_families_differ_only_in_dependence_and_fcr(small, monkeypatch):
    prices, fcr, fc = small
    seen = []
    real = stochastic.draw_paths

    def spy(q, slot, r, seed, n_paths=stochastic.N_PATHS):
        seen.append((tuple(seed), np.array_equal(r, np.eye(96))))
        return real(q, slot, r, seed, n_paths)

    monkeypatch.setattr(stochastic, "draw_paths", spy)
    arms = {"SP-COP-X": ("SP-COP-", "M1", "M2"), "SP-IND-X": ("SP-IND-", "M1", "M2"),
            "DA-COP-X": ("DA-COP-", "M1", "M2"), "SP-COP-Y": ("SP-COP-", "M2", "M2")}
    jobs, _ = stochastic.make_jobs(prices, fcr, fc, DAYS[:1], arms, CFG)
    bids = {a["arm"]: a for a in stochastic.solve_all(jobs, 1)}
    n = DAYS[0].toordinal()
    assert seen == [((n, 0), False), ((n, 1), False), ((n, 0), True), ((n, 1), True), ((n, 1), False),
                    ((n, 0), False), ((n, 1), False)]  # common random numbers: (day, stage) only
    assert bids["DA-COP-X"]["r"] == [0] * 6 and sum(bids["SP-COP-X"]["r"]) > 0
    for a in bids.values():
        assert a["identity_err_eur"] < 1e-6 and a["scenarios_infeasible"] == 0
        assert [s["stage"] for s in a["stages"]] == (["DA"] if a["arm"].startswith("DA-COP") else ["FCR", "DA"])


def test_a_solved_day_is_not_solved_again(small, monkeypatch):
    prices, fcr, fc = small
    jobs, _ = stochastic.make_jobs(prices, fcr, fc, DAYS, {"a": ("SP-COP-", "M1", "M1")}, CFG)
    first = stochastic.solve_all(jobs[:1], 1)
    solved = []
    real = stochastic.solve_job
    monkeypatch.setattr(stochastic, "solve_job", lambda j: (solved.append(j["day"]), real(j)))
    again = stochastic.solve_all(jobs, 1)
    assert solved == [DAYS[1]] and json.dumps(again[0]) == json.dumps(first[0])
    other, _ = stochastic.make_jobs(prices, fcr, fc, DAYS, {"a": ("SP-COP-", "M1", "M1")}, replace(CFG, n_scen=9))
    assert {j["key"] for j in other}.isdisjoint(j["key"] for j in jobs)  # other settings: other files


def test_no_solution_in_time_falls_back_to_the_median_schedule(small, monkeypatch):
    prices, fcr, fc = small
    jobs, _ = stochastic.make_jobs(prices, fcr, fc, DAYS[:1], {"a": ("SP-COP-", "M1", "M1")}, CFG)
    monkeypatch.setattr(stochastic, "milp", lambda *a, **k: SimpleNamespace(
        x=None, status=1, fun=None, mip_gap=None, mip_node_count=0))
    bid = stochastic.solve_all(jobs, 1)[0]
    assert [(s["status"], s["fallback"]) for s in bid["stages"]] == [("time_limit", True)] * 2
    daily, _, _ = battery.run(prices, fcr, fc, DAYS[:1], pairs={"X": ("M1", "M1")})
    pto = daily.set_index("arm").loc["PTO-X"]
    _, tot = settle.settle(stochastic.read_bid(bid)[1], prices.set_index("event_ts")["price_eur_mwh"].loc[
        target_index(DAYS[0])], fcr[fcr["delivery_date"] == DAYS[0]], Asset(), CFG.rule)
    assert tot["pnl_eur"] == pytest.approx(pto["pnl_eur"]) and bid["r"] == [pto[f"r_b{b}"] for b in range(6)]


@pytest.mark.parametrize("d, n", [(date(2025, 3, 30), 92), (date(2025, 10, 26), 100)])
def test_days_with_a_clock_change(d, n, monkeypatch, tmp_path):
    monkeypatch.setattr(stochastic, "MIN_HISTORY", 10)
    monkeypatch.setattr(stochastic, "BIDS", tmp_path)
    prices, fcr, fc = synthetic_inputs([d])
    jobs, skipped = stochastic.make_jobs(prices, fcr, fc, [d], {"a": ("SP-COP-", "M1", "M1")}, CFG)
    assert not skipped and jobs[0]["stages"][0]["q"].shape == (n, 21)
    daily, ledger = stochastic.settle_bids([stochastic.read_bid(a) for a in stochastic.solve_all(jobs, 1)],
                                           prices, fcr, CFG)
    assert daily.loc[0, "n_qh"] == n and daily.loc[0, "violations_delivered"] == ""
    assert daily.loc[0, "identity_err_eur"] < 1e-6 and ledger["ts"].isin(target_index(d)).all()
    slot = slots(target_index(d))
    paths = stochastic.draw_paths(np.tile(np.arange(21.0), (n, 1)), slot, np.eye(96), seed=1, n_paths=5)
    assert paths.shape == (5, n)
    if n == 100:  # both passes of the repeated hour share their scores
        assert np.array_equal(paths[:, 8:12], paths[:, 12:16])


def test_heuristic_charges_cheap_and_sells_dear_within_the_battery():
    d, asset, rule = DAYS[0], Asset(), CFG.rule
    median = np.r_[np.full(8, 10.0), np.full(40, 50.0), np.full(8, 200.0), np.full(40, 60.0)]
    bid = stochastic.heuristic_bid(d, median, asset, rule)
    buy, sell = bid.da["buy_mw"].to_numpy(), bid.da["sell_mw"].to_numpy()
    assert (buy[8:] == 0).all() and (np.delete(sell, range(48, 56)) == 0).all() and (bid.fcr == 0).all()
    assert buy.sum() / 4 == pytest.approx(9 / 0.95)  # 10 -> 19 MWh
    assert sell.sum() / 4 == pytest.approx(9 * 0.95)  # and back to the 10 MWh target
    assert settle.check(buy, sell, np.zeros(96), asset, rule) == []


def test_whole_run_on_synthetic_days(small, monkeypatch, tmp_path):
    prices, fcr, fc = small
    monkeypatch.setattr(battery, "OUT", tmp_path / "battery")
    monkeypatch.setattr(stochastic, "DATA", tmp_path)
    monkeypatch.setattr(battery, "load_market", lambda first, last: (prices, fcr))
    monkeypatch.setattr(stochastic, "load_forecasts", lambda models, *a: fc[fc["model"].isin(models)])
    monkeypatch.setattr(stochastic.scoring, "block_bootstrap_ci", lambda x, n: (np.mean(x), np.mean(x)))  # 2 days
    logged = []
    monkeypatch.setattr(stochastic, "setup_logging", lambda name: SimpleNamespace(
        info=lambda text, *a: logged.append(text % a)))
    argv = ["--arms", "X=M1,M2", "Y=M2", "--scenarios", "8", "--first", str(DAYS[0]), "--last", str(DAYS[1])]
    stochastic.main(argv)
    daily = pd.read_parquet(tmp_path / "battery" / "stochastic_daily.parquet")
    arms = {"PF", "DA-PF", "FCR-MAX", "SP-IND-X", "DA-COP-X"} | {
        f"{p}{x}" for p in ("PTO-", "DA-PTO-", "SP-COP-", "H1-") for x in "XY"}
    assert set(daily["arm"]) == arms and len(daily) == 2 * len(arms) and (daily["status"] == "ok").all()
    assert (daily["pf_excess_eur"] <= 1e-6).all() and (daily["violations_delivered"] == "").all()
    assert daily.loc[daily["arm"].str.startswith(("SP-", "DA-COP")), "limit_mwh_share"].between(0, 1).all()
    assert np.allclose(daily["pnl_phi50_eur"] - daily["pnl_eur"], 50 * daily["curtailed_mwh"])
    ledger = pd.read_parquet(tmp_path / "battery" / "stochastic_ledger.parquet")
    per_arm = ledger.groupby(["arm", "delivery_date"])["cash_eur"].sum()
    assert np.allclose(per_arm.loc[list(zip(daily["arm"], daily["delivery_date"]))].to_numpy(), daily["pnl_eur"])
    summary = pd.read_parquet(tmp_path / "scores" / "stochastic_summary.parquet").set_index("arm")
    diff = pd.read_parquet(tmp_path / "scores" / "stochastic_differences.parquet").set_index(["a", "b"])
    assert diff.loc[("SP-COP-X", "PTO-X"), "diff_eur_mw_day"] == pytest.approx(
        summary.loc["SP-COP-X", "eur_per_mw_day"] - summary.loc["PTO-X", "eur_per_mw_day"])
    assert {("SP-COP-X", "SP-IND-X"), ("SP-COP-X", "DA-COP-X"), ("SP-COP-X", "SP-COP-Y")} <= set(diff.index)
    assert summary.loc[["SP-COP-Y", "SP-COP-X"], "crps_de_lu"].nunique() == 1  # both bid on M2 at the DA decision
    assert any("checks" in line for line in logged)

    monkeypatch.setattr(stochastic, "STUDY", (4, 8))
    stochastic.main([*argv, "--study", "--every", "1"])
    table = pd.read_parquet(tmp_path / "scores" / "stochastic_study.parquet")
    assert table["scenarios"].tolist() == [4, 8] and table["pct_of_largest"].iloc[-1] == 100
    with pytest.raises(RuntimeError, match="pre-registration"):
        stochastic.main(["--arms", "X=M1", "--last", "2026-03-05"])


# ---------------------------------------------------------------- regret split and sensitivities

def test_what_enters_a_main_configuration_hash_is_pinned():
    # Saved bids are found by this text (and the inputs): any change here orphans every bid solved so far.
    assert stochastic.VERSION == 1 and stochastic.N_PATHS == 200
    assert repr(Config()) == (
        "Config(n_scen=50, n_levels=8, mip_gap=0.0001, time_limit=120.0, asset=Asset(p_mw=10.0, e_mwh=20.0, eta_c=0.95, "
        "eta_d=0.95, soc_min=0.05, soc_max=0.95, soc_start=0.5, soc_end=0.5, c_deg=10.0, n_cyc=1.5), "
        "rule=FcrRule(name='de2026', tau_h=0.3333333333333333, kappa=1.25))")


def test_grid_is_the_specs_and_starts_with_the_main_configuration(small):
    cells = stochastic.grid_configs()
    assert cells[0] == Config() and repr(cells[0]) == repr(Config()) and len(cells) == len(set(cells)) == 14
    main_rule = {(c.asset.c_deg, c.asset.n_cyc) for c in cells if c.rule.name == "de2026"}
    assert main_rule == {(c, n) for c in (0, 10, 20, 30) for n in (1, 1.5, 2)}
    other = [c for c in cells if c.rule.name != "de2026"]
    assert [round(60 * c.rule.tau_h) for c in other] == [15, 35] and all(c.asset == Asset() for c in other)
    prices, fcr, fc = small
    keys = [stochastic.make_jobs(prices, fcr, fc, DAYS[:1], {"a": ("SP-COP-", "M1", "M2")}, c)[0][0]["key"] for c in cells]
    assert len(set(keys)) == 14  # no configuration reuses another one's bids


def test_weather_regression_bids_fcr_without_the_late_run():
    # A1_WX reads the 00z run of D-1, public after 07:30: at the FCR decision its arm must use another forecast.
    assert stochastic.ARMS["A1_WX"] == ("A1", "A1_WX") and stochastic.parse_arm("A1_WX") == ("A1_WX", ("A1", "A1_WX"))
    assert stochastic.parse_arm("A0") == ("A0", ("A0", "A0"))


@pytest.fixture
def commands(small, monkeypatch, tmp_path):
    """stochastic.main on the synthetic days: call it with extra arguments, returns the log lines."""
    prices, fcr, fc = small
    monkeypatch.setattr(battery, "OUT", tmp_path / "battery")
    monkeypatch.setattr(stochastic, "DATA", tmp_path)
    monkeypatch.setattr(battery, "load_market", lambda first, last: (prices, fcr))
    monkeypatch.setattr(stochastic, "load_forecasts", lambda models, *a: fc[fc["model"].isin(models)])
    monkeypatch.setattr(stochastic.scoring, "block_bootstrap_ci", lambda x, n: (np.min(x), np.max(x)))  # 2 days
    logged = []
    monkeypatch.setattr(stochastic, "setup_logging", lambda name: SimpleNamespace(
        info=lambda text, *a: logged.append(text % a)))

    def call(*extra):
        stochastic.main(["--arms", "X=M1,M2", "Y=M2", "--scenarios", "8", "--first", str(DAYS[0]), "--last",
                         str(DAYS[1]), *extra])
        return logged
    return call


def test_regret_split_of_every_arm(commands, small, tmp_path):
    prices, fcr, _ = small
    lines = commands("--regret", "--sp-cop", "X")
    split = pd.read_parquet(tmp_path / "battery" / "battery_regret_daily.parquet")
    assert set(split["arm"]) == {"PTO-X", "PTO-Y", "SP-COP-X"} and len(split) == 6
    assert (split["regret_eur"] - split["da_regret_eur"] - split["fcr_regret_eur"]).abs().max() <= 1e-6
    assert (split["da_regret_eur"] >= -1e-6).all()
    table = pd.read_parquet(tmp_path / "scores" / "battery_regret.parquet")
    assert set(table["month"]) == {"all", "2025-12"} and any("regret split" in x for x in lines)

    # the SP-COP terms by hand: its saved bid, and its DA stage solved again at PF's FCR MW
    daily, _, _ = battery.run(prices, fcr, small[2], DAYS, pairs={"Y": ("M2", "M2")})
    pf = daily[daily["arm"] == "PF"].set_index("delivery_date")
    for d in DAYS:
        bids = {a: json.loads(next((tmp_path / "bids" / a).glob(f"{d}_*.json")).read_text())
                for a in ("SP-COP-X", "SP-COP-X@PF")}
        assert bids["SP-COP-X@PF"]["r"] == [pf.loc[d, f"r_b{b}"] for b in range(6)]
        assert [s["stage"] for s in bids["SP-COP-X@PF"]["stages"]] == ["DA"]
        pnl = {a: stochastic.settle_bids([stochastic.read_bid(b)], prices, fcr, CFG)[0].loc[0, "pnl_eur"]
               for a, b in bids.items()}
        x = split[(split["arm"] == "SP-COP-X") & (split["delivery_date"] == d)].iloc[0]
        assert x["da_regret_eur"] == pytest.approx(pf.loc[d, "pnl_eur"] - pnl["SP-COP-X@PF"], abs=1e-6)
        assert x["fcr_regret_eur"] == pytest.approx(pnl["SP-COP-X@PF"] - pnl["SP-COP-X"], abs=1e-6)


def test_second_stage_under_its_own_award_is_the_same_bid(small):
    prices, fcr, fc = small
    jobs, _ = stochastic.make_jobs(prices, fcr, fc, DAYS[:1], {"a": ("SP-COP-", "M1", "M2")}, CFG)
    own = stochastic.solve_all(jobs, 1)[0]
    again = stochastic.under_pf_commitment(jobs, {DAYS[0]: own["r"]})
    other = stochastic.under_pf_commitment(jobs, {DAYS[0]: [0] * 6})
    assert len({jobs[0]["key"], again[0]["key"], other[0]["key"]}) == 3 and again[0]["arm"] == "a@PF"
    assert stochastic.solve_all(again, 1)[0]["da"] == own["da"]  # so the FCR term is 0 when the award is PF's
    assert stochastic.under_pf_commitment(jobs, {}) == []


def test_grid_command(commands, monkeypatch, tmp_path):
    main_cfg = Config(n_scen=8)
    monkeypatch.setattr(stochastic, "grid_configs", lambda n: [
        main_cfg, replace(main_cfg, asset=Asset(c_deg=30.0)), replace(main_cfg, rule=settle.RULES["35min"])])
    lines = commands("--grid", "--sp-cop", "X")
    t = pd.read_parquet(tmp_path / "scores" / "battery_sensitivity.parquet")
    setting = ["c_deg", "n_cyc", "fcr_rule", "phi"]
    assert t[setting].drop_duplicates().to_numpy().tolist() == [
        [10, 1.5, "de2026", 100], [10, 1.5, "de2026", 50], [30, 1.5, "de2026", 100], [10, 1.5, "35min", 100]]
    level = t[t["vs"] == ""].set_index([*setting, "arm"])["eur_mw_day"].unstack("arm")
    assert {"PF", "FCR-MAX", "PTO-X", "PTO-Y", "SP-COP-X"} <= set(level.columns)
    diff = t[t["vs"] != ""].set_index([*setting, "arm", "vs"])["eur_mw_day"].unstack(["arm", "vs"])
    for a, b in (("SP-COP-X", "PTO-X"), ("PTO-X", "PTO-Y"), ("PTO-Y", "FCR-MAX")):
        assert np.allclose(diff[(a, b)], level[a] - level[b])
    assert (level.max(axis=1) == level["PF"]).all() and np.allclose(t.loc[t["arm"] == "PF", "pct_of_pf"], 100)
    base, low_phi, wear, reserve = (level.loc[k] for k in (
        (10, 1.5, "de2026", 100), (10, 1.5, "de2026", 50), (30, 1.5, "de2026", 100), (10, 1.5, "35min", 100)))
    assert (low_phi >= base - 1e-9).all() and wear["PF"] < base["PF"] and reserve["PF"] <= base["PF"] + 1e-6
    assert any("does the order" in x for x in lines)
    with pytest.raises(ValueError, match="no forecasts of"):  # a misspelt arm stops the run before anything is solved
        commands("--grid", "--arms", "X=M1", "M9")
    with pytest.raises(SystemExit):
        commands("--grid", "--sp-cop", "Z")


def test_order_changes_finds_reversed_pairs_only():
    rows = [(10, "a", "b", 5, 1, 9), (10, "a", "c", 1, -2, 4), (10, "b", "c", -4, -6, -2),
            (30, "a", "b", -3, -5, -1), (30, "a", "c", -1, -3, 1), (30, "b", "c", -1, -3, 1)]
    t = pd.DataFrame(rows, columns=["c_deg", "arm", "vs", "eur_mw_day", "ci_lo", "ci_hi"]).assign(
        n_cyc=1.5, fcr_rule="de2026", phi=100)
    x = stochastic.order_changes(t)
    assert x[["c_deg", "arm", "vs", "clear"]].to_numpy().tolist() == [[30, "a", "b", True], [30, "a", "c", False]]
    assert x["eur_mw_day_main"].tolist() == [5, 1]
