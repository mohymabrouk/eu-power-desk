"""Battery optimiser and settlement on synthetic inputs (quant-dev spec section 5): golden days G1-G3, property tests,
R1 identity, PF dominance, FCR rule switch, DST days, point-in-time inputs. No real prices or FCR results."""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import battery, common, settle
from eu_power_desk.calendars import day_hours
from eu_power_desk.common import berlin_ts
from eu_power_desk.features import target_index
from eu_power_desk.settle import RULES, Asset, FcrRule

R15 = RULES["15min"]
T0 = pd.Timestamp("2030-01-07 00:00", tz="UTC")  # synthetic toy days (not a real Berlin day)


def toy(lam, block, pi):
    """Quarter-hour times and a realised FCR block table for a toy day with len(lam) quarter-hours."""
    ts = pd.date_range(T0, periods=len(lam), freq="15min")
    block = np.asarray(block)
    fcr = pd.DataFrame({"block_start_ts": [ts[block == b][0] for b in range(len(pi))],
                        "block_end_ts": [ts[block == b][-1] + pd.Timedelta(minutes=15) for b in range(len(pi))],
                        "settlement_price_eur_mw": np.asarray(pi, dtype=float)})
    return ts, fcr


def settled(sol, lam, block, pi, asset, rule):
    """Settle a solution's artefact on (lam, pi) with the independent engine: (ledger, totals)."""
    ts, fcr = toy(lam, block, pi)
    bid = battery.to_bid(T0.date(), ts, fcr["block_start_ts"], sol)
    return settle.settle(bid, pd.Series(np.asarray(lam, dtype=float), index=ts), fcr, asset, rule)


def random_blocks(rng, n, nb):
    cuts = np.sort(rng.choice(np.arange(1, n), nb - 1, replace=False))
    return np.searchsorted(cuts, np.arange(n), side="right")


def random_day(rng, n_max=40):
    n = int(rng.integers(8, n_max + 1))
    nb = int(rng.integers(1, 4))
    lam = rng.normal(60, 80, n).round(2)  # includes negative prices
    pi = rng.uniform(0, 60, nb).round(2)
    asset = Asset(c_deg=float(rng.choice([0, 10, 30])), n_cyc=float(rng.choice([1, 1.5, 2])))
    rule = RULES[rng.choice(sorted(RULES))]
    return lam, random_blocks(rng, n, nb), pi, asset, rule


# ---------------------------------------------------------------- golden days

def test_g1_one_full_cycle():
    asset = Asset(p_mw=1, e_mwh=1, eta_c=1, eta_d=1, soc_min=0, soc_max=1, soc_start=0, soc_end=0, c_deg=0)
    lam, block = [10] * 4 + [100] * 4, [0] * 8
    sol = battery.solve_day(lam, block, [0.0], asset, R15)
    assert sol.status == "optimal" and sol.objective == pytest.approx(90, abs=1e-9)  # buy 1 MWh at 10, sell at 100
    _, tot = settled(sol, lam, block, [0.0], asset, R15)
    assert tot["pnl_eur"] == pytest.approx(90, abs=1e-6) and tot["violations"] == ""


def test_g2_binary_is_needed_at_negative_prices():
    # With eta < 1 and negative prices the LP relaxation charges and discharges in the same quarter-hour to burn
    # energy for money; the MILP cannot. The gap documents why u_t is binary.
    asset = Asset(eta_c=0.9, eta_d=0.9, c_deg=0)
    lam, block, none = [-50.0] * 8, [0] * 8, [0]
    milp = battery.solve_day(lam, block, [0.0], asset, R15, r_fixed=none)
    lp = battery.solve_day(lam, block, [0.0], asset, R15, r_fixed=none, relax=True)
    assert milp.status == lp.status == "optimal"
    assert lp.objective > milp.objective + 1  # physically infeasible extra profit
    assert (np.minimum(milp.c, milp.d) <= 1e-9).all()
    assert (np.minimum(lp.c, lp.d) > 1e-3).any()
    assert settle.check(milp.c, milp.d, np.zeros(8), asset, R15) == []
    assert any("at once" in v for v in settle.check(lp.c, lp.d, np.zeros(8), asset, R15))
    _, tot = settled(milp, lam, block, [0.0], asset, R15)
    assert tot["pnl_eur"] == pytest.approx(milp.objective, abs=1e-6)


# G3: 2 h at 0 EUR/MWh (block 0), then 4 h at 100 (block 1); 10 MW / 20 MWh, eta 0.95, SoC [1, 19], start 10, end >= 1.
G3_LAM, G3_BLOCK = [0.0] * 8 + [100.0] * 16, [0] * 8 + [1] * 16
G3_ASSET = Asset(soc_end=0.05, c_deg=0)
G3_FREE = (19 - 1) * 0.95 * 100  # charge to E_max for free, discharge to E_min: 1710 EUR


@pytest.mark.parametrize("r, loss", [
    ((0, 0), 0.0),
    ((4, 0), 4 * 0.25 * 0.95 * 0.95 * 100),  # top of block 0 lowered by r tau eta_c: less energy to sell
    ((0, 4), 4 * 0.25 * 0.95 * 0.95 * 100 + 4 * 0.25 / 0.95 * 0.95 * 100),  # block 1: starts at its top, ends at bottom
])
def test_g3_fcr_narrows_the_soc_band(r, loss):
    sol = battery.solve_day(G3_LAM, G3_BLOCK, [0.0, 0.0], G3_ASSET, R15, r_fixed=r)
    assert sol.objective == pytest.approx(G3_FREE - loss, abs=1e-6)
    _, tot = settled(sol, G3_LAM, G3_BLOCK, [0.0, 0.0], G3_ASSET, R15)
    assert tot["pnl_eur"] == pytest.approx(sol.objective, abs=1e-6) and tot["violations"] == ""


# ---------------------------------------------------------------- FCR rule switch

def test_default_rule_is_the_researched_german_one():
    assert settle.DEFAULT_RULE == "de2026"
    rule = RULES["de2026"]
    assert rule.tau_h == pytest.approx(20 / 60) and rule.kappa == 1.25  # PQ v1.06 eq. 3.7-3.9
    assert rule.r_max(10) == 8 and rule.r_max(9) == 7 and FcrRule("x", 0.25, kappa=1.0).r_max(10) == 10
    assert {k: round(r.tau_h * 60) for k, r in RULES.items()} == {"de2026": 20, "15min": 15, "30min": 30, "35min": 35}


@pytest.mark.parametrize("name", sorted(RULES))
def test_fcr_rule_switch_scales_the_band(name):
    # r = 4 MW in block 1: the band shrinks by 4 tau / eta_d at the bottom and 4 tau eta_c at the top
    rule = RULES[name]
    sol = battery.solve_day(G3_LAM, G3_BLOCK, [0.0, 0.0], G3_ASSET, rule, r_fixed=(0, 4))
    assert sol.objective == pytest.approx(G3_FREE - 4 * rule.tau_h * 100 * (1 + 0.95 * 0.95), abs=1e-6)


@pytest.mark.parametrize("kappa, p_mw, expected", [(1.25, 10, 8), (1.0, 10, 10), (1.25, 9, 7)])
def test_headroom_factor_caps_the_fcr_offer(kappa, p_mw, expected):
    rule, asset = FcrRule("k", 1 / 3, kappa), Asset(p_mw=p_mw)
    sol = battery.solve_day([50.0] * 24, [0] * 12 + [1] * 12, [500.0, 500.0], asset, rule)  # FCR pays far more than DA
    assert list(sol.r) == [expected, expected]
    with pytest.raises(ValueError):
        battery.solve_day([50.0] * 24, [0] * 12 + [1] * 12, [0, 0], asset, rule, r_fixed=(expected + 1, 0))


# ---------------------------------------------------------------- DST days and FCR blocks

@pytest.mark.parametrize("d, n, first_block_qh", [
    (date(2025, 3, 30), 92, 12), (date(2025, 10, 26), 100, 20), (date(2025, 11, 12), 96, 16)])
def test_dst_days(d, n, first_block_qh):
    ts = target_index(d)
    block = battery.blocks_of(ts)
    assert len(ts) == n == day_hours(d) * 4
    assert np.bincount(block).tolist() == [first_block_qh] + [16] * 5  # the 00-04 block is 3 h / 5 h
    # FCR blocks as the results file has them: Berlin wall-clock boundaries 00, 04, ..., 24
    fcr = pd.DataFrame({"block_start_ts": [pd.Timestamp(berlin_ts(d, 4 * b)) for b in range(6)],
                        "block_end_ts": [pd.Timestamp(berlin_ts(d, 4 * b + 4)) for b in range(6)],
                        "settlement_price_eur_mw": [30.0, 10.0, 25.0, 5.0, 40.0, 20.0]})
    assert fcr["block_start_ts"].tolist() == battery.block_starts(d)
    assert (fcr["block_end_ts"] - fcr["block_start_ts"]).sum() == pd.Timedelta(hours=day_hours(d))
    rng = np.random.default_rng(n)
    lam = pd.Series(rng.normal(70, 60, n), index=ts)
    sol = battery.solve_day(lam, block, fcr["settlement_price_eur_mw"])
    bid = battery.to_bid(d, ts, battery.block_starts(d), sol)
    ledger, tot = settle.settle(bid, lam, fcr, Asset(), RULES[settle.DEFAULT_RULE])
    assert tot["pnl_eur"] == pytest.approx(sol.objective, abs=1e-6)  # R1 with independent block mapping
    assert tot["violations"] == "" and tot["curtailed_mwh"] == 0
    assert ledger.loc[ledger["reason"] != "fcr", "ts"].isin(ts).all()
    assert set(ledger.loc[ledger["reason"] == "fcr", "ts"]) == set(battery.block_starts(d))


def test_r1_catches_a_dst_block_bug():
    # An optimiser that cut the 25-h day into 16-quarter-hour blocks would think the day's 5th hour (03:00-04:00 CET,
    # still in the 00-04 block) is FCR-free and sell 10 MW there; the settlement maps blocks from the FCR table, sees
    # 8 MW of FCR, and R1 fails loudly.
    d = date(2025, 10, 26)
    ts = target_index(d)
    starts = battery.block_starts(d)
    lam = pd.Series(np.where(np.arange(100) // 4 == 4, 500.0, 0.0), index=ts)  # only the 5th hour is dear
    fcr = pd.DataFrame({"block_start_ts": starts, "block_end_ts": starts[1:] + [pd.Timestamp(berlin_ts(d, 24))],
                        "settlement_price_eur_mw": 0.0})
    r = [8, 0, 0, 0, 0, 0]
    errors = {}
    for name, block in (("right", battery.blocks_of(ts)), ("wrong", np.minimum(np.arange(100) // 16, 5))):
        sol = battery.solve_day(lam, block, np.zeros(6), r_fixed=r)
        _, tot = settle.settle(battery.to_bid(d, ts, starts, sol), lam, fcr, Asset(), RULES["de2026"])
        errors[name] = (abs(tot["pnl_eur"] - sol.objective), tot["violations"])
    assert errors["right"] == (pytest.approx(0, abs=1e-6), "")
    assert errors["wrong"][0] > 100 and "headroom" in errors["wrong"][1]


# ---------------------------------------------------------------- R1 identity and PF dominance

def test_r1_identity_and_feasibility_on_random_days():
    rng = np.random.default_rng(1)
    for _ in range(150):
        lam, block, pi, asset, rule = random_day(rng)
        sol = battery.solve_day(lam, block, pi, asset, rule)
        assert sol.status == "optimal"
        assert settle.check(sol.c, sol.d, sol.r[block], asset, rule) == []  # property 1
        _, tot = settled(sol, lam, block, pi, asset, rule)
        assert abs(tot["pnl_eur"] - sol.objective) <= 1e-6, (lam, block, pi)  # R1 / property 6
        assert tot["curtailed_mwh"] == 0 and tot["violations"] == ""


def test_pf_dominates_pto_da_only_and_rule_based_arms():
    rng = np.random.default_rng(2)
    for _ in range(60):
        lam, block, pi, asset, rule = random_day(rng, n_max=48)
        pf = battery.solve_day(lam, block, pi, asset, rule)
        lam_hat = lam + rng.normal(0, 40, len(lam))
        pi_hat = np.clip(pi + rng.normal(0, 20, len(pi)), 0, None)
        s1 = battery.solve_day(lam_hat, block, pi_hat, asset, rule)
        s2 = battery.solve_day(lam_hat, block, pi_hat, asset, rule, r_fixed=s1.r)
        da_only = battery.solve_day(lam_hat, block, pi_hat, asset, rule, r_fixed=np.zeros(len(pi)))
        da_pf = battery.solve_day(lam, block, pi, asset, rule, r_fixed=np.zeros(len(pi)))
        rule_based = battery.Solution(*(np.zeros(len(lam)),) * 4, np.full(len(pi), rule.r_max(asset.p_mw)),
                                      np.nan, "rule", 0, 0, 0, 0)
        for arm in (s2, da_only, da_pf, rule_based):
            _, tot = settled(arm, lam, block, pi, asset, rule)
            assert tot["pnl_eur"] <= pf.objective + 1e-6  # R2
            assert tot["curtailed_mwh"] == 0 and tot["violations"] == ""


# ---------------------------------------------------------------- property tests

def test_shift_and_scale_invariance():
    # eta = 1, no degradation, no FCR, end = start: adding a constant to (positive) prices or scaling them by k > 0
    # changes nothing / scales the profit by k (property 3).
    rng = np.random.default_rng(3)
    asset = Asset(eta_c=1, eta_d=1, c_deg=0)
    for _ in range(40):
        n = int(rng.integers(8, 40))
        lam, block, none = rng.uniform(5, 150, n), np.zeros(n, dtype=int), [0]
        base = battery.solve_day(lam, block, [0.0], asset, R15, r_fixed=none).objective
        shift = battery.solve_day(lam + rng.uniform(-4, 50), block, [0.0], asset, R15, r_fixed=none).objective
        k = rng.uniform(0.1, 5)
        scaled = battery.solve_day(k * lam, block, [0.0], asset, R15, r_fixed=none).objective
        assert shift == pytest.approx(base, abs=1e-6)
        assert scaled == pytest.approx(k * base, abs=1e-6)


def test_more_energy_or_power_never_lowers_pf_profit():
    rng = np.random.default_rng(4)
    for _ in range(30):
        lam, block, pi, asset, rule = random_day(rng)
        base = battery.solve_day(lam, block, pi, asset, rule).objective
        bigger_e = battery.solve_day(lam, block, pi, Asset(e_mwh=asset.e_mwh * rng.uniform(1, 2), c_deg=asset.c_deg,
                                                           n_cyc=asset.n_cyc), rule).objective
        bigger_p = battery.solve_day(lam, block, pi, Asset(p_mw=asset.p_mw * rng.uniform(1, 2), c_deg=asset.c_deg,
                                                           n_cyc=asset.n_cyc), rule).objective
        assert bigger_e >= base - 1e-6 and bigger_p >= base - 1e-6  # property 4


def test_flat_prices_never_pay_for_da_trading():
    rng = np.random.default_rng(5)
    for price in (0.0, 35.0, 250.0):
        n = int(rng.integers(8, 40))
        lam, block = np.full(n, price), np.zeros(n, dtype=int)
        sol = battery.solve_day(lam, block, [0.0], Asset(c_deg=0), R15, r_fixed=[0])
        _, tot = settled(sol, lam, block, [0.0], Asset(c_deg=0), R15)
        assert sol.objective <= 1e-9 and tot["da_eur"] <= 1e-9  # property 5: eta < 1 only loses energy


def test_bid_curves_never_accept_both_sides():
    # Property 7: a curve whose buy limits all lie below its sell limits (the spec's z_{t,k} ordering) can never
    # clear both sides; ties at a limit are accepted.
    rng = np.random.default_rng(6)
    ts = pd.date_range(T0, periods=4, freq="15min")
    for _ in range(200):
        grid = np.sort(rng.uniform(-100, 300, 8))
        k = int(rng.integers(1, 8))  # steps below k buy, from k up sell
        da = pd.DataFrame({"event_ts": np.repeat(ts, 8), "limit_eur_mwh": np.tile(grid, 4),
                           "sell_mw": np.tile(np.where(np.arange(8) >= k, 1.0, 0.0), 4),
                           "buy_mw": np.tile(np.where(np.arange(8) < k, 1.0, 0.0), 4)})
        lam = pd.Series(np.r_[rng.uniform(-150, 350, 3), grid[k]], index=ts)  # last one ties a sell limit
        sell, buy = settle.clear(da, lam)
        assert (np.minimum(sell, buy) == 0).all()
        assert sell[3] >= 1  # the tie is accepted
    free = pd.DataFrame({"event_ts": ts, "limit_eur_mwh": np.nan, "sell_mw": 2.0, "buy_mw": 0.0})
    assert (settle.clear(free, pd.Series([-500.0, 0, 50, 4000], index=ts))[0] == 2).all()  # price-independent


def test_idempotent():
    rng = np.random.default_rng(7)
    lam, block, pi, asset, rule = random_day(rng)
    a, b = (battery.solve_day(lam, block, pi, asset, rule) for _ in range(2))
    for f in ("c", "d", "u", "e", "r"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    ledgers = [settled(s, lam, block, pi, asset, rule)[0] for s in (a, b)]
    pd.testing.assert_frame_equal(*ledgers)


# ---------------------------------------------------------------- feasibility checker and settlement engine

def test_checker_names_each_broken_rule():
    asset, rule, z = Asset(), RULES["de2026"], np.zeros(16)

    def broken(c=z, d=z, r=z, a=asset):
        return " | ".join(settle.check(c, d, r, a, rule))

    assert broken() == ""
    assert "headroom" in broken(c=np.r_[11.0, z[1:]])
    assert "at once" in broken(c=np.r_[1.0, z[1:]], d=np.r_[1.0, z[1:]])
    assert "below E_min / FCR band" in broken(d=np.full(16, 2.0), r=np.full(16, 8.0))  # 10 -> 1.6 MWh < 3.8
    assert "above E_max / FCR band" in broken(c=np.full(16, 2.0), r=np.full(16, 8.0))  # 10 -> 17.6 MWh > 16.5
    assert broken(d=np.full(16, 2.0)) == "terminal SoC below target"  # without FCR the same path is only short
    assert "cycle cap" in broken(d=np.r_[np.full(4, 4.0), z[4:]], a=Asset(n_cyc=0.1))
    assert "terminal" in broken(d=np.r_[1.0, z[1:]])
    assert "P / kappa" in broken(r=np.full(16, 9.0))
    assert "whole" in broken(r=np.full(16, 2.5))


def test_settlement_curtails_what_the_battery_cannot_deliver():
    # Sell 10 MW for 2 h at 100 EUR/MWh from 10 MWh: only 9 MWh above E_min exist -> 8.55 MWh delivered.
    asset, rule = Asset(soc_end=0.05), RULES["de2026"]
    ts, fcr = toy([100.0] * 8, [0] * 8, [20.0])
    bid = settle.schedule_bid(T0.date(), fcr["block_start_ts"], [0], ts, sell_mw=[10.0] * 8, buy_mw=[0.0] * 8)
    ledger, tot = settle.settle(bid, pd.Series(100.0, index=ts), fcr, asset, rule)
    delivered = 9 * 0.95
    assert tot["da_eur"] == pytest.approx(100 * 20)  # paid on the accepted volume
    assert tot["curtailed_mwh"] == pytest.approx(20 - delivered)
    assert tot["curtail_eur"] == pytest.approx(-(100 + settle.PHI) * (20 - delivered))
    assert tot["degr_eur"] == pytest.approx(-asset.c_deg * delivered)
    assert tot["soc_end_mwh"] == pytest.approx(asset.e_min) and "SoC below" in tot["violations"]
    assert tot["pnl_eur"] == pytest.approx(ledger["cash_eur"].sum())
    assert set(ledger["reason"]) == {"fcr", "da", "curtail", "degr"}


@pytest.mark.parametrize("sell, buy, delivered", [
    ([6.0] * 8, [0.0] * 8, (10 - (1 + 4 / 3 / 0.95)) * 0.95),  # down to E_min + r tau / eta_d, not to E_min
    ([0.0] * 8, [6.0] * 8, ((19 - 4 / 3 * 0.95) - 10) / 0.95),  # up to E_max - r tau eta_c
    ([10.0] + [0.0] * 7, [0.0] * 8, 6 * 0.25),  # power: 10 MW minus the 4 MW held for FCR
])
def test_curtailment_keeps_the_fcr_reserve(sell, buy, delivered):
    # 4 MW of FCR under the 20-min rule: DA volume that would eat into the reserve is curtailed, the reserve stays.
    asset, rule = Asset(soc_end=0.05), RULES["de2026"]
    ts, fcr = toy([50.0] * 8, [0] * 8, [20.0])
    bid = settle.schedule_bid(T0.date(), fcr["block_start_ts"], [4], ts, sell_mw=sell, buy_mw=buy)
    _, tot = settle.settle(bid, pd.Series(50.0, index=ts), fcr, asset, rule)
    assert tot["throughput_mwh"] == pytest.approx(delivered)
    assert tot["curtailed_mwh"] == pytest.approx((sum(sell) + sum(buy)) * 0.25 - delivered)
    assert tot["fcr_eur"] == 80 and tot["violations"] != ""


def test_energy_sold_below_the_terminal_soc_is_not_free():
    # Start at 10 MWh, buy 4 MWh (3.8 stored), then sell 10 MWh, half at 80 and half at 100: the day would end at
    # 3.274 MWh, 6.726 short of the 10 MWh target. Only the 3.8 MWh bought can go out again (3.61 MWh, at 80); the
    # latest sales, 1.39 MWh at 80 and 5 MWh at 100, are curtailed at price + phi.
    asset, rule = Asset(), RULES["de2026"]
    lam = [20.0] * 4 + [80.0, 80.0, 100.0, 100.0]
    ts, fcr = toy(lam, [0] * 8, [20.0])
    bid = settle.schedule_bid(T0.date(), fcr["block_start_ts"], [0], ts, sell_mw=[0.0] * 4 + [10.0] * 4,
                              buy_mw=[4.0] * 4 + [0.0] * 4)
    _, tot = settle.settle(bid, pd.Series(lam, index=ts), fcr, asset, rule)
    short = 10 / 0.95 - 4 * 0.95  # MWh stored
    assert tot["soc_end_mwh"] == pytest.approx(10) and tot["terminal_shortfall_mwh"] == pytest.approx(0)
    assert tot["curtailed_mwh"] == pytest.approx(short * 0.95)  # 6.39 MWh: 5 at 100, the rest at 80
    assert tot["curtail_eur"] == pytest.approx(-(5 * 200 + (short * 0.95 - 5) * 180))
    assert tot["da_eur"] == pytest.approx(5 * 80 + 5 * 100 - 4 * 20)
    assert "terminal" in tot["violations"] and tot["violations_delivered"] == ""


def test_any_order_book_is_delivered_feasibly_and_never_beats_perfect_foresight():
    # Orders drawn at random (no optimiser, no care for the SoC): curtailment must leave a feasible schedule and cost
    # enough that R2 still holds, whatever was accepted.
    rng = np.random.default_rng(9)
    curtailed = 0
    for _ in range(150):
        lam, block, pi, asset, rule = random_day(rng)
        ts, fcr = toy(lam, block, pi)
        rows = 3 * len(lam)
        da = pd.DataFrame({"event_ts": np.repeat(ts, 3), "limit_eur_mwh": rng.choice([np.nan, -20, 40, 90, 140], rows),
                           "sell_mw": rng.choice([0, 0, 2, 5], rows).astype(float),
                           "buy_mw": rng.choice([0, 0, 2, 5], rows).astype(float)})
        r = pd.Series(rng.integers(0, 9, len(pi)), index=pd.DatetimeIndex(fcr["block_start_ts"]))
        _, tot = settle.settle(settle.Bid(T0.date(), r, da), pd.Series(lam, index=ts), fcr, asset, rule)
        assert tot["violations_delivered"] == "" and tot["terminal_shortfall_mwh"] <= 1e-6
        assert tot["pnl_eur"] <= battery.solve_day(lam, block, pi, asset, rule).objective + 1e-6
        curtailed += tot["curtailed_mwh"] > 0
    assert curtailed > 100


def test_settlement_is_independent_of_the_optimiser():
    src = Path(settle.__file__).read_text(encoding="utf-8").splitlines()
    imports = [line for line in src if line.startswith(("import ", "from "))]
    assert not any("battery" in line or "scipy" in line for line in imports)


# ---------------------------------------------------------------- point-in-time inputs and the backtest

def make_fcr(first: date, last: date, price) -> pd.DataFrame:
    """German FCR rows like fcr_de_price.parquet: 6 Berlin blocks, results public 08:30 Berlin on D-1."""
    rows = []
    for d in pd.date_range(first, last).date:
        for b in range(6):
            rows.append({"delivery_date": d, "block_start_ts": pd.Timestamp(berlin_ts(d, 4 * b)),
                         "block_end_ts": pd.Timestamp(berlin_ts(d, 4 * b + 4)),
                         "settlement_price_eur_mw": float(price(d, b)),
                         "available_ts": pd.Timestamp(berlin_ts(d - timedelta(days=1), 8, 30))})
    return pd.DataFrame(rows)


def test_fcr_forecast_uses_only_results_public_before_the_decision(monkeypatch):
    d = date(2025, 12, 10)
    fcr = make_fcr(d - timedelta(days=40), d, lambda day, b: day.toordinal() % 50 + b)
    pi, newest = battery.fcr_forecast(fcr, d)
    window = [d - timedelta(days=k) for k in range(1, 29)]
    for b in range(6):
        assert pi[b] == pytest.approx(np.mean([w.toordinal() % 50 + b for w in window]))
    assert newest == pd.Timestamp(berlin_ts(d - timedelta(days=2), 8, 30))
    poisoned = fcr.copy()
    poisoned.loc[poisoned["delivery_date"] == d, "settlement_price_eur_mw"] = 1e6  # the day itself: never used
    assert np.array_equal(battery.fcr_forecast(poisoned, d)[0], pi)
    late = fcr.copy()  # D-1's results arrive at 07:45 on D-1, after the 07:30 decision: dropped
    late.loc[late["delivery_date"] == d - timedelta(days=1), "available_ts"] = pd.Timestamp(
        berlin_ts(d - timedelta(days=1), 7, 45))
    pi_late, newest_late = battery.fcr_forecast(late, d)
    assert newest_late < battery.decision_ts(d, "FCR") and not np.array_equal(pi_late, pi)
    monkeypatch.setitem(common.DECISIONS, "FCR", (8, 0))  # the decision time is read from common.DECISIONS
    assert np.array_equal(battery.fcr_forecast(late, d)[0], pi)


def synthetic_inputs(days, models=("M1", "M2"), seed=8):
    rng = np.random.default_rng(seed)
    prices, fc = [], []
    for d in days:
        ts = target_index(d)
        lam = 80 + 60 * np.sin(np.arange(len(ts)) / 8) + rng.normal(0, 25, len(ts))
        prices.append(pd.DataFrame({"delivery_date": d, "event_ts": ts, "resolution_min": 15, "price_eur_mwh": lam}))
        for i, m in enumerate(models):
            fc.append(pd.DataFrame({"model": m, "delivery_date": d, "event_ts": ts,
                                    "q50": lam + rng.normal(0, 20 * i + 5, len(ts)),
                                    "inputs_available_max": pd.Timestamp(berlin_ts(d - timedelta(days=2), 13))}))
    fcr = make_fcr(days[0] - timedelta(days=35), days[-1], lambda day, b: 20 + 5 * b + rng.uniform(0, 30))
    return pd.concat(prices, ignore_index=True), fcr, pd.concat(fc, ignore_index=True)


def test_backtest_end_to_end_on_synthetic_days():
    days = [date(2025, 10, 25), date(2025, 10, 26), date(2025, 12, 1)]  # incl. the 100-quarter-hour day
    prices, fcr, fc = synthetic_inputs(days)
    daily, ledger, solves = battery.run(prices, fcr, fc, days)
    arms = {"PF", "DA-PF", "FCR-MAX", "PTO-M1", "PTO-M2", "DA-PTO-M1", "DA-PTO-M2"}
    assert set(daily["arm"]) == arms and (daily["status"] == "ok").all() and len(daily) == 7 * 3
    assert daily["identity_err_eur"].max() <= 1e-6  # R1 (PF, DA-PF) and the ex-ante identity (PTO)
    assert (daily["pf_excess_eur"] <= 1e-6).all()  # R2
    assert (daily["violations"] == "").all() and (daily["curtailed_mwh"] == 0).all()
    assert daily.loc[daily["delivery_date"] == days[1], "n_qh"].eq(100).all()
    assert (daily.loc[daily["arm"] == "FCR-MAX", [f"r_b{b}" for b in range(6)]] == 8).all().all()
    pto = daily[daily["arm"].str.startswith("PTO-")]
    assert (pto["inputs_available_max"] < pto["decision_ts_fcr"]).all()
    per_arm = ledger.groupby(["arm", "delivery_date"])["cash_eur"].sum()
    assert np.allclose(per_arm.loc[list(zip(daily["arm"], daily["delivery_date"]))].to_numpy(), daily["pnl_eur"])
    assert set(solves["stage"]) == {"joint", "da", "fcr"}

    common_ = battery.common_days(daily)
    summary, kendall = battery.summarise(daily, pd.Series({"M1": 5.0, "M2": 9.0}), Asset(), common_)
    s = summary.set_index("arm")
    assert s.loc["PF", "pct_of_pf"] == pytest.approx(100) and (s["pct_of_pf"] <= 100 + 1e-9).all()
    assert s.loc["PF", "eur_per_mw_yr"] == pytest.approx(365 * s.loc["PF", "mean_pnl_eur_day"] / 10)
    assert kendall.empty  # fewer than 3 forecasters: no tau

    # PTO decisions depend on forecasts only: other realised prices change the P&L, never the bids
    other = prices.assign(price_eur_mwh=prices["price_eur_mwh"][::-1].to_numpy())
    daily2, ledger2, _ = battery.run(other, fcr, fc, days)
    cols = [f"r_b{b}" for b in range(6)]
    for arm in ("PTO-M1", "DA-PTO-M2"):
        a, b = (x[x["arm"] == arm].reset_index(drop=True) for x in (daily, daily2))
        assert a[cols].equals(b[cols])
        qa, qb = (x[(x["arm"] == arm) & (x["reason"] == "da")][["ts", "side", "qty"]].reset_index(drop=True)
                  for x in (ledger, ledger2))
        pd.testing.assert_frame_equal(qa, qb)


def test_forecast_pairs_use_each_forecast_at_its_own_decision():
    # X = (M1 at the FCR decision, M2 at the DA decision): FCR MW of M1's arm, DA schedule of M2 under those MW.
    days = [date(2025, 12, 1), date(2025, 12, 2)]
    prices, fcr, fc = synthetic_inputs(days)
    newer = fc["model"] == "M2"  # M2's newest input is out at 09:00 on D-1: after the FCR decision, before the DA one
    fc.loc[newer, "inputs_available_max"] = [pd.Timestamp(berlin_ts(d - timedelta(days=1), 9))
                                             for d in fc.loc[newer, "delivery_date"]]
    daily, ledger, _ = battery.run(prices, fcr, fc, days, pairs={"X": ("M1", "M2"), "M1": ("M1", "M1")})
    assert (daily["status"] == "ok").all() and daily["identity_err_eur"].max() <= 1e-6
    r = daily.set_index(["arm", "delivery_date"])[[f"r_b{b}" for b in range(6)]]
    assert r.loc["PTO-X"].equals(r.loc["PTO-M1"])
    alone = battery.solve_day(fc.loc[newer & (fc["delivery_date"] == days[0]), "q50"], battery.blocks_of(
        target_index(days[0])), battery.fcr_forecast(fcr, days[0])[0], r_fixed=r.loc[("PTO-X", days[0])])
    sold = ledger[(ledger["arm"] == "PTO-X") & (ledger["delivery_date"] == days[0]) & (ledger["side"] == "sell")
                  & (ledger["reason"] == "da")]
    assert sold["qty"].sum() == pytest.approx(alone.d.sum() / 4)
    with pytest.raises(RuntimeError, match="not before the FCR decision"):
        battery.run(prices, fcr, fc, days, pairs={"X": ("M2", "M2")})


def test_regret_split_adds_up_and_holds_pf_commitment():
    # R3: PF - arm = [PF - arm under PF's FCR MW] + [arm under PF's FCR MW - arm], every day, incl. a 100-quarter-hour one
    days = [date(2025, 10, 26), date(2025, 12, 1), date(2025, 12, 2)]
    prices, fcr, fc = synthetic_inputs(days)
    plain, _, _ = battery.run(prices, fcr, fc, days)
    daily, _, _ = battery.run(prices, fcr, fc, days, at_pf=True)
    extra = daily["arm"].str.endswith(battery.AT_PF)
    assert set(daily.loc[extra, "arm"]) == {"PTO-M1@PF", "PTO-M2@PF"} and (daily["status"] == "ok").all()
    timing = ["solve_s", "build_s"]
    pd.testing.assert_frame_equal(daily[~extra].drop(columns=timing).reset_index(drop=True), plain.drop(columns=timing))
    r = daily.set_index(["arm", "delivery_date"])[[f"r_b{b}" for b in range(6)]]
    assert all(r.loc[f"PTO-{m}@PF"].equals(r.loc["PF"]) for m in ("M1", "M2"))
    assert not r.loc["PTO-M2"].equals(r.loc["PF"])  # else the second term would be 0 by construction

    split = battery.regret_split(daily, days).set_index(["arm", "delivery_date"])
    pnl = daily.set_index(["arm", "delivery_date"])["pnl_eur"]
    assert len(split) == 6
    for (arm, d), x in split.iterrows():
        assert abs(x["da_regret_eur"] + x["fcr_regret_eur"] - (pnl["PF", d] - pnl[arm, d])) <= 1e-6
        assert x["da_regret_eur"] == pytest.approx(pnl["PF", d] - pnl[f"{arm}@PF", d], abs=1e-6)
        assert x["da_regret_eur"] >= -1e-6 and x["regret_eur"] >= -1e-6  # R2 holds for the middle term too
    table = battery.regret_summary(split.reset_index(), 10).set_index(["arm", "month"])
    assert table.loc[("PTO-M1", "all"), "regret_eur_mw_day"] == pytest.approx(split.loc["PTO-M1", "regret_eur"].mean() / 10)
    assert table.loc[("PTO-M1", "2025-12"), "days"] == 2 and table.loc[("PTO-M1", "2025-10"), "days"] == 1

    wrong = daily.copy()  # a middle term that did not hold PF's commitment must not pass
    wrong.loc[wrong["arm"] == "PTO-M1@PF", "fcr_eur"] += 0.01
    with pytest.raises(RuntimeError, match="R3"):
        battery.regret_split(wrong, days)


def test_perfect_forecast_has_no_regret():
    days = [date(2025, 12, 1)]
    prices, fcr, fc = synthetic_inputs(days, models=("M1",))
    fc["q50"] = prices["price_eur_mwh"].to_numpy()
    last = fcr["delivery_date"] == days[0]
    for i in range(35):  # FCR prices the same every day, so their 28-day mean is the truth as well
        fcr.loc[fcr["delivery_date"] == days[0] - timedelta(days=i + 1), "settlement_price_eur_mw"] = fcr.loc[
            last, "settlement_price_eur_mw"].to_numpy()
    daily, _, _ = battery.run(prices, fcr, fc, days, at_pf=True)
    split = battery.regret_split(daily, days)
    assert split[["regret_eur", "da_regret_eur", "fcr_regret_eur"]].abs().to_numpy().max() <= 1e-5


def test_day_without_prices_drops_out_for_every_arm():
    days = [date(2025, 12, 1), date(2025, 12, 2)]
    prices, fcr, fc = synthetic_inputs(days)
    prices = prices[~((prices["delivery_date"] == days[1]) & (prices.index % 7 == 0))]  # some quarter-hours missing
    daily, _, _ = battery.run(prices, fcr, fc, days)
    assert set(daily.loc[daily["delivery_date"] == days[1], "status"]) == {"no_realised_data"}
    assert battery.common_days(daily) == [days[0]]


def test_unsolved_milps_are_counted_not_hidden(monkeypatch):
    days = [date(2025, 12, 1)]
    prices, fcr, fc = synthetic_inputs(days)
    real = battery.solve_day

    def pf_hits_the_limit(lam, block, pi, *args, r_fixed=None, **kw):
        s = real(lam, block, pi, *args, r_fixed=r_fixed, **kw)
        actual = np.array_equal(np.asarray(lam), prices["price_eur_mwh"])
        return replace(s, status="time_limit") if actual and r_fixed is None else s

    monkeypatch.setattr(battery, "solve_day", pf_hits_the_limit)
    daily, _, solves = battery.run(prices, fcr, fc, days)
    assert daily.set_index("arm").loc["PF", "status"] == "time_limit"
    assert solves["status"].value_counts().to_dict() == {"optimal": len(solves) - 1, "time_limit": 1}
    assert battery.common_days(daily) == []  # a day without a proven PF bound is not scored


def test_backtest_refuses_late_inputs_and_the_test_window():
    days = [date(2025, 12, 1)]
    prices, fcr, fc = synthetic_inputs(days)
    late = fc.assign(inputs_available_max=battery.decision_ts(days[0], "FCR"))  # not strictly before
    with pytest.raises(RuntimeError, match="not before the FCR decision"):
        battery.run(prices, fcr, late, days)
    with pytest.raises(RuntimeError, match="pre-registration"):
        battery.run(prices, fcr, fc, [date(2026, 3, 5)])
