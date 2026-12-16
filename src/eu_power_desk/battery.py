"""Battery optimiser for DE-LU: FCR stage then DA stage, perfect foresight, validation backtest.

Quant-dev spec sections 3, 4, 9 (step 1: deterministic MILP, feasibility checker, settlement ledger, tests);
research spec section 6 (arms, P&L per MW, Kendall tau). The two-stage stochastic arms (SP-COP, SP-IND, DA-COP) are in
stochastic.py, which runs this module's arms on the same forecasts for comparison.

Deterministic MILP per delivery day (PF on realised prices, PTO on a forecast median), solved with HiGHS through
scipy.optimize.milp. Variables per quarter-hour t: c_t, d_t >= 0 (MW), u_t binary, e_t (MWh, end of t); per FCR
block b: r_b whole MW.
  max  sum_t lam_t (d_t - c_t) Delta + sum_b pi_b r_b - c_deg sum_t (c_t + d_t) Delta
  s.t. e_t = e_{t-1} + (eta_c c_t - d_t / eta_d) Delta,  e_{-1} = e0
       c_t <= P u_t,  d_t <= P (1 - u_t)                   no simultaneous charge / discharge (negative prices)
       c_t + r_b(t) <= P,  d_t + r_b(t) <= P               symmetric FCR power headroom
       0 <= r_b <= floor(P / kappa)                        LER headroom factor, whole MW
       E_min + r_b(t) tau / eta_d <= e_{t-1}, e_t <= E_max - r_b(t) tau eta_c   FCR SoC band, both ends of each QH
       sum_t d_t Delta <= n_cyc E,  e_last >= e_target
Asset, FCR rules and their sources: settle.Asset and settle.RULES (switch --fcr-rule; default de2026 = 20 min of
full power per side, kappa 1.25). FCR blocks are Berlin local 00-04, ..., 20-24 (the 00-04 block lasts 3 h / 5 h on
DST days); DA prices are 15-min (92 / 96 / 100 per day).

Arms (all settled by settle.py on realised prices, per day, every day starting at 0.5 E):
  PF         perfect foresight of DA and FCR prices, r free: the upper bound.
  DA-PF      perfect foresight, DA only (r = 0).
  FCR-MAX    rule-based: floor(P / kappa) MW in every block, no DA (research spec's heuristic H2).
  PTO-X      stage 1 at the FCR decision (common.DECISIONS["FCR"], 07:30 Berlin D-1): MILP on forecaster X's median
             and the FCR price forecast pi_bar_b -> r_b; stage 2 at the DA decision: same MILP with r fixed -> a
             price-independent DA schedule. X in A0, A0_EPF, A1, A2, A3, A3_NOCOV (NAIVE_D1 is a check only). `run`
             also takes X as a pair (stage-1 forecast, stage-2 forecast), for weather models whose newer run is out
             only before the DA decision.
  DA-PTO-X   stage 2 with r = 0 (deterministic analogue of the spec's DA-only arm).
  PTO-X@PF   only with at_pf: stage 2 of PTO-X under PF's FCR MW, the middle term of the regret split R3 (regret_split).
FCR price forecast pi_bar_b (spec section 3): mean German settlement price of the same block over the last 28 delivery
days whose results were public strictly before the FCR decision (D-1's results: 08:30 on D-2, a few days 14:30).
The DA forecasts are the validation tables in data/forecasts/; a stage uses a forecast only if all its inputs were
public before that stage's decision (here even the FCR one: their newest input is D-1's prices, public 13:00 D-2).

Checks (spec sections 4, 5): R1 identity settle(PF) == PF objective (1e-6 EUR), the same identity for every optimiser
artefact on the prices it was optimised on (ex ante), R2 PF dominance on every day, the feasibility checker on every
artefact, curtailment (0 for schedules).
The regret split and the sensitivity grid are commands of stochastic.py (--regret, --grid): they cover its arms too.

Run: uv run python -m eu_power_desk.battery [--fcr-rule de2026] [--c-deg 10] [--n-cyc 1.5]
Writes data/battery/battery_validation_{daily,ledger}.parquet (private: ENTSO-E and FCR derived),
data/scores/battery_validation_{summary,kendall}.parquet; REPORT in data/logs/battery.log. Validation window only.
"""

from __future__ import annotations

import argparse
import platform
import time
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.optimize import Bounds, LinearConstraint, milp

from . import scoring
from .common import BERLIN, DATA, berlin_ts, setup_logging, write_parquet
from .features import decision_ts, target_index, to_quarter_hours
from .settle import DEFAULT_RULE, DT_H, RULES, Asset, Bid, FcrRule, check, schedule_bid, settle  # noqa: F401

ZONE = "DE-LU"
N_BLOCKS = 6
MIP_GAP = 0.0  # prove optimality (HiGHS still stops at its absolute gap 1e-6): PF must be a true upper bound
TIME_LIMIT = 60.0  # seconds per MILP
FCR_WINDOW, FCR_MIN_DAYS = 28, 21  # FCR price forecast: last 28 delivery days, at least 21 of them public
FORECASTS = {"a0_validation": ["A0", "A0_EPF"], "a1_validation": ["A1"], "a2_validation": ["A2"],
             "a3_validation": ["A3", "A3_NOCOV"]}
MODELS = [m for ms in FORECASTS.values() for m in ms]
EPS = 1e-6  # EUR: R1 identity and PF-dominance tolerance (spec)
AT_PF = "@PF"  # suffix of an arm whose day-ahead stage is run again under PF's FCR commitment (R3)
OUT = DATA / "battery"
STATUS = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded", 4: "error"}


# ---------------------------------------------------------------- MILP

@dataclass
class Solution:
    c: np.ndarray  # MW per quarter-hour
    d: np.ndarray
    u: np.ndarray
    e: np.ndarray  # MWh at the end of each quarter-hour
    r: np.ndarray  # whole MW per FCR block
    objective: float  # EUR, as reported by the solver
    status: str
    mip_gap: float
    nodes: int
    build_s: float
    solve_s: float


def blocks_of(ts) -> np.ndarray:
    """FCR block 0..5 of each timestamp: Berlin local 00-04, 04-08, ..., 20-24 (3 h / 5 h 00-04 block on DST days)."""
    return np.asarray(pd.DatetimeIndex(ts).tz_convert(BERLIN).hour // 4)


def block_starts(d: date) -> list[pd.Timestamp]:
    return [pd.Timestamp(berlin_ts(d, 4 * b)) for b in range(N_BLOCKS)]


def solve_day(lam, block, pi, asset: Asset = Asset(), rule: FcrRule = RULES[DEFAULT_RULE], r_fixed=None,
              relax: bool = False, time_limit: float = TIME_LIMIT) -> Solution:
    """Deterministic day problem on prices lam (EUR/MWh per quarter-hour) and FCR prices pi (EUR/MW per block).

    block: FCR block index of each quarter-hour. r_fixed: whole MW per block (stage 2, DA-only arms) or None (free).
    relax: drop integrality (the LP relaxation, golden test G2)."""
    t0 = time.perf_counter()
    lam = np.asarray(lam, dtype=float)
    block = np.asarray(block, dtype=int)
    pi = np.asarray(pi, dtype=float)
    n, nb, dt = len(lam), len(pi), DT_H
    if not (np.isfinite(lam).all() and np.isfinite(pi).all()) or block.min() < 0 or block.max() >= nb:
        raise ValueError("prices must be finite and every quarter-hour in a block")
    P, a, g = asset.p_mw, rule.tau_h / asset.eta_d, rule.tau_h * asset.eta_c
    C, D, U, E, R = 0, n, 2 * n, 3 * n, 4 * n
    nv = 4 * n + nb
    t = np.arange(n)
    rb = R + block

    obj = np.zeros(nv)
    obj[C:D] = (lam + asset.c_deg) * dt
    obj[D:U] = -(lam - asset.c_deg) * dt
    obj[R:] = -pi  # milp minimises

    rows, cols, vals, lo, hi = [], [], [], [], []

    def group(terms, lower, upper):
        """n constraint rows lower <= sum of terms <= upper; a term is (row offsets, columns, coefficient)."""
        base = n * len(lo)
        for r_off, col, val in terms:
            rows.append(base + r_off)
            cols.append(col)
            vals.append(np.broadcast_to(float(val), r_off.shape))
        lo.append(np.broadcast_to(np.asarray(lower, dtype=float), n))
        hi.append(np.broadcast_to(np.asarray(upper, dtype=float), n))

    inf, t1 = np.inf, t[1:]  # e_{t-1} is a variable for t >= 1; for t = 0 it is the constant e0 (moved to the bounds)
    shift = np.r_[asset.e0, np.zeros(n - 1)]
    group([(t, E + t, 1.0), (t1, E + t1 - 1, -1.0), (t, C + t, -asset.eta_c * dt), (t, D + t, dt / asset.eta_d)],
          shift, shift)                                                    # SoC dynamics
    group([(t, C + t, 1.0), (t, U + t, -P)], -inf, 0.0)                    # c <= P u
    group([(t, D + t, 1.0), (t, U + t, P)], -inf, P)                       # d <= P (1 - u)
    group([(t, C + t, 1.0), (t, rb, 1.0)], -inf, P)                        # c + r <= P
    group([(t, D + t, 1.0), (t, rb, 1.0)], -inf, P)                        # d + r <= P
    group([(t, E + t, 1.0), (t, rb, -a)], asset.e_min, inf)                # band low, end of the quarter-hour
    group([(t1, E + t1 - 1, 1.0), (t, rb, -a)], asset.e_min - shift, inf)  # band low, start
    group([(t, E + t, 1.0), (t, rb, g)], -inf, asset.e_max)                # band high, end
    group([(t1, E + t1 - 1, 1.0), (t, rb, g)], -inf, asset.e_max - shift)  # band high, start
    A = sparse.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(9 * n, nv)).tocsr()
    cyc = sparse.csr_array((np.full(n, dt), (np.zeros(n, dtype=int), D + t)), shape=(1, nv))  # cycle cap
    A = sparse.vstack([A, cyc]).tocsr()
    lo = np.r_[np.concatenate(lo), -inf]
    hi = np.r_[np.concatenate(hi), asset.n_cyc * asset.e_mwh]

    r_max = rule.r_max(P)
    lb = np.r_[np.zeros(3 * n), np.full(n, asset.e_min), np.zeros(nb)]
    ub = np.r_[np.full(2 * n, P), np.ones(n), np.full(n, asset.e_max), np.full(nb, r_max)]
    lb[E + n - 1] = max(asset.e_min, asset.e_target)
    if r_fixed is not None:
        r_fixed = np.asarray(r_fixed, dtype=float)
        if r_fixed.shape != (nb,) or (r_fixed < 0).any() or (r_fixed > r_max).any() or (r_fixed % 1).any():
            raise ValueError(f"r_fixed must be {nb} whole MW in [0, {r_max}], got {r_fixed}")
        lb[R:] = ub[R:] = r_fixed
    integrality = np.zeros(nv)
    if not relax:
        integrality[U:E] = 1
        integrality[R:] = 1
    built = time.perf_counter()
    res = milp(obj, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lo, hi),
               options={"time_limit": time_limit, "mip_rel_gap": MIP_GAP, "presolve": True})
    solved = time.perf_counter()
    status, build_s, solve_s = STATUS.get(res.status, "error"), built - t0, solved - built
    if res.x is None:
        nan = np.full(n, np.nan)
        return Solution(nan, nan, nan, nan, np.zeros(nb, dtype=int), np.nan, status, np.nan, 0, build_s, solve_s)
    x = res.x
    r = x[R:] if relax else np.rint(x[R:]).astype(int)
    return Solution(x[C:D], x[D:U], x[U:E], x[E:R], r, -float(res.fun), status,
                    float(res.mip_gap) if res.mip_gap is not None else 0.0, int(res.mip_node_count or 0),
                    build_s, solve_s)


def to_bid(d: date, event_ts, starts, sol: Solution) -> Bid:
    """The artefact of a deterministic solution: FCR MW per block and a price-independent schedule."""
    return schedule_bid(d, starts, sol.r, event_ts, sell_mw=sol.d, buy_mw=sol.c)


# ---------------------------------------------------------------- inputs

def fcr_forecast(fcr: pd.DataFrame, d: date, window: int = FCR_WINDOW):
    """pi_bar_b for day d at the FCR decision: mean price of each block over the last `window` delivery days whose
    results were public strictly before the decision. Returns (6 prices, newest available_ts used) or None."""
    dec = decision_ts(d, "FCR")
    known = fcr[(fcr["available_ts"] < dec) & (fcr["delivery_date"] < d)]
    days = sorted(known["delivery_date"].unique())[-window:]
    if len(days) < FCR_MIN_DAYS:
        return None
    k = known[known["delivery_date"].isin(days)]
    pi = k.groupby(blocks_of(k["block_start_ts"]))["settlement_price_eur_mw"].mean().reindex(range(N_BLOCKS))
    if pi.isna().any():
        return None
    return pi.to_numpy(dtype=float), k["available_ts"].max()


def _identity(bid: Bid, lam, ts, fday: pd.DataFrame, pi, sol: Solution, asset, rule) -> float:
    """|settle(bid on the prices it was optimised on) - optimiser objective| in EUR (R1 for PF, ex ante for PTO)."""
    f = fday.assign(settlement_price_eur_mw=np.asarray(pi, dtype=float))
    _, tot = settle(bid, pd.Series(np.asarray(lam, dtype=float), index=ts), f, asset, rule)
    return abs(tot["pnl_eur"] - sol.objective)


def check_inputs(name: str, d: date, stage: str, newest: pd.Timestamp) -> None:
    """TS1: a decision may only use inputs public strictly before it."""
    if not newest < decision_ts(d, stage):  # also refuses a missing time
        raise RuntimeError(f"{name} {d}: input published at {newest}, not before the {stage} decision")


# ---------------------------------------------------------------- backtest

def run(prices: pd.DataFrame, fcr: pd.DataFrame, forecasts: pd.DataFrame, days: list[date],
        asset: Asset = Asset(), rule: FcrRule = RULES[DEFAULT_RULE], pairs: dict[str, tuple[str, str]] | None = None,
        at_pf: bool = False):
    """Every arm on every day, settled on realised data.

    prices: realised DA rows of the zone (event_ts, resolution_min, price_eur_mwh); fcr: German FCR rows
    (delivery_date, block_start_ts, block_end_ts, settlement_price_eur_mw, available_ts) incl. history before the
    first day; forecasts: model, delivery_date, event_ts, inputs_available_max, q50; pairs: arm suffix -> (forecast
    model at the FCR decision, forecast model at the DA decision), default every model with itself; at_pf: also run the
    PTO-X@PF arms (they know PF's FCR MW, so they are a diagnostic, not a strategy).
    Returns (daily results, ledger, solves)."""
    scoring.assert_test_locked(days)
    if pairs is None:
        models = sorted(forecasts["model"].unique(), key=lambda m: (MODELS.index(m) if m in MODELS else len(MODELS), m))
        pairs = {m: (m, m) for m in models}
    lam_all = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh"]]).set_index("event_ts")
    lam_all = lam_all["price_eur_mwh"]
    fc = {(m, d): g.sort_values("event_ts") for (m, d), g in forecasts.groupby(["model", "delivery_date"])}
    fcr_day = {d: g.sort_values("block_start_ts") for d, g in fcr.groupby("delivery_date")}
    arms = ["PF", "DA-PF", "FCR-MAX", *(f"{p}{m}" for p in ("PTO-", "DA-PTO-") for m in pairs)]
    if at_pf:
        arms += [f"PTO-{m}{AT_PF}" for m in pairs]
    rows, ledgers, solves = [], [], []

    def solve(arm, d, stage, lam, block, pi, r_fixed=None) -> Solution:
        """One MILP, logged whatever its outcome, so time limits and infeasible days are counted."""
        s = solve_day(lam, block, pi, asset, rule, r_fixed=r_fixed)
        solves.append({"arm": arm, "delivery_date": d, "stage": stage, "r_free": r_fixed is None, "status": s.status,
                       "build_s": s.build_s, "solve_s": s.solve_s, "nodes": s.nodes, "mip_gap": s.mip_gap})
        return s

    def record(arm, d, bid, lam_real, fday, sols, identity=np.nan, extra=None):
        ledger, tot = settle(bid, lam_real, fday, asset, rule)
        ledgers.append(ledger.assign(arm=arm))
        r = bid.fcr.to_numpy()
        rows.append({"arm": arm, "delivery_date": d, "status": "ok", "n_qh": len(lam_real), **tot,
                     **{f"r_b{b}": int(r[b]) for b in range(N_BLOCKS)},
                     "obj_exante_eur": sols[-1].objective if sols else np.nan, "identity_err_eur": identity,
                     "solve_s": sum(s.solve_s for s in sols), "build_s": sum(s.build_s for s in sols),
                     **(extra or {})})

    def failed(arm, d, status):
        rows.append({"arm": arm, "delivery_date": d, "status": status})

    for d in days:
        ts = target_index(d)
        block = blocks_of(ts)
        starts = block_starts(d)
        lam = lam_all.reindex(ts)
        fday = fcr_day.get(d)
        if lam.isna().any() or fday is None or len(fday) != N_BLOCKS:
            for arm in arms:
                failed(arm, d, "no_realised_data")
            continue
        if list(fday["block_start_ts"]) != starts:
            raise RuntimeError(f"{d}: FCR blocks in the data do not start at Berlin 00, 04, ..., 20")
        pi = fday["settlement_price_eur_mw"].to_numpy(dtype=float)
        r_pf = None

        for arm, stage, r_fixed in (("PF", "joint", None), ("DA-PF", "da", np.zeros(N_BLOCKS))):
            s = solve(arm, d, stage, lam, block, pi, r_fixed)
            if s.status != "optimal":
                failed(arm, d, s.status)
                continue
            bid = to_bid(d, ts, starts, s)
            record(arm, d, bid, lam, fday, [s], _identity(bid, lam, ts, fday, pi, s, asset, rule))
            if arm == "PF":
                r_pf = s.r

        r_rule = np.full(N_BLOCKS, rule.r_max(asset.p_mw))
        record("FCR-MAX", d, schedule_bid(d, starts, r_rule, [], [], []), lam, fday, [])

        fcr_hat = fcr_forecast(fcr, d)
        for m, (model1, model2) in pairs.items():
            g1, g2 = fc.get((model1, d)), fc.get((model2, d))
            ok = all(g is not None and len(g) == len(ts) and (pd.DatetimeIndex(g["event_ts"]) == ts).all()
                     for g in (g1, g2))
            if not ok or fcr_hat is None:
                failed(f"PTO-{m}", d, "no_forecast")
                failed(f"DA-PTO-{m}", d, "no_forecast")
                if at_pf:
                    failed(f"PTO-{m}{AT_PF}", d, "no_forecast")
                continue
            lam_hat1, lam_hat = (g["q50"].to_numpy(dtype=float) for g in (g1, g2))
            pi_hat, fcr_avail = fcr_hat
            inputs = max(g1["inputs_available_max"].max(), fcr_avail)
            inputs_da = max(g2["inputs_available_max"].max(), fcr_avail)
            check_inputs(model1, d, "FCR", inputs)
            check_inputs(model2, d, "DA", inputs_da)
            extra = {"inputs_available_max": inputs, "decision_ts_fcr": decision_ts(d, "FCR"),
                     "inputs_available_max_da": inputs_da, "decision_ts_da": decision_ts(d, "DA")}
            s1 = solve(f"PTO-{m}", d, "fcr", lam_hat1, block, pi_hat)
            if s1.status != "optimal":
                failed(f"PTO-{m}", d, s1.status)
            else:
                s2 = solve(f"PTO-{m}", d, "da", lam_hat, block, pi_hat, s1.r)
                if s2.status != "optimal":
                    failed(f"PTO-{m}", d, s2.status)
                else:
                    bid = to_bid(d, ts, starts, s2)
                    record(f"PTO-{m}", d, bid, lam, fday, [s1, s2],
                           _identity(bid, lam_hat, ts, fday, pi_hat, s2, asset, rule), extra)
            given = [(f"DA-PTO-{m}", np.zeros(N_BLOCKS)), *([(f"PTO-{m}{AT_PF}", r_pf)] if at_pf else [])]
            for arm, r_given in given:  # stage 2 alone, under FCR MW the arm did not choose
                if r_given is None:
                    failed(arm, d, "no_pf")
                    continue
                s = solve(arm, d, "da", lam_hat, block, pi_hat, r_given)
                if s.status != "optimal":
                    failed(arm, d, s.status)
                    continue
                bid = to_bid(d, ts, starts, s)
                record(arm, d, bid, lam, fday, [s], _identity(bid, lam_hat, ts, fday, pi_hat, s, asset, rule), extra)

    daily = pd.DataFrame(rows)
    pf = daily.loc[daily["arm"] == "PF"].set_index("delivery_date")["pnl_eur"]
    daily["pf_excess_eur"] = daily["pnl_eur"] - daily["delivery_date"].map(pf)  # R2: must be <= EPS everywhere
    daily["c_deg"], daily["n_cyc"], daily["fcr_rule"] = asset.c_deg, asset.n_cyc, rule.name
    ledger = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    return daily, ledger, pd.DataFrame(solves)


def common_days(daily: pd.DataFrame) -> list[date]:
    """Days on which every arm was solved and settled: all arms are scored on these only."""
    per_day = daily[daily["status"] == "ok"].groupby("delivery_date")["arm"].nunique()
    return sorted(per_day[per_day == daily["arm"].nunique()].index)


def regret_split(daily: pd.DataFrame, common: list[date]) -> pd.DataFrame:
    """R3 in EUR per arm and common day, for every arm that also ran as arm@PF:
      PF - arm  =  [PF - arm@PF]  +  [arm@PF - arm]  =  day-ahead-forecast regret  +  FCR-commitment regret.
    The first bracket is taken from the cash outside FCR only, so the split adds up only if arm@PF really held PF's FCR
    MW (checked to EPS on every day). It is never negative; the second one can be, on a day when PF's commitment does
    not suit the arm's own day-ahead schedule."""
    c = daily[daily["delivery_date"].isin(common)]
    pnl, fcr = (c.pivot(index="delivery_date", columns="arm", values=v) for v in ("pnl_eur", "fcr_eur"))
    rest = pnl - fcr
    arms = [a for a in c["arm"].unique() if f"{a}{AT_PF}" in pnl]
    out = pd.concat([pd.DataFrame({
        "arm": a, "regret_eur": pnl["PF"] - pnl[a], "da_regret_eur": rest["PF"] - rest[f"{a}{AT_PF}"],
        "fcr_regret_eur": pnl[f"{a}{AT_PF}"] - pnl[a]}) for a in arms]).reset_index()
    error = (out["regret_eur"] - out["da_regret_eur"] - out["fcr_regret_eur"]).abs().max()
    if not error <= EPS:
        raise RuntimeError(f"R3: the regret split is off by {error:.3g} EUR on some day")
    return out


def regret_summary(split: pd.DataFrame, p_mw: float) -> pd.DataFrame:
    """Mean regret per arm in EUR/MW/day, over all days (month = "all") and per delivery month."""
    month = pd.to_datetime(split["delivery_date"]).dt.strftime("%Y-%m")
    both = pd.concat([split.assign(month="all"), split.assign(month=month)])
    cols = ["regret_eur", "da_regret_eur", "fcr_regret_eur"]
    g = both.groupby(["arm", "month"], sort=False)
    out = (g[cols].mean() / p_mw).rename(columns=lambda c: c.replace("_eur", "_eur_mw_day"))
    return out.assign(days=g.size(), fcr_share=out["fcr_regret_eur_mw_day"] / out["regret_eur_mw_day"]).reset_index()


def summarise(daily: pd.DataFrame, crps: pd.Series, asset: Asset, common: list[date],
              families: tuple[str, ...] = ("PTO-", "DA-PTO-")):
    """Per arm on common days: mean daily P&L, per MW, EUR/MW/yr, % of PF and of DA-PF, FCR share, cycles, solve
    times; Kendall tau between forecasters' CRPS rank and P&L rank within each family (arm = family prefix + name in
    crps). Returns (summary, kendall)."""
    c = daily[(daily["status"] == "ok") & daily["delivery_date"].isin(common)]
    total = c.groupby("arm")["pnl_eur"].sum()
    rows = []
    for arm, g in c.groupby("arm", sort=False):
        model = next((arm.removeprefix(f) for f in families if arm.startswith(f)), None)
        rows.append({
            "arm": arm, "days": len(g), "mean_pnl_eur_day": g["pnl_eur"].mean(),
            "eur_per_mw_day": g["pnl_eur"].mean() / asset.p_mw,
            "eur_per_mw_yr": 365 * g["pnl_eur"].mean() / asset.p_mw,
            "pct_of_pf": 100 * total[arm] / total["PF"], "pct_of_da_pf": 100 * total[arm] / total["DA-PF"],
            "fcr_share": g["fcr_eur"].sum() / g["pnl_eur"].sum() if g["pnl_eur"].sum() else np.nan,
            "da_eur_day": g["da_eur"].mean(), "fcr_eur_day": g["fcr_eur"].mean(), "degr_eur_day": g["degr_eur"].mean(),
            "fcr_mw_mean": g["fcr_mw_mean"].mean(), "fcr_block_share": g["fcr_blocks"].sum() / (N_BLOCKS * len(g)),
            "cycles_day": g["cycles"].mean(), "curtail_day_share": (g["curtailed_mwh"] > 0).mean(),
            "optimism_gap_eur_day": (g["obj_exante_eur"] - g["pnl_eur"]).mean() if model else np.nan,
            "solve_ms_p50": 1e3 * g["solve_s"].quantile(0.5), "solve_ms_p95": 1e3 * g["solve_s"].quantile(0.95),
            "crps_de_lu": crps.get(model, np.nan) if model else np.nan,
            "c_deg": asset.c_deg, "n_cyc": asset.n_cyc, "fcr_rule": g["fcr_rule"].iloc[0],
        })
    summary = pd.DataFrame(rows)
    kendall = []
    for prefix in families:
        s = summary[summary["arm"].str.startswith(prefix) & summary["crps_de_lu"].notna()]
        if len(s) >= 3:  # tau > 0: the lower-CRPS forecaster also earns more
            tau, p = stats.kendalltau(s["crps_de_lu"], -s["mean_pnl_eur_day"])
            kendall.append({"family": prefix.rstrip("-"), "n_forecasters": len(s), "kendall_tau": tau, "p": p})
    return summary, pd.DataFrame(kendall)


def load_market(first: date, last: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DE-LU prices and German FCR prices (with 60 days of history), filtered at read time so nothing outside
    [first - 60 days, last] is loaded."""
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"],
                             filters=[("zone", "==", ZONE), ("delivery_date", ">=", first),
                                      ("delivery_date", "<=", last)])
    fcr = pd.read_parquet(DATA / "fcr" / "fcr_de_price.parquet",
                          columns=["delivery_date", "block_start_ts", "block_end_ts", "settlement_price_eur_mw",
                                   "available_ts"],
                          filters=[("delivery_date", ">=", first - timedelta(days=60)), ("delivery_date", "<=", last)])
    return prices, fcr


def load_inputs(first: date, last: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """load_market plus the validation forecast medians and the daily DE-LU CRPS per model from data/scores."""
    span = [("delivery_date", ">=", first), ("delivery_date", "<=", last)]
    prices, fcr = load_market(first, last)
    fc, crps = [], []
    for name, models in FORECASTS.items():
        fc.append(pd.read_parquet(DATA / "forecasts" / f"{name}.parquet",
                                  columns=["model", "zone", "delivery_date", "event_ts", "inputs_available_max", "q50"],
                                  filters=[("zone", "==", ZONE), ("model", "in", models), *span]))
        crps.append(pd.read_parquet(DATA / "scores" / f"{name}_daily.parquet",
                                    columns=["model", "zone", "delivery_date", "loss"],
                                    filters=[("zone", "==", ZONE), ("model", "in", models), *span]))
    return prices, fcr, pd.concat(fc, ignore_index=True), pd.concat(crps, ignore_index=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="DE-LU battery backtest on the validation window")
    ap.add_argument("--fcr-rule", choices=sorted(RULES), default=DEFAULT_RULE)
    ap.add_argument("--c-deg", type=float, default=Asset.c_deg, help="EUR per MWh of throughput")
    ap.add_argument("--n-cyc", type=float, default=Asset.n_cyc, help="max discharged energy per day, multiples of E")
    args = ap.parse_args(argv)
    asset, rule = replace(Asset(), c_deg=args.c_deg, n_cyc=args.n_cyc), RULES[args.fcr_rule]
    main_config = (rule.name, asset.c_deg, asset.n_cyc) == (DEFAULT_RULE, Asset.c_deg, Asset.n_cyc)
    tag = "" if main_config else f"_{rule.name}_cdeg{asset.c_deg:g}_ncyc{asset.n_cyc:g}"
    log = setup_logging("battery")

    days = scoring.days_between(*scoring.VALIDATION)
    scoring.assert_test_locked(days)
    prices, fcr, forecasts, crps_daily = load_inputs(days[0], days[-1])
    t0 = time.perf_counter()
    daily, ledger, solves = run(prices, fcr, forecasts, days, asset, rule)
    wall = time.perf_counter() - t0
    common = common_days(daily)
    crps = crps_daily[crps_daily["delivery_date"].isin(common)].groupby("model")["loss"].mean()
    summary, kendall = summarise(daily, crps, asset, common)

    write_parquet(daily, OUT / f"battery_validation{tag}_daily.parquet")
    write_parquet(ledger, OUT / f"battery_validation{tag}_ledger.parquet")
    write_parquet(summary, DATA / "scores" / f"battery_validation{tag}_summary.parquet")
    write_parquet(kendall, DATA / "scores" / f"battery_validation{tag}_kendall.parquet")

    ok = daily[daily["status"] == "ok"]
    statuses = daily.groupby(["arm", "status"]).size().unstack(fill_value=0)
    r1 = ok.loc[ok["arm"].isin(["PF", "DA-PF"]), "identity_err_eur"].max()
    exante = ok.loc[ok["arm"].str.contains("PTO-"), "identity_err_eur"].max()
    dominance = int((ok["pf_excess_eur"] > EPS).sum())
    infeasible = int((ok["violations"] != "").sum())
    curtailed = int((ok["curtailed_mwh"] > 0).sum())
    pto = ok[ok["arm"].str.contains("PTO-")]
    lead = (pto["decision_ts_fcr"] - pto["inputs_available_max"]).min()
    pd.set_option("display.width", 250)
    log.info("REPORT battery backtest %s, %s .. %s (%d days), asset %.0f MW / %.0f MWh, eta %.2f/%.2f, "
             "SoC %.0f-%.0f%%, "
             "start = end target %.0f%% E, c_deg %.0f EUR/MWh, cycle cap %.2f E/day, FCR rule %s (tau %.0f min per "
             "side, kappa %.2f, r_max %d MW), FCR decision %s Berlin D-1, %s",
             ZONE, days[0], days[-1], len(days), asset.p_mw, asset.e_mwh, asset.eta_c, asset.eta_d,
             100 * asset.soc_min, 100 * asset.soc_max, 100 * asset.soc_start, asset.c_deg, asset.n_cyc, rule.name,
             60 * rule.tau_h, rule.kappa, rule.r_max(asset.p_mw),
             decision_ts(days[0], "FCR").tz_convert(BERLIN).strftime("%H:%M"),
             "main configuration" if main_config else "SENSITIVITY")
    log.info("REPORT status per arm (ok = solved and settled):\n%s", statuses.to_string())
    log.info("REPORT common days (every arm settled): %d of %d", len(common), len(days))
    log.info("REPORT R1 identity settle(PF) vs PF objective, max |error|: %.3g EUR (tolerance %g)", r1, EPS)
    log.info("REPORT ex-ante identity settle(PTO on its forecast) vs objective, max |error|: %.3g EUR", exante)
    log.info("REPORT R2 PF-dominance violations (arm-days with P&L > PF + %g EUR): %d (must be 0)", EPS, dominance)
    log.info("REPORT feasibility-checker violations: %d arm-days (must be 0); curtailed arm-days: %d", infeasible,
             curtailed)
    log.info("REPORT point-in-time: newest PTO input %.1f h before the FCR decision (must be > 0)",
             lead.total_seconds() / 3600 if pd.notna(lead) else np.nan)
    by = solves.groupby("r_free")
    log.info("REPORT solve times on %s (%s), wall %.0f s for %d MILPs: r free p50 %.0f ms / p95 %.0f ms; r fixed p50 "
             "%.0f ms / p95 %.0f ms; build p50 %.1f ms; max B&B nodes %d; statuses %s", platform.processor() or "?",
             platform.machine(), wall, len(solves), 1e3 * by["solve_s"].quantile(0.5).get(True, np.nan),
             1e3 * by["solve_s"].quantile(0.95).get(True, np.nan), 1e3 * by["solve_s"].quantile(0.5).get(False, np.nan),
             1e3 * by["solve_s"].quantile(0.95).get(False, np.nan), 1e3 * solves["build_s"].median(),
             int(solves["nodes"].max()), solves["status"].value_counts().to_dict())
    cols = ["arm", "days", "mean_pnl_eur_day", "eur_per_mw_day", "eur_per_mw_yr", "pct_of_pf", "pct_of_da_pf",
            "fcr_share", "fcr_mw_mean", "cycles_day", "optimism_gap_eur_day", "solve_ms_p50", "solve_ms_p95",
            "crps_de_lu"]
    log.info("REPORT P&L on common days (per MW = per MW of battery power, P = %.0f MW):\n%s", asset.p_mw,
             summary[cols].round(2).to_string(index=False))
    log.info("REPORT Kendall tau, forecasters' DE-LU CRPS rank vs P&L rank (tau > 0 = agree; 6 points, descriptive):"
             "\n%s", kendall.round(3).to_string(index=False))
    problems = [p for p, bad in (("R1", not r1 <= EPS), ("ex-ante identity", not exante <= EPS),
                                 ("PF dominance", dominance > 0), ("feasibility", infeasible > 0)) if bad]
    if problems:
        raise SystemExit("battery checks failed: " + ", ".join(problems))


if __name__ == "__main__":
    main()
