"""Two-stage stochastic battery bidding for DE-LU: Gaussian-copula price scenarios and day-ahead bid curves (SP-COP).

Quant-dev spec section 3 (after Hirsch & Ziel 2026), research spec section 6. Same asset, FCR rules, FCR price forecast
and settlement as battery.py, so the arms differ only in how they use the day-ahead forecast.

Stage 1 (FCR decision, 07:30 Berlin D-1): scenarios from the stage-1 forecast, FCR MW free, DA curves as recourse; only
r_b is kept. Stage 2 (DA decision, 11:30): r_b fixed at the award, scenarios from the stage-2 forecast -> the curves.
  max  sum_b pi_b r_b + sum_s w_s sum_t [lam_ts (d_ts - c_ts) - c_deg (d_ts + c_ts)] Delta
  d_ts = sum_k 1[lam_ts >= p_tk] x+_tk,   c_ts = sum_k 1[lam_ts < p_tk] x-_tk       acceptance is data
  sum_k x+_tk + r <= P,  sum_k x-_tk + r <= P                                       power headroom at any price
  SoC dynamics, FCR SoC band, cycle cap and terminal SoC of battery.py for every scenario s
  x+_tk <= P z_tk,  x-_tk <= P (1 - z_t,k-1),  z_tk <= z_t,k+1 binary               a curve never clears both sides
Price levels p_tk: K = 8 per quarter-hour. The outer two are -inf / +inf (a price-independent order: one meant for
every scenario must also clear at a price no scenario had), the others cut the scenarios into K - 1 equally likely
groups. Prices are whole cents, so "buy below p" is a buy limit of p - 0.01. The spec buys at lam <= p and therefore
keeps a level for one side only, which forces an idle price group between buying and selling; the cent avoids that.
The z_tk are added lazily: solve without them, add them only for the quarter-hours whose curve crosses, solve again
until none does. The last problem relaxes the full one and its solution is feasible there, so it is optimal (and its gap
valid) for the full one. Crossing burns energy and pays degradation twice, so it is almost never worth it.
Expect nearly price-independent curves: a battery needs both legs of a trade, and when the day's prices move together a
high day clears the sales but not the purchases (a low day the reverse), so a limit on one leg strands the other. With
price-independent orders only, the program is the deterministic one on the scenario mean (tested), i.e. close to PTO.

Scenarios: PIT scores z = Phi^-1(F_hat(price)) of the same model's past forecasts (21 quantiles, linear in between, flat
tails), only days whose prices were public before the decision; correlation of the 96 Berlin clock slots with
Ledoit-Wolf shrinkage; 200 paths mapped back through the day's quantiles; fast-forward selection (Heitsch & Roemisch
2003) to S weighted scenarios. Choices:
- Flat tails put every price beyond q01 / q99 at z = -/+2.33, and no scenario leaves [q01, q99]. Correlations are
  Pearson on z standardised per slot, so the level and spread of miscalibrated z do not matter, only their dependence.
- Before 2025-10-01 DE-LU was priced hourly: its 4 equal prices make z within an hour (nearly) perfectly correlated.
  Hence the 15-min days alone once there are MIN_HISTORY of them, else the last MIN_HISTORY days of either kind.
- Days with a clock change are left out of the history. On a target day of 100 quarter-hours the repeated hour reuses
  its slots' z, on one of 92 the missing slots are dropped.
- The random numbers depend on (day, stage) only, so every forecaster and every family sees the same draws.

Arms (X = a pair of forecasts (stage 1, stage 2), see ARMS): SP-COP-X; SP-IND-X (R = I, weak baseline); DA-COP-X
(r = 0, no FCR; against SP-COP-X it tests H6). For comparison, on the same forecasts: battery.py's arms and H1-X (charge
in the 8 cheapest, discharge in the 8 dearest quarter-hours of the median, cut to what the battery can do; no FCR).
If a solve has no solution within the time limit, or a gap above 1%, the deterministic solution on the median is used
(spec section 7, level L5) and counted.

Each arm-day's bid is one JSON in data/battery/bids/<arm>/, named by day and a hash of its inputs and settings: a rerun
solves only what is missing or changed. settle.py then settles all bids on realised prices; it sees nothing else.

Two more commands describe the result, for battery.py's arms on any pair of forecasts and for SP-COP on the pairs named
in --sp-cop (none by default: they cost more, see --every):
  --regret  R3: PF minus arm = day-ahead-forecast regret + FCR-commitment regret, per day and month; the middle term is
            the arm's stage 2 run again under PF's FCR MW (battery.regret_split).
  --grid    the spec's sensitivities around the main configuration: wear x cycle cap, FCR reserve of 15 / 35 min, phi 50.
            It shows how far the results depend on these settings; it is not for choosing them.

Run: uv run python -m eu_power_desk.stochastic [--arms A2_WX A1 NAME=STAGE1,STAGE2] [--scenarios 50] [--workers 5]
     [--first D] [--last D] [--every N] [--study | --regret | --grid] [--sp-cop A2_WX A1]
Writes data/battery/stochastic_{daily,ledger}.parquet (private: ENTSO-E and FCR derived) and
data/scores/stochastic_{summary,differences,kendall}.parquet (--study: stochastic_study.parquet; --regret:
data/battery/battery_regret_daily.parquet, data/scores/battery_regret.parquet; --grid:
data/scores/battery_sensitivity.parquet); REPORT in data/logs/stochastic.log. Validation window only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date
from itertools import combinations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm
from sklearn.covariance import ledoit_wolf

from . import battery, scoring
from .battery import AT_PF, EPS, N_BLOCKS, STATUS, ZONE, block_starts, blocks_of, check_inputs
from .common import DATA, berlin_ts, setup_logging, write_bytes_atomic, write_parquet
from .features import decision_ts, slots, target_index, to_quarter_hours
from .scoring import G21, QCOLS
from .settle import DEFAULT_RULE, DT_H, PHI, RULES, Asset, Bid, FcrRule, deliver, schedule_bid, settle

VERSION = 1  # part of every bid's hash: raise it when the scenarios or the optimiser change
ARMS = {  # name -> (forecast at the FCR decision, forecast at the DA decision); recalibrated only where recal.py's rule
    # asks for it. SP-COP-A1 is the research spec's SP-COP-LEAR; A4_WX (headline model) vs A1_WX is the main comparison.
    "A4_WX": ("A4_WX_FCR", "A4_WX"),
    "A2_WX": ("A2_WX_FCR_CAL", "A2_WX_CAL"),
    "A1": ("A1", "A1"),
    "A3_NOCOV": ("A3_NOCOV", "A3_NOCOV"),
    "A1_WX": ("A1", "A1_WX"),  # its 00z run is out only after the FCR decision: the same regression without weather there
}
FAMILIES = {"SP-COP-": (True, True), "SP-IND-": (False, True), "DA-COP-": (True, False)}  # (copula, offers FCR)
BIDS = battery.OUT / "bids"
HISTORY_FROM = scoring.WARMUP[0]  # past forecasts behind the correlation of the first validation days
N_PATHS = 200
MIN_HISTORY = 60  # days of past forecasts behind the correlation
STUDY = (10, 25, 50, 100, 200)
MAX_GAP = 0.01  # above this the solution is not used
EPS_MW = 1e-6
CENT = 0.01  # price step of SDAC
H1_QH = 8  # quarter-hours H1 charges, and discharges
WEAR, CYCLES, TAU_RULES, LOW_PHI = (0.0, 10.0, 20.0, 30.0), (1.0, 1.5, 2.0), ("15min", "35min"), 50.0  # --grid


@dataclass(frozen=True)
class Config:
    n_scen: int = 50
    n_levels: int = 8
    mip_gap: float = 1e-4
    time_limit: float = 120.0  # seconds per stage
    asset: Asset = Asset()
    rule: FcrRule = RULES[DEFAULT_RULE]


# ---------------------------------------------------------------- scenarios

def pit_scores(fc: pd.DataFrame, lam: pd.Series) -> pd.DataFrame:
    """z = Phi^-1(F_hat(price)) of one model's forecasts: days x 96 clock slots, complete 96-quarter-hour days only."""
    fc = fc[fc.groupby("delivery_date")["event_ts"].transform("size") == 96]
    y = lam.reindex(pd.DatetimeIndex(fc["event_ts"])).to_numpy(dtype=float)
    u = [np.interp(a, q, G21) for a, q in zip(y, fc[QCOLS].to_numpy(dtype=float))]
    z = pd.DataFrame({"day": fc["delivery_date"].to_numpy(), "slot": slots(fc["event_ts"]), "z": norm.ppf(u)})
    return z.pivot(index="day", columns="slot", values="z").dropna()


def history(z: pd.DataFrame, days: pd.DataFrame, d: date, stage: str) -> pd.DataFrame:
    """The rows of z behind the correlation for delivery day d: prices public strictly before the decision.

    days: available_ts and resolution_min per delivery day."""
    known = days[(days["available_ts"] < decision_ts(d, stage)) & days.index.isin(z.index)].sort_index()
    native = known[known["resolution_min"] == 15]
    return z.loc[(native if len(native) >= MIN_HISTORY else known.tail(MIN_HISTORY)).index]


def correlation(z: np.ndarray) -> np.ndarray:
    x = (z - z.mean(axis=0)) / z.std(axis=0)
    r = ledoit_wolf(x)[0]
    r = r / np.sqrt(np.outer(np.diag(r), np.diag(r)))
    if not np.linalg.eigvalsh(r)[0] > 0:
        raise ValueError("correlation matrix is not positive definite")
    return r


def draw_paths(q: np.ndarray, slot: np.ndarray, r: np.ndarray, seed, n_paths: int = N_PATHS) -> np.ndarray:
    """n_paths x n prices (whole cents, as SDAC): z ~ N(0, r) over the 96 slots, mapped through the day's quantiles
    q (n x 21)."""
    z = np.random.default_rng(seed).standard_normal((n_paths, len(r))) @ np.linalg.cholesky(r).T
    u = norm.cdf(z)[:, slot]
    return np.round(np.column_stack([np.interp(u[:, t], G21, q[t]) for t in range(len(q))]), 2)


def fast_forward(paths: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast-forward selection: s of the equally likely paths, each next one lowering the (Euclidean) transport cost
    most; a dropped path gives its weight to the nearest kept one. Returns (indices, weights)."""
    n = len(paths)
    if s >= n:
        return np.arange(n), np.full(n, 1 / n)
    dist = np.linalg.norm(paths[:, None] - paths[None], axis=2)
    nearest, kept = np.full(n, np.inf), []
    for _ in range(s):
        cost = np.minimum(nearest[:, None], dist).sum(axis=0)
        cost[kept] = np.inf
        kept.append(int(cost.argmin()))
        nearest = np.minimum(nearest, dist[:, kept[-1]])
    return np.array(kept), np.bincount(dist[:, kept].argmin(axis=1), minlength=s) / n


def price_grid(lam: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """k price levels per quarter-hour (k x n): -inf, k - 2 levels in whole cents halfway between two scenarios that cut
    them into k - 1 groups of equal weight, +inf."""
    s, n = lam.shape
    order = np.argsort(lam, axis=0, kind="stable")
    lam, cum = np.take_along_axis(lam, order, axis=0), np.cumsum(w[order], axis=0)
    grid = np.full((k, n), -np.inf)
    grid[-1] = np.inf
    for j in range(1, k - 1):
        i = np.minimum((cum < j / (k - 1) - 1e-12).sum(axis=0), s - 1)
        below, above = lam[i, np.arange(n)], lam[np.minimum(i + 1, s - 1), np.arange(n)]
        grid[j] = np.round(np.maximum((below + above) / 2, below + CENT), 2)
    return grid


# ---------------------------------------------------------------- stochastic MILP

@dataclass
class Curves:
    sell: np.ndarray  # MW per (quarter-hour, price level)
    buy: np.ndarray
    r: np.ndarray  # whole MW per FCR block
    objective: float  # EUR, expected over the scenarios
    status: str
    mip_gap: float
    nodes: int
    rounds: int  # solves until no curve crosses
    n_z: int  # quarter-hours that needed binaries
    build_s: float
    solve_s: float


def crossing(sell: np.ndarray, buy: np.ndarray) -> np.ndarray:
    """Quarter-hours where some price clears both sides: the lowest sell level is below the highest buy level."""
    s, b, k = sell > EPS_MW, buy > EPS_MW, sell.shape[1]
    lowest = np.where(s.any(axis=1), s.argmax(axis=1), k)
    highest = np.where(b.any(axis=1), k - 1 - b[:, ::-1].argmax(axis=1), -1)
    return np.flatnonzero(lowest < highest)


def solve_curves(lam, w, grid, block, pi, cfg: Config = Config(), r_fixed=None) -> Curves:
    """Bid curves (and FCR MW unless r_fixed) for scenarios lam (S x n, EUR/MWh) with weights w, on price levels grid
    (K x n, non-decreasing); block: FCR block of each quarter-hour; pi: expected FCR price per block."""
    t0 = time.perf_counter()
    lam, w, block, pi = np.asarray(lam, dtype=float), np.asarray(w, dtype=float), np.asarray(block), np.asarray(pi)
    if not (np.isfinite(lam).all() and np.isfinite(pi).all() and np.isclose(w.sum(), 1)):
        raise ValueError("prices must be finite and weights sum to 1")
    asset, rule, dt, inf = cfg.asset, cfg.rule, DT_H, np.inf
    (s_, n), k_, nb, P = lam.shape, len(grid), len(pi), asset.p_mw
    # Levels with no scenario between them clear alike in the model but not at other prices: only the outermost is used.
    group = ((lam[:, None, :] >= grid[:-1]) & (lam[:, None, :] < grid[1:])).any(axis=0)
    used = np.ones((1, n), dtype=bool)
    sells = (lam[:, None, :] >= grid) & np.vstack([used, group])  # S x K x n
    buys = (lam[:, None, :] < grid) & np.vstack([group, used])
    XS, XB, E, R = 0, n * k_, 2 * n * k_, 2 * n * k_ + s_ * n
    nv = R + nb
    s1, k1, t1 = np.nonzero(sells)
    s2, k2, t2 = np.nonzero(buys)
    xs, xb = XS + t1 * k_ + k1, XB + t2 * k_ + k2

    obj = np.zeros(nv)
    obj[XS:XB] = -np.einsum("s,st,skt->tk", w, lam - asset.c_deg, sells).ravel() * dt
    obj[XB:E] = np.einsum("s,st,skt->tk", w, lam + asset.c_deg, buys).ravel() * dt
    obj[R:] = -pi  # milp minimises

    a, g = rule.tau_h / asset.eta_d, rule.tau_h * asset.eta_c
    st, tk = np.arange(s_ * n), np.arange(n * k_)
    t = st % n
    later = st[t > 0]
    start = np.where(t == 0, asset.e0, 0.0)
    nxt = np.minimum(t + 1, n - 1)
    edge = block[t] != block[nxt]
    # groups of constraints: (number of rows, [(row, column, coefficient), ...], lower, upper)
    rows = [(s_ * n, [(st, E + st, 1.0), (later, E + later - 1, -1.0), (s2 * n + t2, xb, -asset.eta_c * dt),
                      (s1 * n + t1, xs, dt / asset.eta_d)], start, start),                 # SoC dynamics
            (s_, [(s1, xs, dt)], -inf, asset.n_cyc * asset.e_mwh)]                         # cycle cap
    for x in (XS, XB):                                                                     # power headroom
        rows.append((n, [(tk // k_, x + tk, 1.0), (np.arange(n), R + block, 1.0)], -inf, P))
    for at, b in ((st, block[t]), (st[edge], block[nxt][edge])):                           # SoC band at both ends
        i = np.arange(len(at))
        rows.append((len(at), [(i, E + at, 1.0), (i, R + b, -a)], asset.e_min, inf))
        rows.append((len(at), [(i, E + at, 1.0), (i, R + b, g)], -inf, asset.e_max))
    first = np.array([0, 1])
    rows.append((2, [(first, np.full(2, R + block[0]), np.array([a, g]))], -inf,
                 np.array([asset.e0 - asset.e_min, asset.e_max - asset.e0])))              # ... and at the start e0

    r_max = rule.r_max(P)
    lb = np.r_[np.zeros(E), np.full(s_ * n, asset.e_min), np.zeros(nb)]
    ub = np.r_[P * sells.any(axis=0).T.ravel(), P * buys.any(axis=0).T.ravel(), np.full(s_ * n, asset.e_max),
               np.full(nb, r_max)]  # no volume at a level no scenario reaches: it would be free to the optimiser
    lb[E + np.arange(1, s_ + 1) * n - 1] = max(asset.e_min, asset.e_target)
    if r_fixed is not None:
        r_fixed = np.asarray(r_fixed, dtype=float)
        if r_fixed.shape != (nb,) or (r_fixed < 0).any() or (r_fixed > r_max).any() or (r_fixed % 1).any():
            raise ValueError(f"r_fixed must be {nb} whole MW in [0, {r_max}], got {r_fixed}")
        lb[R:] = ub[R:] = r_fixed
    integer = np.zeros(nv)
    integer[R:] = 1 if r_fixed is None else 0

    zq, rounds, solve_s, nodes = np.array([], dtype=int), 0, 0.0, 0
    while True:
        m = len(zq) * k_
        zi, lv = np.arange(m), (zq[:, None] * k_ + np.arange(k_)).ravel()  # binaries after column nv
        up = zi[zi % k_ < k_ - 1]
        i = np.arange(len(up))
        groups = rows if not m else rows + [
            (m, [(zi, XS + lv, 1.0), (zi, nv + zi, -P)], -inf, 0.0),
            (len(up), [(i, XB + lv[up + 1], 1.0), (i, nv + up, P)], -inf, P),
            (len(up), [(i, nv + up, 1.0), (i, nv + up + 1, -1.0)], -inf, 0.0)]
        base = np.cumsum([0] + [size for size, *_ in groups])
        terms = [(b + row, col, np.broadcast_to(coef, row.shape))
                 for b, (_, ts, _, _) in zip(base, groups) for row, col, coef in ts]
        i, j, v = (np.concatenate(x) for x in zip(*terms))
        A = sparse.csr_array((v, (i, j)), shape=(base[-1], nv + m))
        lo, hi = (np.concatenate([np.broadcast_to(np.asarray(grp[c], dtype=float), grp[0]) for grp in groups])
                  for c in (2, 3))
        began = time.perf_counter()
        res = milp(np.r_[obj, np.zeros(m)], integrality=np.r_[integer, np.ones(m)],
                   bounds=Bounds(np.r_[lb, np.zeros(m)], np.r_[ub, np.ones(m)]),
                   constraints=LinearConstraint(A, lo, hi),
                   options={"time_limit": max(cfg.time_limit - solve_s, 1.0), "mip_rel_gap": cfg.mip_gap})
        solve_s += time.perf_counter() - began
        rounds += 1
        nodes += int(res.mip_node_count or 0)
        if res.x is None:
            break
        sell, buy = (np.where(x > 1e-9, x, 0.0).reshape(n, k_) for x in (res.x[XS:XB], res.x[XB:E]))
        if m:
            on = res.x[nv:].reshape(-1, k_) > 0.5  # exact zeros where the binaries say so
            sell[zq], buy[zq, 1:] = np.where(on, sell[zq], 0.0), np.where(on[:, :-1], 0.0, buy[zq, 1:])
        crossed = np.setdiff1d(crossing(sell, buy), zq)
        if not len(crossed):
            break
        zq = np.union1d(zq, crossed)
        if solve_s >= cfg.time_limit:  # the curves still cross: not a solution
            res.x, res.status = None, 1
            break
    status, build_s = STATUS.get(res.status, "error"), time.perf_counter() - t0 - solve_s
    if res.x is None:
        nan = np.full((n, k_), np.nan)
        return Curves(nan, nan, np.zeros(nb, dtype=int), np.nan, status, np.nan, nodes, rounds, len(zq), build_s,
                      solve_s)
    return Curves(sell, buy, np.rint(res.x[R:nv]).astype(int), -float(res.fun), status,
                  float(res.mip_gap or 0.0), nodes, rounds, len(zq), build_s, solve_s)


def curve_bid(d: date, event_ts, starts, grid, r, sell, buy) -> Bid:
    """The artefact: one order per (quarter-hour, level, side) with volume; the outer levels have no limit (NaN)."""
    limit, ts = np.where(np.isfinite(grid), grid, np.nan).T, pd.DatetimeIndex(event_ts)
    (q1, k1), (q2, k2) = np.nonzero(sell), np.nonzero(buy)
    da = pd.DataFrame({"event_ts": ts[np.r_[q1, q2]],
                       "limit_eur_mwh": np.r_[limit[q1, k1], np.round(limit[q2, k2] - CENT, 2)],
                       "sell_mw": np.r_[sell[q1, k1], np.zeros(len(q2))],
                       "buy_mw": np.r_[np.zeros(len(q1)), buy[q2, k2]]})
    return Bid(d, pd.Series(np.asarray(r, dtype=int), index=pd.DatetimeIndex(starts), name="fcr_mw"), da)


def heuristic_bid(d: date, median, asset: Asset, rule: FcrRule, n_qh: int = H1_QH) -> Bid:
    """H1: full power in the n_qh cheapest (charge) and dearest (discharge) quarter-hours of the median, cut in time
    order to what the SoC and the cycle cap allow. No FCR."""
    order, c, dis = np.argsort(median, kind="stable"), np.zeros(len(median)), np.zeros(len(median))
    c[order[:n_qh]] = dis[order[-n_qh:]] = asset.p_mw
    c, dis, _ = deliver(c, dis, np.zeros(len(median)), asset, rule)
    return schedule_bid(d, block_starts(d), np.zeros(N_BLOCKS), target_index(d), sell_mw=dis, buy_mw=c)


# ---------------------------------------------------------------- one arm on one day

def make_jobs(prices: pd.DataFrame, fcr: pd.DataFrame, forecasts: pd.DataFrame, days: list[date],
              arms: dict[str, tuple[str, str, str]], cfg: Config = Config()):
    """Everything each arm-day's decisions may read, and nothing else. arms: name -> (family, stage-1 model, stage-2
    model). Returns (jobs, rows for the arm-days without a forecast or enough history)."""
    scoring.assert_test_locked(days)
    scoring.assert_test_locked(forecasts["delivery_date"].unique())
    lam = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh"]])
    lam = lam.set_index("event_ts")["price_eur_mwh"]
    per_day = prices.groupby("delivery_date").agg(available_ts=("available_ts", "max"),
                                                  resolution_min=("resolution_min", "max"))
    used = {m for _, *pair in arms.values() for m in pair}
    fc = {m: g.sort_values("event_ts") for m, g in forecasts[forecasts["model"].isin(used)].groupby("model")}
    if used - set(fc):
        raise ValueError(f"no forecasts of {sorted(used - set(fc))}")
    z = {m: pit_scores(g, lam) for m, g in fc.items()}
    by_day = {m: dict(list(g.groupby("delivery_date"))) for m, g in fc.items()}
    jobs, skipped = [], []
    for d in days:
        ts, fcr_hat = target_index(d), battery.fcr_forecast(fcr, d)
        for arm, (family, model1, model2) in arms.items():
            copula, offers_fcr = FAMILIES[family]
            stages, status = [], "ok" if fcr_hat is not None else "no_forecast"
            for stage, model in (("FCR", model1), ("DA", model2)):
                if status != "ok" or (stage == "FCR" and not offers_fcr):
                    continue
                g = by_day[model].get(d)
                if g is None or not pd.DatetimeIndex(g["event_ts"]).equals(ts):
                    status = "no_forecast"
                    continue
                past = history(z[model], per_day, d, stage)
                if len(past) < MIN_HISTORY:
                    status = "no_history"
                    continue
                newest = max(g["inputs_available_max"].max(), fcr_hat[1], per_day.loc[past.index, "available_ts"].max())
                check_inputs(model, d, stage, newest)
                q = g[QCOLS].to_numpy(dtype=float)
                scoring.check_quantiles(q)
                stages.append({"stage": stage, "model": model, "q": q, "z": past.to_numpy() if copula else None,
                               "inputs_available_max": newest})
            if status != "ok":
                skipped.append({"arm": arm, "delivery_date": d, "status": status})
                continue
            h = hashlib.sha256(repr((VERSION, N_PATHS, offers_fcr, cfg, d)).encode())
            for x in (fcr_hat[0], *(y for s in stages for y in (s["q"], s["z"]) if y is not None)):
                h.update(repr(x.shape).encode() + x.tobytes())
            jobs.append({"arm": arm, "day": d, "pi": fcr_hat[0], "stages": stages, "cfg": cfg,
                         "key": h.hexdigest()[:16]})
    return jobs, skipped


def bid_path(job: dict):
    return BIDS / job["arm"] / f"{job['day']}_{job['key']}.json"


def solve_job(job: dict) -> dict:
    """Both stages of one arm on one day; writes and returns the bid with its solver log."""
    d, cfg, pi = job["day"], job["cfg"], job["pi"]
    ts, starts = target_index(d), block_starts(d)
    block, slot = blocks_of(ts), slots(ts)
    r, log = np.asarray(job.get("r", np.zeros(N_BLOCKS)), dtype=int), []  # FCR MW given to a job without stage 1
    for s in job["stages"]:
        began = time.perf_counter()
        corr = np.eye(96) if s["z"] is None else correlation(s["z"])
        paths = draw_paths(s["q"], slot, corr, seed=[d.toordinal(), ("FCR", "DA").index(s["stage"])])
        kept, w = fast_forward(paths, cfg.n_scen)
        lam = paths[kept]
        grid = price_grid(lam, w, cfg.n_levels)
        scen_s = time.perf_counter() - began
        r_fixed = None if s["stage"] == "FCR" else r
        sol = solve_curves(lam, w, grid, block, pi, cfg, r_fixed)
        fallback = not sol.mip_gap <= MAX_GAP
        entry = {"stage": s["stage"], "model": s["model"], "status": sol.status, "mip_gap": sol.mip_gap,
                 "nodes": sol.nodes, "rounds": sol.rounds, "n_z": sol.n_z, "scen_s": scen_s, "build_s": sol.build_s,
                 "solve_s": sol.solve_s, "fallback": fallback, "objective": sol.objective,
                 "inputs_available_max": s["inputs_available_max"].isoformat()}
        if fallback:  # spec section 7, L5: the deterministic solution on the median
            det = battery.solve_day(s["q"][:, QCOLS.index("q50")], block, pi, cfg.asset, cfg.rule, r_fixed=r_fixed)
            if det.status != "optimal":
                raise RuntimeError(f"{job['arm']} {d} {s['stage']}: no stochastic and no deterministic solution")
            bid = battery.to_bid(d, ts, starts, det)
        else:
            bid = curve_bid(d, ts, starts, grid, sol.r, sol.sell, sol.buy)
        r = bid.fcr.to_numpy()
        log.append(entry)

    # ex-ante identity: the settlement's mean over the scenarios equals the objective, with nothing curtailed
    blocks = pd.DataFrame({"block_start_ts": starts, "block_end_ts": [*starts[1:], pd.Timestamp(berlin_ts(d, 24))],
                           "settlement_price_eur_mw": pi})
    tot = [settle(bid, pd.Series(x, index=ts), blocks, cfg.asset, cfg.rule)[1] for x in lam]
    exante = float(w @ [x["pnl_eur"] for x in tot])
    out = {"arm": job["arm"], "delivery_date": str(d), "key": job["key"], "n_scen": cfg.n_scen, "r": r.tolist(),
           "da": {"event_ts": [x.isoformat() for x in bid.da["event_ts"]],
                  **{c: bid.da[c].tolist() for c in ("limit_eur_mwh", "sell_mw", "buy_mw")}},
           "obj_exante_eur": exante, "identity_err_eur": None if fallback else abs(exante - sol.objective),
           "scenarios_infeasible": sum(x["violations"] != "" for x in tot), "stages": log}
    write_bytes_atomic(bid_path(job), json.dumps(out).encode())  # NaN limits are written as NaN (Python reads them)
    return out


def parallel(fn, tasks: list, workers: int):
    """fn on every task, results as they finish. Spawn, not fork: a forked child would inherit HiGHS's thread pool
    without its threads."""
    if workers <= 1:
        yield from map(fn, tasks)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for f in as_completed([pool.submit(fn, t) for t in tasks]):
            yield f.result()


def solve_all(jobs: list[dict], workers: int, log=None) -> list[dict]:
    """Every job's bid, solving only those not on disk yet."""
    todo = [j for j in jobs if not bid_path(j).exists()]
    if log:
        log.info("%d arm-days: %d already solved, %d to solve with %d workers", len(jobs), len(jobs) - len(todo),
                 len(todo), workers)
    for i, _ in enumerate(parallel(solve_job, todo, workers), 1):
        if log and i % 50 == 0:
            log.info("%d of %d solved", i, len(todo))
    return [json.loads(bid_path(j).read_text()) for j in jobs]


# ---------------------------------------------------------------- settlement and comparison

def settle_bids(bids: list[tuple[str, Bid, dict]], prices: pd.DataFrame, fcr: pd.DataFrame, cfg: Config):
    """Settle (arm, bid, extra columns) on realised data. Returns (daily rows as battery.run's, ledger)."""
    lam_all = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh"]]).set_index("event_ts")
    fcr_day = dict(list(fcr.groupby("delivery_date")))
    rows, ledgers = [], []
    for arm, bid, extra in bids:
        d = bid.delivery_date
        lam, fday = lam_all["price_eur_mwh"].reindex(target_index(d)), fcr_day.get(d)
        if lam.isna().any() or fday is None or len(fday) != N_BLOCKS:
            rows.append({"arm": arm, "delivery_date": d, "status": "no_realised_data"})
            continue
        ledger, tot = settle(bid, lam, fday, cfg.asset, cfg.rule)
        ledgers.append(ledger.assign(arm=arm))
        rows.append({"arm": arm, "delivery_date": d, "status": "ok", "n_qh": len(lam), **tot,
                     **{f"r_b{b}": int(x) for b, x in enumerate(bid.fcr)}, "obj_exante_eur": np.nan, "solve_s": 0.0,
                     **extra})
    return pd.DataFrame(rows), pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()


def read_bid(a: dict) -> tuple[str, Bid, dict]:
    """A saved bid as (arm, Bid, its columns for the daily table)."""
    d = date.fromisoformat(a["delivery_date"])
    da = pd.DataFrame(a["da"]).astype({"limit_eur_mwh": float, "sell_mw": float, "buy_mw": float})
    da["event_ts"] = pd.to_datetime(da["event_ts"], utc=True)
    fcr = pd.Series(a["r"], index=pd.DatetimeIndex(block_starts(d)), name="fcr_mw")
    mw = da["sell_mw"] + da["buy_mw"]
    return a["arm"], Bid(d, fcr, da), {
        "obj_exante_eur": a["obj_exante_eur"], "identity_err_eur": a["identity_err_eur"],
        "solve_s": sum(s["solve_s"] for s in a["stages"]),
        "limit_mwh_share": mw[da["limit_eur_mwh"].notna()].sum() / mw.sum() if mw.sum() else 0.0}


def differences(daily: pd.DataFrame, common: list[date], pairs: list[tuple[str, str]], p_mw: float) -> pd.DataFrame:
    """Mean daily P&L of arm a minus arm b (EUR per MW) on common days: 7-day moving-block bootstrap 95% CI, MDE."""
    pnl = daily[daily["delivery_date"].isin(common)].pivot(index="delivery_date", columns="arm", values="pnl_eur")
    pnl = pnl / p_mw
    rows = []
    for a, b in pairs:
        x = (pnl[a] - pnl[b]).to_numpy(dtype=float)
        lo, hi = scoring.block_bootstrap_ci(x, np.ones(len(x)))
        rows.append({"a": a, "b": b, "days": len(x), "diff_eur_mw_day": x.mean(), "ci_lo": lo, "ci_hi": hi,
                     "mde": scoring.mde(pnl[a], pnl[b]), "share_days_a_better": (x > EPS).mean()})
    return pd.DataFrame(rows)


def load_forecasts(models: set[str], first: date, last: date, files: list[str] | None = None) -> pd.DataFrame:
    """DE-LU forecasts of `models` from the tables in data/forecasts (all of them, or `files`)."""
    folder = DATA / "forecasts"
    paths = sorted(folder.glob("*.parquet"))
    if files:
        paths = [folder / f"{f.removesuffix('.parquet')}.parquet" for f in files]
    cols = ["model", "delivery_date", "event_ts", "inputs_available_max", *QCOLS]
    out = [pd.read_parquet(p, columns=cols, filters=[("zone", "==", ZONE), ("model", "in", sorted(models)),
                                                     ("delivery_date", ">=", first), ("delivery_date", "<=", last)])
           for p in paths if set(cols) <= set(pq.read_schema(p).names)]
    fc = pd.concat(out, ignore_index=True)
    if fc.duplicated(["model", "event_ts"]).any():
        dup = fc.loc[fc.duplicated(["model", "event_ts"]), "model"].unique()
        raise ValueError(f"forecasts of {list(dup)} are in more than one table: name the files with --forecasts")
    return fc


def deterministic(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """battery.run on some days (one task of the pool)."""
    daily, ledger, _ = battery.run(*args)
    return daily, ledger


def parse_arm(text: str) -> tuple[str, tuple[str, str]]:
    name, sep, pair = text.partition("=")
    if not sep:
        return name, ARMS.get(name, (name, name))
    first, _, second = pair.partition(",")
    return name, (first, second or first)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Stochastic DE-LU battery bids on the validation window")
    ap.add_argument("--arms", nargs="+", help=f"{', '.join(ARMS)} (the default), a forecast model, or "
                                              "NAME=STAGE1[,STAGE2]; --regret and --grid add battery.py's models")
    ap.add_argument("--ablations", nargs="*", help="arms that also run SP-IND and DA-COP (default: the first arm)")
    ap.add_argument("--forecasts", nargs="+", help="tables in data/forecasts (default: all)")
    ap.add_argument("--scenarios", type=int, default=Config.n_scen)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--first", type=date.fromisoformat, default=scoring.VALIDATION[0])
    ap.add_argument("--last", type=date.fromisoformat, default=scoring.VALIDATION[1])
    ap.add_argument("--every", type=int, help="every n-th day only (default 1; 5 with --study)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--study", action="store_true", help=f"SP-COP of the first arm with S in {STUDY}")
    mode.add_argument("--regret", action="store_true", help="split the gap to PF into day-ahead and FCR regret")
    mode.add_argument("--grid", action="store_true", help="wear, cycle cap, FCR rule and imbalance price")
    ap.add_argument("--sp-cop", nargs="*", default=[], help="with --regret / --grid: arms that also run SP-COP")
    ap.add_argument("--out", default="stochastic", help="prefix of the output tables")
    args = ap.parse_args(argv)
    log = setup_logging("stochastic")
    default = [*ARMS, *(m for m in battery.MODELS if m not in ARMS and (args.regret or args.grid))]
    pairs = dict(parse_arm(a) for a in args.arms or default)
    if not set(args.sp_cop) <= set(pairs):
        ap.error(f"--sp-cop {args.sp_cop}: not all of them are in --arms {list(pairs)}")
    main_arm = next(iter(pairs))
    days = scoring.days_between(args.first, args.last)[::args.every or (5 if args.study else 1)]
    scoring.assert_test_locked(days)
    prices, fcr = battery.load_market(HISTORY_FROM, days[-1])
    forecasts = load_forecasts({m for p in pairs.values() for m in p}, HISTORY_FROM, days[-1], args.forecasts)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    if args.study:
        study(prices, fcr, forecasts, days, main_arm, pairs[main_arm], args, log)
        return
    if args.regret or args.grid:
        if missing := {m for p in pairs.values() for m in p} - set(forecasts["model"]):
            raise ValueError(f"no forecasts of {sorted(missing)}")
        (regret if args.regret else grid)(prices, fcr, forecasts, days, pairs, args, log)
        return

    cfg = Config(n_scen=args.scenarios)
    arms = {f"SP-COP-{x}": ("SP-COP-", *p) for x, p in pairs.items()}
    for x in [main_arm] if args.ablations is None else args.ablations:
        arms |= {f"{f}{x}": (f, *pairs[x]) for f in ("SP-IND-", "DA-COP-")}
    jobs, skipped = make_jobs(prices, fcr, forecasts, days, arms, cfg)
    bids = solve_all(jobs, args.workers, log)

    to_settle = [read_bid(a) for a in bids]
    medians = {k: g.sort_values("event_ts") for k, g in forecasts.groupby(["model", "delivery_date"])}
    for x, (_, model2) in pairs.items():
        for d in days:
            g = medians.get((model2, d))
            if g is None or len(g) != len(target_index(d)):
                skipped.append({"arm": f"H1-{x}", "delivery_date": d, "status": "no_forecast"})
                continue
            to_settle.append((f"H1-{x}", heuristic_bid(d, g["q50"].to_numpy(dtype=float), cfg.asset, cfg.rule), {}))
    daily, ledger = settle_bids(to_settle, prices, fcr, cfg)
    n = max(args.workers, 1)
    det = list(parallel(deterministic, [(prices, fcr, forecasts, days[i::n], cfg.asset, cfg.rule, pairs)
                                        for i in range(n)], args.workers))
    daily = pd.concat([*(x for x, _ in det), daily, pd.DataFrame(skipped)], ignore_index=True)
    ledger = pd.concat([*(x for _, x in det), ledger], ignore_index=True)
    daily["pf_excess_eur"] = daily["pnl_eur"] - daily["delivery_date"].map(
        daily[daily["arm"] == "PF"].set_index("delivery_date")["pnl_eur"])
    daily = daily.assign(c_deg=cfg.asset.c_deg, n_cyc=cfg.asset.n_cyc, fcr_rule=cfg.rule.name)
    daily["pnl_phi50_eur"] = daily["pnl_eur"] + (PHI - 50) * daily["curtailed_mwh"]

    common = battery.common_days(daily)
    actual = to_quarter_hours(prices[prices["delivery_date"].isin(common)]).assign(zone=ZONE)
    scored = forecasts[forecasts["delivery_date"].isin(common)].assign(zone=ZONE)
    loss = scoring.daily_losses(scoring.score(scored, actual)).groupby("model")["loss"].mean()
    crps = pd.Series({x: loss[model2] for x, (_, model2) in pairs.items()})  # of the forecast the DA bids use
    families = ("PTO-", "DA-PTO-", *FAMILIES, "H1-")
    summary, kendall = battery.summarise(daily, crps, cfg.asset, common, families)
    extra = daily[daily["delivery_date"].isin(common)].groupby("arm").agg(
        curtailed_mwh_day=("curtailed_mwh", "mean"), imbalance_eur_mw_day=("curtail_eur", "mean"),
        phi50_eur_per_mw_day=("pnl_phi50_eur", "mean"), limit_mwh_share=("limit_mwh_share", "mean"))
    extra[["imbalance_eur_mw_day", "phi50_eur_per_mw_day"]] /= cfg.asset.p_mw
    summary = summary.join(extra, on="arm")
    tests = [(f"SP-COP-{x}", f"PTO-{x}") for x in pairs] + [(f"SP-COP-{x}", "FCR-MAX") for x in pairs]
    tests += [(f"SP-COP-{x.removeprefix(f)}", x) for x in arms for f in ("SP-IND-", "DA-COP-") if x.startswith(f)]
    tests += [(f"DA-COP-{x.removeprefix('DA-COP-')}", f"DA-PTO-{x.removeprefix('DA-COP-')}") for x in arms
              if x.startswith("DA-COP-")]
    tests += [(f"{f}{x}", f"{f}{y}") for f in ("SP-COP-", "PTO-") for i, x in enumerate(pairs)
              for y in list(pairs)[i + 1:]]
    diff = differences(daily, common, tests, cfg.asset.p_mw)

    write_parquet(daily, battery.OUT / f"{args.out}_daily.parquet")
    write_parquet(ledger, battery.OUT / f"{args.out}_ledger.parquet")
    for name, table in (("summary", summary), ("differences", diff), ("kendall", kendall)):
        write_parquet(table, DATA / "scores" / f"{args.out}_{name}.parquet")
    report(log, daily, summary, diff, kendall, bids, common, days, cfg)


def solver_log(bids: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"arm": a["arm"], "family": a["arm"][:6], "delivery_date": a["delivery_date"], **s}
                         for a in bids for s in a["stages"]])


def report(log, daily, summary, diff, kendall, bids, common, days, cfg: Config) -> None:
    """REPORT block; raises if a check fails."""
    ok = daily[daily["status"] == "ok"]
    solves = solver_log(bids)
    log.info("REPORT stochastic battery arms %s, %s .. %s (%d days), S = %d of %d paths, K = %d, gap %g, limit %.0f s "
             "per stage; asset, FCR rule and settlement as battery.py (phi %.0f EUR/MWh)", ZONE, days[0], days[-1],
             len(days), cfg.n_scen, N_PATHS, cfg.n_levels, cfg.mip_gap, cfg.time_limit, PHI)
    log.info("REPORT status per arm:\n%s", daily.groupby(["arm", "status"]).size().unstack(fill_value=0).to_string())
    log.info("REPORT common days (every arm settled): %d of %d", len(common), len(days))
    times = solves.groupby(["family", "stage"]).agg(
        n=("solve_s", "size"), solve_p50=("solve_s", "median"), solve_p95=("solve_s", lambda x: x.quantile(0.95)),
        solve_max=("solve_s", "max"), build_p50=("build_s", "median"), scen_p50=("scen_s", "median"),
        nodes_max=("nodes", "max"), rounds_max=("rounds", "max"), with_z=("n_z", lambda x: (x > 0).sum()),
        gap_max=("mip_gap", "max"), not_optimal=("status", lambda x: (x != "optimal").sum()),
        fallback=("fallback", "sum"))
    log.info("REPORT solves (seconds; with_z = solves that needed binaries), statuses %s:\n%s",
             solves["status"].value_counts().to_dict(), times.round(4).to_string())
    late = solves[solves["status"] != "optimal"]
    if len(late):
        log.info("REPORT solves not proven optimal:\n%s",
                 late[["arm", "delivery_date", "stage", "status", "mip_gap", "fallback"]].to_string(index=False))
    cols = ["arm", "days", "eur_per_mw_day", "phi50_eur_per_mw_day", "eur_per_mw_yr", "pct_of_pf", "pct_of_da_pf",
            "fcr_mw_mean", "cycles_day", "limit_mwh_share", "curtail_day_share", "curtailed_mwh_day",
            "imbalance_eur_mw_day", "optimism_gap_eur_day", "crps_de_lu"]
    log.info("REPORT P&L on common days (per MW of battery power; imbalance cost included, phi50 = with phi 50; "
             "limit_mwh_share = offered volume with a limit price):\n%s",
             summary[cols].round(2).to_string(index=False))
    log.info("REPORT differences a - b, EUR/MW/day (95%% CI: 7-day moving-block bootstrap, 10,000 reps; not adjusted "
             "for the number of comparisons):\n%s", diff.round(2).to_string(index=False))
    log.info("REPORT Kendall tau, CRPS rank vs P&L rank (tau > 0 = agree; %d forecasters, descriptive):\n%s",
             int(kendall["n_forecasters"].max()) if len(kendall) else 0, kendall.round(3).to_string(index=False))
    identity = pd.Series([a["identity_err_eur"] for a in bids], dtype=float).max()
    in_sample = sum(a["scenarios_infeasible"] for a in bids)
    dominance = int((ok["pf_excess_eur"] > EPS).sum())
    undeliverable = int((ok["violations_delivered"] != "").sum())
    log.info("REPORT checks: ex-ante identity (settlement averaged over the scenarios vs objective) max |error| %.3g "
             "EUR; scenarios a bid is infeasible on %d; PF-dominance violations %d; arm-days with an infeasible delivered "
             "schedule %d (all must be 0)", identity, in_sample, dominance, undeliverable)
    problems = [p for p, bad in (("ex-ante identity", identity > 1e-4), ("in-sample feasibility", in_sample > 0),
                                 ("PF dominance", dominance > 0), ("delivered schedule", undeliverable > 0)) if bad]
    if problems:
        raise SystemExit("stochastic battery checks failed: " + ", ".join(problems))


def study(prices, fcr, forecasts, days, name: str, pair: tuple[str, str], args, log) -> None:
    """Out-of-sample settled profit and solve time of SP-COP against the number of scenarios (spec section 6)."""
    arm, rows, daily = f"SP-COP-{name}", [], {}
    for s in STUDY:
        cfg = Config(n_scen=s)
        jobs, skipped = make_jobs(prices, fcr, forecasts, days, {arm: ("SP-COP-", *pair)}, cfg)
        bids = solve_all(jobs, args.workers, log)
        x, _ = settle_bids([read_bid(a) for a in bids], prices, fcr, cfg)
        x, t = x[x["status"] == "ok"], solver_log(bids)
        daily[s] = x.set_index("delivery_date")["pnl_eur"] / cfg.asset.p_mw
        rows.append({"scenarios": s, "days": len(x), "skipped": len(skipped), "eur_per_mw_day": daily[s].mean(),
                     "curtail_day_share": (x["curtailed_mwh"] > 0).mean(),
                     "imbalance_eur_mw_day": x["curtail_eur"].mean() / cfg.asset.p_mw,
                     **{f"{stage}_solve_{p}": g["solve_s"].quantile(v) for stage, g in t.groupby("stage")
                        for p, v in (("p50", 0.5), ("p95", 0.95))},
                     "not_optimal": (t["status"] != "optimal").sum(), "gap_max": t["mip_gap"].max()})
    out = pd.DataFrame(rows)
    out["pct_of_largest"] = 100 * out["eur_per_mw_day"] / out["eur_per_mw_day"].iloc[-1]
    for i, s in enumerate(STUDY[:-1]):
        x = (daily[s] - daily[STUDY[-1]]).dropna().to_numpy()
        out.loc[i, ["ci_lo", "ci_hi"]] = scoring.block_bootstrap_ci(x, np.ones(len(x)))
    write_parquet(out, DATA / "scores" / f"{args.out}_study.parquet")
    near = out.loc[(out["pct_of_largest"] - 100).abs() <= 0.5, "scenarios"]
    log.info("REPORT scenario-count study, %s, %d days %s .. %s (every %d); ci = difference to S = %d in EUR/MW/day, "
             "95%% block bootstrap over the sampled days:\n%s", arm, len(days), days[0], days[-1], args.every or 5,
             STUDY[-1], out.round(3).to_string(index=False))
    log.info("REPORT smallest S within 0.5%% of S = %d (spec rule): %s", STUDY[-1], near.min() if len(near) else "none")


# ---------------------------------------------------------------- regret split and sensitivities

def under_pf_commitment(jobs: list[dict], r_pf: dict[date, list[int]]) -> list[dict]:
    """The second stage of each job alone, with PF's FCR MW instead of its own award (arm@PF of the regret split)."""
    out = []
    for j in jobs:
        if j["day"] in r_pf:
            r = r_pf[j["day"]]
            key = hashlib.sha256(repr((j["key"], AT_PF, r)).encode()).hexdigest()[:16]
            out.append({**j, "arm": j["arm"] + AT_PF, "stages": j["stages"][1:], "r": r, "key": key})
    return out


def run_arms(prices, fcr, forecasts, days, pairs, sp_cop: list[str], cfg: Config, workers: int, log,
             at_pf: bool = False) -> pd.DataFrame:
    """battery.py's arms on every pair and SP-COP on those named, settled; raises if a check fails."""
    medians = forecasts.loc[forecasts["delivery_date"].isin(days),
                            ["model", "delivery_date", "event_ts", "inputs_available_max", "q50"]]
    n = max(workers, 1)
    det = pd.concat([x for x, _ in parallel(deterministic, [
        (prices, fcr, medians, days[i::n], cfg.asset, cfg.rule, pairs, at_pf) for i in range(n) if days[i::n]], workers)])
    jobs, skipped = make_jobs(prices, fcr, forecasts, days, {f"SP-COP-{x}": ("SP-COP-", *pairs[x]) for x in sp_cop}, cfg)
    if at_pf:
        pf = det[(det["arm"] == "PF") & (det["status"] == "ok")]
        mw = pf[[f"r_b{b}" for b in range(N_BLOCKS)]].astype(int).to_numpy().tolist()
        jobs += under_pf_commitment(jobs, dict(zip(pf["delivery_date"], mw)))
    bids = solve_all(jobs, workers, log)
    curves, _ = settle_bids([read_bid(a) for a in bids], prices, fcr, cfg)
    daily = pd.concat([det, curves, pd.DataFrame(skipped)], ignore_index=True)

    ok = daily[daily["status"] == "ok"]
    excess = (ok["pnl_eur"] - ok["delivery_date"].map(ok[ok["arm"] == "PF"].set_index("delivery_date")["pnl_eur"])).max()
    limit = np.where(ok["arm"].str.startswith("SP-COP-"), 1e-4, EPS)
    bad = [p for p, hit in (("identity", (ok["identity_err_eur"] > limit).any()), ("PF dominance", excess > EPS),
                            ("schedules", (ok.loc[~ok["arm"].str.startswith("SP-COP-"), "violations"] != "").any()),
                            ("delivered schedule", (ok["violations_delivered"] != "").any()),
                            ("scenario feasibility", any(a["scenarios_infeasible"] for a in bids))) if hit]
    if bad:
        raise SystemExit("battery checks failed: " + ", ".join(bad))
    solves = solver_log(bids)
    log.info("REPORT checks passed (identity max %.2g EUR, PF dominance, feasibility, all must hold); arm-days not "
             "solved: %d; SP-COP stages %d, not proven optimal %d, fallback %d", ok["identity_err_eur"].max(),
             (daily["status"] != "ok").sum(), len(solves), (solves["status"] != "optimal").sum() if bids else 0,
             solves["fallback"].sum() if bids else 0)
    return daily


def regret(prices, fcr, forecasts, days, pairs, args, log) -> None:
    """R3 in the main configuration: per day (private) and as means per arm, overall and per month."""
    cfg = Config(n_scen=args.scenarios)
    daily = run_arms(prices, fcr, forecasts, days, pairs, args.sp_cop, cfg, args.workers, log, at_pf=True)
    common = battery.common_days(daily)
    split = battery.regret_split(daily, common)
    table = battery.regret_summary(split, cfg.asset.p_mw)
    write_parquet(split, battery.OUT / "battery_regret_daily.parquet")
    write_parquet(table, DATA / "scores" / "battery_regret.parquet")
    log.info("REPORT regret split R3, %d common days %s .. %s (every %d), main configuration, EUR/MW/day: PF - arm = "
             "day-ahead-forecast regret (PF - arm under PF's FCR MW) + FCR-commitment regret (the rest); adds up to "
             "%g EUR on every day:\n%s", len(common), days[0], days[-1], args.every or 1, EPS,
             table[table["month"] == "all"].drop(columns="month").round(3).to_string(index=False))
    for part in ("da", "fcr"):
        log.info("REPORT %s regret per month, EUR/MW/day:\n%s", part, table.pivot(
            index="arm", columns="month", values=f"{part}_regret_eur_mw_day").round(2).to_string())


def grid_configs(n_scen: int = Config.n_scen) -> list[Config]:
    """The main configuration first, then wear x cycle cap, then the other FCR reserves at the main wear and cap."""
    main_cfg = Config(n_scen=n_scen)
    cells = [replace(main_cfg, asset=replace(main_cfg.asset, c_deg=c, n_cyc=n)) for c in WEAR for n in CYCLES]
    cells += [replace(main_cfg, rule=RULES[r]) for r in TAU_RULES]
    return [main_cfg, *(c for c in cells if c != main_cfg)]


def sensitivity(daily: pd.DataFrame, common: list[date], tests: list[tuple[str, str]], cfg: Config,
                phi: float) -> pd.DataFrame:
    """One configuration as rows (arm, vs): vs = "" is the arm's own P&L, else its difference to vs with a 95% CI."""
    c = daily[daily["delivery_date"].isin(common)]
    c = c.assign(pnl_eur=c["pnl_eur"] + (PHI - phi) * c["curtailed_mwh"])
    level = c.groupby("arm", sort=False)["pnl_eur"].mean() / cfg.asset.p_mw
    out = pd.DataFrame({"arm": level.index, "vs": "", "days": len(common), "eur_mw_day": level.to_numpy(),
                        "pct_of_pf": 100 * level.to_numpy() / level["PF"]})
    if tests:
        diff = differences(c, common, tests, cfg.asset.p_mw).rename(
            columns={"a": "arm", "b": "vs", "diff_eur_mw_day": "eur_mw_day"})
        out = pd.concat([out, diff[["arm", "vs", "days", "eur_mw_day", "ci_lo", "ci_hi"]]], ignore_index=True)
    setting = {"c_deg": cfg.asset.c_deg, "n_cyc": cfg.asset.n_cyc, "fcr_rule": cfg.rule.name, "phi": phi}
    return pd.DataFrame(setting, index=out.index).join(out)


def order_changes(table: pd.DataFrame) -> pd.DataFrame:
    """Pairs of arms whose order is the reverse of the one in the main configuration (the table's first rows). clear: the
    95% CI here excludes 0, so it is more than two tied arms changing places."""
    diff, setting = table[table["vs"] != ""], ["c_deg", "n_cyc", "fcr_rule", "phi"]
    main_rows = (diff[setting] == diff[setting].iloc[0]).all(axis=1)
    ref = diff[main_rows].set_index(["arm", "vs"])[["eur_mw_day", "ci_lo", "ci_hi"]].add_suffix("_main")
    x = diff.join(ref, on=["arm", "vs"])
    return x[x["eur_mw_day"] * x["eur_mw_day_main"] < 0].assign(clear=lambda y: y["ci_lo"] * y["ci_hi"] > 0)


def grid(prices, fcr, forecasts, days, pairs, args, log) -> None:
    """Every configuration on the same days: P&L, share of PF, and the differences between all arms that may offer FCR."""
    main_arm, done = next(iter(pairs)), []
    for cfg in grid_configs(args.scenarios):
        began = time.perf_counter()
        daily = run_arms(prices, fcr, forecasts, days, pairs, args.sp_cop, cfg, args.workers, log)
        done.append((cfg, daily, PHI))
        if len(done) == 1:
            done.append((cfg, daily, LOW_PHI))  # phi only prices what is curtailed: no bid changes
        log.info("REPORT wear %g EUR/MWh, %g cycles/day, FCR rule %s: %.0f s", cfg.asset.c_deg, cfg.asset.n_cyc,
                 cfg.rule.name, time.perf_counter() - began)
    common = sorted(set.intersection(*(set(battery.common_days(daily)) for _, daily, _ in done)))
    arms = [*(f"SP-COP-{x}" for x in args.sp_cop), *(f"PTO-{x}" for x in pairs), "FCR-MAX"]
    tests = list(combinations(arms, 2))  # the arm listed first minus the other
    table = pd.concat([sensitivity(daily, common, tests, cfg, phi) for cfg, daily, phi in done], ignore_index=True)
    write_parquet(table, DATA / "scores" / "battery_sensitivity.parquet")

    t = table.assign(setting=[f"{c:g}/{n:g}/{r.removesuffix('min').replace(DEFAULT_RULE, '20')}/{phi:g}" for c, n, r, phi
                              in zip(table["c_deg"], table["n_cyc"], table["fcr_rule"], table["phi"])])
    columns, level, diff = t["setting"].unique(), t[t["vs"] == ""], t[t["vs"] != ""]
    log.info("REPORT battery sensitivities %s, %d common days %s .. %s (every %d), columns = wear EUR/MWh / cycles per "
             "day / minutes of FCR reserve per side / phi EUR/MWh, the first is the main configuration; robustness only, "
             "not for choosing", ZONE, len(common), days[0], days[-1], args.every or 1)
    for title, value in (("EUR/MW/day", "eur_mw_day"), ("% of PF", "pct_of_pf")):
        log.info("REPORT %s:\n%s", title, level.pivot(index="arm", columns="setting", values=value).loc[
            level["arm"].unique(), columns].round(1).to_string())
    main_pairs = {(f"{f}{main_arm}", f"{f}{x}") for f in ("SP-COP-", "PTO-") for x in pairs}
    asked = [x for x in tests if x in main_pairs | {(f"SP-COP-{x}", f"PTO-{x}") for x in args.sp_cop}]
    text = [f"{x:.1f}{'*' if lo * hi > 0 else ''}" for x, lo, hi in zip(diff["eur_mw_day"], diff["ci_lo"], diff["ci_hi"])]
    log.info("REPORT differences arm - vs, EUR/MW/day (* = 95%% CI of the 7-day moving-block bootstrap excludes 0, not "
             "adjusted for the number of comparisons):\n%s", diff.assign(text=text).pivot(
                 index=["arm", "vs"], columns="setting", values="text").loc[asked, columns].to_string())
    changes = order_changes(t)
    best = level[level["arm"].isin(arms)].pivot(index="arm", columns="setting", values="eur_mw_day").idxmax()
    cols = ["setting", "arm", "vs", "eur_mw_day", "ci_lo", "ci_hi", "eur_mw_day_main", "ci_lo_main", "ci_hi_main", "clear"]
    log.info("REPORT does the order of the %d arms that may offer FCR change? Best arm per configuration: %s. Reversed "
             "pairs: %d over %d configurations of %d pairs each, %d of them clear:\n%s", len(arms),
             best.value_counts().to_dict(), len(changes), len(columns) - 1, len(tests), changes["clear"].sum(),
             changes[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
