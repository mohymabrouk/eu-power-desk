"""Settlement engine and feasibility checker for the DE-LU battery (quant-dev spec, sections 4 and 5).

Independent of the optimiser on purpose: it reads only a strategy's artefact (`Bid`) and realised data, never
optimiser internals, and it does not import battery.py. It finds FCR blocks from the realised FCR table's
[block_start_ts, block_end_ts) and re-simulates the state of charge itself, so the reconciliation
R1 (settle(PF schedule) == PF objective, to 1e-6 EUR) catches unit, sign, Delta, block and DST bugs.

Settlement of one delivery day (spec section 4):
1. FCR cash = sum_b r_b * pi_b with the German settlement capacity price (EUR/MW per 4-h block; the per-block
   reading is the spec's, see the open question in context.md). Price-taker: the offered MW are awarded.
2. DA clearing per quarter-hour: a sell step is accepted if its limit <= lambda_t, a buy step if its limit >= lambda_t;
   ties fully accepted (documented simplification); limit NaN = price-independent (always accepted). DA cash is
   paid on the accepted volume.
3. Physical re-simulation of the SoC with the FCR band: the net accepted position is delivered; volume that breaks
   power headroom, the SoC band, the daily cycle cap or the terminal SoC is curtailed and charged at |lambda_t| + phi
   (imbalance proxy; spec phi in {50, 100}). A deterministic schedule never needs it; bid curves (stochastic.py) do
   whenever the realised prices accept a mix of steps that no scenario had. What is delivered is always a feasible
   schedule and curtailing always costs money, so PF dominance (R2) holds for curves too.
4. Degradation c_deg * throughput (charge + discharge, grid side, after curtailment).
5. A ledger row per cash flow: (delivery_date, ts, reason in {fcr, da, curtail, degr}, market, side, qty, unit,
   price, cash_eur).
FCR activation energy is taken as zero-mean and unpaid: the SoC band is its only footprint (spec section 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

DT_H = 0.25  # hours per quarter-hour
TOL = 1e-6  # MW / MWh tolerance of the checker and of curtailment (solver tolerances are ~1e-7)
PHI = 100.0  # EUR/MWh imbalance proxy on curtailed volume (spec sensitivity {50, 100}; the conservative end)
LEDGER_COLUMNS = ["delivery_date", "ts", "reason", "market", "side", "qty", "unit", "price", "cash_eur"]


@dataclass(frozen=True)
class Asset:
    """The battery (quant-dev spec section 3): 10 MW / 20 MWh, 0.95 each way, SoC kept in [5%, 95%] of E.

    Every day starts at soc_start * E and must end at or above soc_end * E (days are settled independently, so the
    perfect-foresight bound holds day by day). c_deg is EUR per MWh of throughput (charge + discharge, grid side);
    n_cyc caps the energy discharged per day at n_cyc * E."""
    p_mw: float = 10.0
    e_mwh: float = 20.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_start: float = 0.5
    soc_end: float = 0.5
    c_deg: float = 10.0
    n_cyc: float = 1.5

    @property
    def e_min(self) -> float:
        return self.soc_min * self.e_mwh

    @property
    def e_max(self) -> float:
        return self.soc_max * self.e_mwh

    @property
    def e0(self) -> float:
        return self.soc_start * self.e_mwh

    @property
    def e_target(self) -> float:
        return self.soc_end * self.e_mwh


@dataclass(frozen=True)
class FcrRule:
    """German FCR rules for a battery (LER): r_b MW of FCR keep tau_h hours of full power in reserve on each side of the
    SoC (band [E_min + r tau / eta_d, E_max - r tau eta_c], at both ends of every quarter-hour), and P >= kappa * r."""
    name: str
    tau_h: float
    kappa: float = 1.25

    def r_max(self, p_mw: float) -> int:
        """Largest whole-MW FCR offer the power allows (P / kappa, rounded down; whole MW, minimum 1 MW)."""
        return int(math.floor(p_mw / self.kappa + 1e-9))


# The switch for the FCR sensitivity. Default "de2026": TSOs' PQ-Bedingungen v1.06 (2026-10-07), section 3.1.6:
# SoC band P_FCR x 1/3 h on each side in normal operation (eq. 3.7/3.8) and P_max >= 1.25 x FCR (eq. 3.9).
# "15min" / "30min": the spec's tau_LER criteria; 4/5 of rated power (APG) is the same kappa = 1.25.
# "35min": 30 + 5 min, if the SO GL Art. 156(11) cost-benefit analysis raises the criterion (context.md Findings).
RULES = {
    "de2026": FcrRule("de2026", 1 / 3),
    "15min": FcrRule("15min", 0.25),
    "30min": FcrRule("30min", 0.5),
    "35min": FcrRule("35min", 35 / 60),
}
DEFAULT_RULE = "de2026"


@dataclass(frozen=True)
class Bid:
    """A strategy's artefact for one delivery day: everything the settlement reads besides realised data.

    fcr: whole MW offered per FCR block, indexed by block start (UTC).
    da:  DA orders, one row per (quarter-hour, step): event_ts (UTC), limit_eur_mwh (NaN = price-independent),
         sell_mw, buy_mw (MW over the quarter-hour, >= 0). A deterministic schedule has one NaN-limit row per
         quarter-hour; a bid curve (the SP arms' seam) has K rows per quarter-hour with limit prices."""
    delivery_date: date
    fcr: pd.Series
    da: pd.DataFrame


def schedule_bid(d: date, block_starts, r, event_ts, sell_mw, buy_mw) -> Bid:
    """A price-independent bid: FCR MW per block and a fixed sell / buy power per quarter-hour."""
    fcr = pd.Series(np.asarray(r, dtype=int), index=pd.DatetimeIndex(block_starts), name="fcr_mw")
    da = pd.DataFrame({"event_ts": pd.DatetimeIndex(event_ts), "limit_eur_mwh": np.nan,
                       "sell_mw": np.asarray(sell_mw, dtype=float), "buy_mw": np.asarray(buy_mw, dtype=float)})
    return Bid(d, fcr, da)


# ---------------------------------------------------------------- feasibility checker

def check(c, d, r_qh, asset: Asset, rule: FcrRule, dt_h: float = DT_H, tol: float = TOL) -> list[str]:
    """Independent feasibility check of one day's schedule; returns the rules it breaks (empty list = feasible).

    c, d: charge / discharge power per quarter-hour (MW, grid side); r_qh: FCR MW held in each quarter-hour.
    Re-integrates the SoC from c and d itself (never trusts an optimiser's e_t)."""
    c, d, r = (np.asarray(x, dtype=float) for x in (c, d, r_qh))
    out = []
    if not (np.isfinite(c).all() and np.isfinite(d).all() and np.isfinite(r).all()):
        return ["non-finite power"]
    if (c < -tol).any() or (d < -tol).any():
        out.append("negative power")
    both = int((np.minimum(c, d) > tol).sum())
    if both:
        out.append(f"charge and discharge at once in {both} quarter-hours")
    if (np.abs(r - np.rint(r)) > tol).any() or (r < -tol).any():
        out.append("FCR not in whole non-negative MW")
    if (rule.kappa * r > asset.p_mw + tol).any():
        out.append("FCR above P / kappa")
    if (c + r > asset.p_mw + tol).any() or (d + r > asset.p_mw + tol).any():
        out.append("power headroom (c or d + r > P)")
    e = asset.e0 + np.concatenate([[0.0], np.cumsum((asset.eta_c * c - d / asset.eta_d) * dt_h)])
    r_edge = np.maximum(np.r_[r[:1], r], np.r_[r, r[-1:]])  # boundary k ends quarter-hour k-1 and starts k
    if (e < asset.e_min + r_edge * rule.tau_h / asset.eta_d - tol).any():
        out.append("SoC below E_min / FCR band")
    if (e > asset.e_max - r_edge * rule.tau_h * asset.eta_c + tol).any():
        out.append("SoC above E_max / FCR band")
    if d.sum() * dt_h > asset.n_cyc * asset.e_mwh + tol:
        out.append("daily cycle cap")
    if e[-1] < asset.e_target - tol:
        out.append("terminal SoC below target")
    return out


# ---------------------------------------------------------------- settlement

def clear(da: pd.DataFrame, lam: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Accepted sell and buy power per quarter-hour of lam's index (ties accepted, NaN limit = any price)."""
    pos = lam.index.get_indexer(pd.DatetimeIndex(da["event_ts"]))
    if (pos < 0).any():
        raise ValueError(f"{int((pos < 0).sum())} DA orders for quarter-hours without a realised price")
    price = lam.to_numpy(dtype=float)[pos]
    limit = da["limit_eur_mwh"].to_numpy(dtype=float)
    free = np.isnan(limit)
    sell = np.where(free | (limit <= price), da["sell_mw"].to_numpy(dtype=float), 0.0)
    buy = np.where(free | (limit >= price), da["buy_mw"].to_numpy(dtype=float), 0.0)
    n = len(lam)
    return np.bincount(pos, sell, minlength=n), np.bincount(pos, buy, minlength=n)


def fcr_per_quarter_hour(fcr: pd.Series, blocks: pd.DataFrame, event_ts: pd.DatetimeIndex) -> np.ndarray:
    """FCR MW held in each quarter-hour: the offer of the realised block [block_start_ts, block_end_ts) holding it."""
    blocks = blocks.sort_values("block_start_ts")
    starts = pd.DatetimeIndex(blocks["block_start_ts"])
    ends = pd.DatetimeIndex(blocks["block_end_ts"])
    unknown = fcr.index.difference(starts)
    if len(unknown):
        raise ValueError(f"FCR offer for blocks without a realised price: {list(unknown)}")
    i = starts.searchsorted(event_ts, side="right") - 1
    if (i < 0).any() or (event_ts >= ends[np.clip(i, 0, None)]).any():
        raise ValueError("quarter-hours outside the realised FCR blocks")
    return fcr.reindex(starts, fill_value=0).to_numpy(dtype=float)[i]


def deliver(c, d, r_qh, asset: Asset, rule: FcrRule, dt_h: float = DT_H, tol: float = TOL):
    """Physical re-simulation in time order: the part of c / d (never both in one quarter-hour) that breaks power
    headroom, the cycle cap, the SoC band (at both ends of the quarter-hour) or the terminal SoC is curtailed.

    The SoC limits are first tightened backwards, so that the volumes still to come can always reach every later limit
    (a block with more FCR, the end of the day): a sale is cut as soon as no later purchase could make up for it.
    Returns (delivered c, delivered d, SoC at n+1 boundaries)."""
    c, d, r = (np.asarray(x, dtype=float) for x in (c, d, r_qh))
    n = len(c)
    head = np.maximum(asset.p_mw - r, 0.0)
    c_max, d_max = np.minimum(c, head), np.minimum(d, head)
    used = np.minimum(np.cumsum(d_max) * dt_h, asset.n_cyc * asset.e_mwh)  # the cycle cap drops the latest discharges
    d_max = np.minimum(d_max, np.diff(used, prepend=0.0) / dt_h)
    r_end = np.maximum(r, np.r_[r[1:], r[-1:]])  # the end of quarter-hour t is also the start of t + 1
    low = asset.e_min + r_end * rule.tau_h / asset.eta_d
    high = asset.e_max - r_end * rule.tau_h * asset.eta_c
    low[-1] = max(low[-1], asset.e_target)
    for t in range(n - 2, -1, -1):
        low[t] = max(low[t], low[t + 1] - asset.eta_c * c_max[t + 1] * dt_h)
        high[t] = min(high[t], high[t + 1] + d_max[t + 1] * dt_h / asset.eta_d)
    c_out, d_out, e = c.copy(), d.copy(), np.empty(n + 1)
    e[0] = asset.e0
    for t in range(n):
        dd = min(d_max[t], max((e[t] - low[t]) * asset.eta_d / dt_h, 0.0))
        cc = min(c_max[t], max((high[t] - e[t]) / (asset.eta_c * dt_h), 0.0))
        d_out[t] = d[t] if d[t] - dd <= tol else dd  # a feasible schedule is settled exactly as bid
        c_out[t] = c[t] if c[t] - cc <= tol else cc
        e[t + 1] = e[t] + (asset.eta_c * c_out[t] - d_out[t] / asset.eta_d) * dt_h
    return c_out, d_out, e


def settle(bid: Bid, lam: pd.Series, fcr_price: pd.DataFrame, asset: Asset, rule: FcrRule,
           phi: float = PHI) -> tuple[pd.DataFrame, dict]:
    """Settle one day's bid on realised data. Returns (ledger rows, totals).

    lam: realised DA price (EUR/MWh) per quarter-hour of the day, indexed by event_ts (UTC, 15-min);
    fcr_price: the day's realised FCR blocks: block_start_ts, block_end_ts and settlement_price_eur_mw
    (EUR/MW per block)."""
    ts = pd.DatetimeIndex(lam.index)
    if lam.isna().any() or len(ts) < 1:
        raise ValueError("realised prices incomplete")
    if len(ts) > 1 and ((ts[1:] - ts[:-1]) != pd.Timedelta(hours=DT_H)).any():
        raise ValueError("realised prices are not on a gap-free 15-min grid")
    price = lam.to_numpy(dtype=float)
    blocks = fcr_price.sort_values("block_start_ts")
    r_qh = fcr_per_quarter_hour(bid.fcr, blocks, ts)
    sell, buy = clear(bid.da, lam)
    violations = check(buy, sell, r_qh, asset, rule)  # the accepted volumes, before any curtailment

    net = sell - buy  # the exchange position; the battery delivers the net
    c_plan, d_plan = np.maximum(-net, 0.0), np.maximum(net, 0.0)
    c, d, e = deliver(c_plan, d_plan, r_qh, asset, rule)
    curtailed = (c_plan - c + d_plan - d) * DT_H
    throughput = (c + d) * DT_H

    pi = blocks.set_index("block_start_ts")["settlement_price_eur_mw"].reindex(bid.fcr.index).to_numpy(dtype=float)
    r = bid.fcr.to_numpy(dtype=float)
    parts = [
        pd.DataFrame({"ts": bid.fcr.index, "reason": "fcr", "market": "FCR", "side": "sell", "qty": r, "unit": "MW",
                      "price": pi, "cash_eur": r * pi}),
    ]
    for side, mw, sign in (("sell", sell, 1.0), ("buy", buy, -1.0)):
        k = mw > 0
        parts.append(pd.DataFrame({"ts": ts[k], "reason": "da", "market": "DA", "side": side, "qty": mw[k] * DT_H,
                                   "unit": "MWh", "price": price[k], "cash_eur": sign * price[k] * mw[k] * DT_H}))
    k = curtailed > 0
    cost = np.abs(price[k]) + phi
    parts.append(pd.DataFrame({"ts": ts[k], "reason": "curtail", "market": "imbalance", "side": "curtail",
                               "qty": curtailed[k], "unit": "MWh", "price": cost, "cash_eur": -cost * curtailed[k]}))
    k = throughput > 0
    parts.append(pd.DataFrame({"ts": ts[k], "reason": "degr", "market": "-", "side": "-", "qty": throughput[k],
                               "unit": "MWh", "price": asset.c_deg, "cash_eur": -asset.c_deg * throughput[k]}))
    ledger = pd.concat([p for p in parts if len(p)], ignore_index=True)
    ledger.insert(0, "delivery_date", bid.delivery_date)
    ledger = ledger[LEDGER_COLUMNS]

    cash = ledger.groupby("reason")["cash_eur"].sum()
    totals = {f"{k}_eur": float(cash.get(k, 0.0)) for k in ("fcr", "da", "curtail", "degr")}
    totals |= {
        "pnl_eur": float(ledger["cash_eur"].sum()),
        "curtailed_mwh": float(curtailed.sum()),
        "throughput_mwh": float(throughput.sum()),
        "cycles": float(d.sum() * DT_H / asset.e_mwh),
        "soc_end_mwh": float(e[-1]),
        "terminal_shortfall_mwh": float(max(asset.e_target - e[-1], 0.0)),
        "fcr_mw_mean": float(r.mean()) if len(r) else 0.0,
        "fcr_blocks": int((r > 0).sum()),
        "violations": "; ".join(violations),
        "violations_delivered": "; ".join(check(c, d, r_qh, asset, rule, tol=1e-4)),  # must be empty for every arm
    }
    return ledger, totals
