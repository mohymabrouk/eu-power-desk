"""Daily live battery bids for DE-LU: the parts of the jobs bid-fcr, bid-da and seed-bids of daily.py.

Simulated: nothing is sent to an exchange or a TSO. Each bid is one JSON file per (delivery day D, stage, strategy),
data/live/bids/D/<stage>_<strategy>.json, written once and stamped like the forecasts; it counts only with a verified
RFC 3161 token from before the stage's decision (common.DECISIONS: FCR 07:30, day-ahead 11:30 Berlin on D-1). The job
code, the stamps, the log and the alerts are in daily.py; this module reads no live file itself.

Strategies, issued side by side on the same forecast, with the battery, the FCR rule and the settings of the validation
runs: PTO (battery.py, schedule on the median) and SP-COP (stochastic.py, bid curves from copula scenarios). PRIMARY is
the one reported first; both are recorded. PTO goes first: it takes a second, so a slow SP-COP cannot delay it.

Stages
  FCR  whole MW per 4-h block. Day-ahead forecast: A3_NOCOV, issued at 14:22 on D-2. FCR prices: battery.fcr_forecast.
  DA   day-ahead orders with the FCR MW of the strategy's own on-time FCR bid (price-taker: taken as fully awarded; no
       bid on time: 0 MW). Forecast: the morning weather forecast, waited for until WX_UNTIL.

Fallbacks (quant-dev spec section 7), `fallback_level` in the file and in the log:
  0, 1, ..  position of the forecast used in LADDER[stage]
  5         SP-COP failed, found nothing in time or ended with a gap above 1%: the schedule on the same median instead
  6         no bid could be made until LAST_CALL: no trade. No FCR in stage 1, no day-ahead orders in stage 2. Every day
            starts at half charge and has to end there at least, so doing nothing is feasible with any FCR the battery
            may offer (the FCR band around half charge allows 8 MW); settle.check confirms it before the file is written
Every bid is settled on the forecast (PTO) or on its scenarios (SP-COP) before it is written: broken limits, or a value
other than the optimiser's, count as a failure.

SP-COP needs past forecasts of the model it bids on. seed() builds them once from validation and from LIVE_FROM on, made
afterwards but out of sample; later days come from the stamped live files. The test window is refused everywhere.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import battery, scoring, settle, stochastic
from .battery import EPS, N_BLOCKS, ZONE, block_starts, blocks_of, check_inputs
from .common import DATA, berlin_ts, now_utc, redact
from .features import decision_ts, slots, target_index, to_quarter_hours
from .scoring import QCOLS

STRATEGIES = ("PTO", "SP-COP")  # in the order they are issued
PRIMARY = "SP-COP"  # the spec's; tied with PTO on validation (224.4 vs 223.7 EUR/MW/day on the weather forecasts)
CFG = stochastic.Config()  # 10 MW / 20 MWh, 10 EUR/MWh wear, 1.5 cycles a day, FCR rule de2026; 50 scenarios, 8 levels
LADDER = {"FCR": ("A3_NOCOV", "A0_EPF"), "DA": ("A2_WX_CAL", "A2_WX", "A3_NOCOV", "A0_EPF")}
WEATHER = ("A2_WX_CAL", "A2_WX")
MEDIAN_INSTEAD, NO_TRADE = 5, 6  # fallback levels after those of the ladder
WX_UNTIL = (10, 50)  # Berlin on D-1: from here on the day-ahead stage no longer waits for the weather forecast
LAST_CALL = {"FCR": pd.Timedelta(minutes=45), "DA": pd.Timedelta(minutes=6)}  # this close to the decision: no trade
NO_SOLVE = pd.Timedelta(minutes=6)  # ... and this close no optimiser is started any more
LIVE_FROM = scoring.TEST[1] + timedelta(days=1)  # first delivery day after the locked test window
FORECASTS = DATA / "forecasts"
SEED = {"A3_NOCOV": "a3_validation", "A0_EPF": "a0_validation", "A2_WX": "a2_weather_validation",
        "A2_WX_CAL": "recal_validation"}  # model -> table with its validation forecasts
HISTORY_COLS = ["model", "zone", "delivery_date", "event_ts", "issued_ts", "inputs_available_max", *QCOLS]
CENT_EUR = 0.01  # tolerance of the value check; the solvers are exact to ~1e-6 EUR


def models_now(d: date, stage: str, now) -> tuple[str, ...]:
    """The forecasts a bid may be based on at this moment, best first."""
    if stage == "DA" and now < berlin_ts(d - timedelta(days=1), *WX_UNTIL):
        return WEATHER
    return LADDER[stage]


# ---------------------------------------------------------------- one bid

def verify(bid: settle.Bid, lam: np.ndarray, w: np.ndarray, pi: np.ndarray, objective: float) -> None:
    """Settle the bid on the prices it was optimised on: it must break no limit and be worth what the optimiser says."""
    d, starts = bid.delivery_date, block_starts(bid.delivery_date)
    blocks = pd.DataFrame({"block_start_ts": starts, "block_end_ts": [*starts[1:], pd.Timestamp(berlin_ts(d, 24))],
                           "settlement_price_eur_mw": pi})
    tot = [settle.settle(bid, pd.Series(x, index=target_index(d)), blocks, CFG.asset, CFG.rule)[1] for x in lam]
    broken = sorted({t["violations"] for t in tot} - {""})
    if broken:
        raise RuntimeError(f"the bid breaks a limit: {'; '.join(broken)}")
    value = float(w @ [t["pnl_eur"] for t in tot])
    if not abs(value - objective) <= CENT_EUR:
        raise RuntimeError(f"the bid is worth {value:.2f} EUR, the optimiser says {objective:.2f}")


def on_median(d: date, q: np.ndarray, pi: np.ndarray, r) -> tuple[settle.Bid, dict]:
    """PTO: the schedule that is best at the median; r = fixed FCR MW per block, or None to choose them."""
    ts, median = target_index(d), q[:, QCOLS.index("q50")]
    sol = battery.solve_day(median, blocks_of(ts), pi, CFG.asset, CFG.rule, r_fixed=r)
    if sol.status != "optimal":
        raise RuntimeError(f"no schedule: {sol.status}")
    bid = battery.to_bid(d, ts, block_starts(d), sol)
    verify(bid, median[None], np.ones(1), pi, sol.objective)
    return bid, {"solver": {"status": sol.status, "mip_gap": sol.mip_gap, "solve_s": round(sol.solve_s, 3),
                            "objective_eur": sol.objective}}


def on_scenarios(d: date, stage: str, q: np.ndarray, pi: np.ndarray, r, past: pd.DataFrame,
                 prices: pd.DataFrame) -> tuple[settle.Bid, dict]:
    """SP-COP: one stage of stochastic.solve_job (same random numbers, same checks) with FCR MW r given from outside.

    past: the model's earlier forecasts; prices: rows public before the decision."""
    began = time.perf_counter()
    refuse_test_days(past)
    prices = prices[prices["delivery_date"].isin(set(past["delivery_date"]))]
    lam_past = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh"]])
    per_day = prices.groupby("delivery_date").agg(available_ts=("available_ts", "max"),
                                                  resolution_min=("resolution_min", "max"))
    z = stochastic.history(stochastic.pit_scores(past.sort_values("event_ts"), lam_past.set_index("event_ts")["price_eur_mwh"]),
                           per_day, d, stage)
    if len(z) < stochastic.MIN_HISTORY:
        raise RuntimeError(f"{len(z)} past days with a forecast and prices, {stochastic.MIN_HISTORY} needed")
    ts, seed = target_index(d), [d.toordinal(), ("FCR", "DA").index(stage)]
    paths = stochastic.draw_paths(q, slots(ts), stochastic.correlation(z.to_numpy()), seed)
    kept, w = stochastic.fast_forward(paths, CFG.n_scen)
    lam = paths[kept]
    grid = stochastic.price_grid(lam, w, CFG.n_levels)
    scenarios_s = time.perf_counter() - began
    sol = stochastic.solve_curves(lam, w, grid, blocks_of(ts), pi, CFG, r)
    if not sol.mip_gap <= stochastic.MAX_GAP:
        raise RuntimeError(f"no usable solution: {sol.status}, gap {sol.mip_gap:.3g}, {sol.solve_s:.0f} s")
    bid = stochastic.curve_bid(d, ts, block_starts(d), grid, sol.r, sol.sell, sol.buy)
    verify(bid, lam, w, pi, sol.objective)
    return bid, {"history": {"days": len(z), "first": str(z.index[0]), "last": str(z.index[-1]),
                             "sha256": hashlib.sha256(z.to_numpy().tobytes()).hexdigest(),
                             "available_max": per_day.loc[z.index, "available_ts"].max().isoformat()},
                 "solver": {"status": sol.status, "mip_gap": sol.mip_gap, "solve_s": round(sol.solve_s, 3),
                            "scenarios_s": round(scenarios_s, 3), "objective_eur": sol.objective, "seed": seed}}


def make(strategy: str, d: date, stage: str, models: tuple[str, ...], forecast, history, pi, r, log) -> tuple[dict | None, list[str]]:
    """(artefact, why it is not level 0) from the best forecast that gives a bid; (None, reasons) if none does.

    forecast(model) -> (D's rows, {"file", "sha256"}) or None; history(model) -> (its earlier forecasts, prices public
    before the decision), called only for SP-COP; pi: battery.fcr_forecast's answer; r: FCR MW fixed for stage 2."""
    why = []
    if pi is None and stage == "FCR":
        return None, ["no FCR price expectation (too few public FCR results)"]
    pi_hat, newest = pi or (np.zeros(N_BLOCKS), None)  # with the FCR MW fixed their price changes no decision
    for model in models:
        level = LADDER[stage].index(model)
        try:
            found = forecast(model)
            if found is None:
                why.append(f"no {model} forecast")
                continue
            rows, source = found
            q, used = rows[QCOLS].to_numpy(dtype=float), rows["inputs_available_max"].max()
            scoring.check_quantiles(q)
            check_inputs(model, d, stage, used if newest is None else max(used, newest))
            bid = None
            if strategy == "SP-COP":
                try:
                    bid, info = on_scenarios(d, stage, q, pi_hat, r, *history(model))
                    used = max(used, pd.Timestamp(info["history"]["available_max"]))
                except Exception as e:  # the spec's level 5: the deterministic bid on the same forecast
                    log.error("%s %s %s on %s failed:\n%s", strategy, d, stage, model, redact(traceback.format_exc()))
                    why.append(f"SP-COP failed on {model} ({reason(e)}), so its bid is the schedule on the median")
                    level = MEDIAN_INSTEAD
            if bid is None:
                bid, info = on_median(d, q, pi_hat, r)
        except Exception as e:
            log.error("%s %s %s: no bid from %s:\n%s", strategy, d, stage, model, redact(traceback.format_exc()))
            why.append(f"{model}: {reason(e)}")
            continue
        made = {"fallback_level": level, "forecast_model": model, "forecast": source,
                "fcr_price_expected": None if pi is None else [round(float(x), 4) for x in pi_hat],
                "inputs_available_max": max(x for x in (used, newest) if x is not None).isoformat(), **info}
        return artefact(strategy, bid, stage, made), why
    return None, why


def no_trade(strategy: str, d: date, stage: str, r) -> dict:
    """The last level: no FCR in stage 1; in stage 2 no day-ahead orders, the FCR MW stay as they were bid."""
    r = np.zeros(N_BLOCKS, dtype=int) if r is None else np.asarray(r, dtype=int)
    idle = np.zeros(len(target_index(d)))
    broken = settle.check(idle, idle, r[blocks_of(target_index(d))], CFG.asset, CFG.rule)
    if broken:
        raise RuntimeError(f"doing nothing is not feasible with FCR {r.tolist()}: {'; '.join(broken)}")
    bid = settle.schedule_bid(d, block_starts(d), r, [], [], [])
    return artefact(strategy, bid, stage, {"fallback_level": NO_TRADE, "forecast_model": None, "forecast": None,
                                           "inputs_available_max": None})


def artefact(strategy: str, bid: settle.Bid, stage: str, made: dict) -> dict:
    """The file's content. The day-ahead orders of stage 1 are only a plan for choosing the FCR MW: they are not bid."""
    orders = []
    if stage == "DA":
        for side in ("sell", "buy"):
            for ts, limit, mw in bid.da[["event_ts", "limit_eur_mwh", f"{side}_mw"]].itertuples(index=False):
                if mw > 1e-9:
                    orders.append({"event_ts": ts.isoformat(), "side": side, "mw": float(mw),
                                   "limit_eur_mwh": None if np.isnan(limit) else float(limit)})
    code = {m.__name__.split(".")[-1]: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (battery, stochastic, settle)} | {"live_battery": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    d = bid.delivery_date
    return {"delivery_date": str(d), "stage": stage, "strategy": strategy, "primary": strategy == PRIMARY, "zone": ZONE,
            "simulated": True, "decision_ts": decision_ts(d, stage).isoformat(), "created_ts": now_utc().isoformat(), **made,
            "fcr_mw": [{"block_start_ts": t.isoformat(), "mw": int(x)} for t, x in bid.fcr.items()],
            "da_orders": orders,  # limit null = at any price
            "settings": {**asdict(CFG), "n_paths": stochastic.N_PATHS, "version": stochastic.VERSION}, "code_sha256": code}


def read_bid(art: dict) -> settle.Bid:
    """What the settlement needs from a file's content."""
    o = pd.DataFrame(art["da_orders"], columns=["event_ts", "side", "mw", "limit_eur_mwh"])
    da = pd.DataFrame({"event_ts": pd.to_datetime(o["event_ts"], utc=True), "limit_eur_mwh": o["limit_eur_mwh"].astype(float),
                       "sell_mw": o["mw"].where(o["side"] == "sell", 0.0).astype(float),
                       "buy_mw": o["mw"].where(o["side"] == "buy", 0.0).astype(float)})
    starts = pd.DatetimeIndex([pd.Timestamp(b["block_start_ts"]) for b in art["fcr_mw"]])
    return settle.Bid(date.fromisoformat(art["delivery_date"]),
                      pd.Series([b["mw"] for b in art["fcr_mw"]], index=starts, name="fcr_mw"), da)


def to_bytes(art: dict) -> bytes:
    """The file. A number JSON cannot hold raises: a stamped file must be readable anywhere."""
    return (json.dumps(art, indent=1, allow_nan=False) + "\n").encode()


def reason(e: Exception) -> str:
    return " ".join(redact(f"{type(e).__name__}: {e}")[:200].split())


# ---------------------------------------------------------------- past forecasts behind the correlation

def refuse_test_days(fc: pd.DataFrame) -> None:
    """The test window stays locked for the live bids, stamped pre-registration or not."""
    hit = fc.loc[fc["delivery_date"].between(*scoring.TEST), "delivery_date"]
    if len(hit):
        raise RuntimeError(f"past forecasts: {len(hit)} rows from the locked test window ({hit.min()} .. {hit.max()})")


def seed(d: date, prices: pd.DataFrame, wx: pd.DataFrame, pipeline) -> pd.DataFrame:
    """Past DE-LU forecasts of every model in LADDER before the first live day d: the validation forecasts, and
    LIVE_FROM .. d-1 forecast afterwards by the live jobs' code from prices public before each decision. `origin` says
    which. prices: DE-LU rows; wx: raw A2_WX forecasts of earlier days (daily.wx_history), which hold those days too."""
    from . import a0, a3, recal

    days = scoring.days_between(LIVE_FROM, d - timedelta(days=1))
    parts = [pd.read_parquet(FORECASTS / f"{table}.parquet", columns=HISTORY_COLS,
                             filters=[("zone", "==", ZONE), ("model", "==", model)]).assign(origin="validation")
             for model, table in SEED.items()]
    if days:
        raw = wx[wx["zone"] == ZONE]
        cal = recal.apply(raw, prices[prices["delivery_date"].isin(set(raw["delivery_date"]))], days)
        back = [a0.run(prices, days, models={"A0_EPF": a0.MODELS["A0_EPF"]})[0],
                a3.run(prices, days, pipeline, model="A3_NOCOV", with_covariates=False)[0],
                raw[raw["delivery_date"].isin(days)], cal]
        parts += [x[HISTORY_COLS].assign(origin="backfill") for x in back if len(x)]
    out = scoring.clip_to_limits(pd.concat(parts, ignore_index=True))
    refuse_test_days(out)
    if (out["inputs_available_max"] >= out["issued_ts"]).any() or out.duplicated(["model", "event_ts"]).any():
        raise RuntimeError("past forecasts: an input published after its decision, or a day twice")
    return out


# ---------------------------------------------------------------- settlement

def settle_day(d: date, bids: dict[str, tuple[settle.Bid, dict]], prices: pd.DataFrame,
               fcr: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(one row per strategy next to perfect foresight, alerts) for a delivery day; no rows while the day-ahead prices
    or the FCR results are incomplete. bids: strategy -> (bid, columns to keep); prices, fcr: DE-LU / German rows of d."""
    lam = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh"]]).set_index("event_ts")["price_eur_mwh"]
    lam, fcr = lam.reindex(target_index(d)), fcr.sort_values("block_start_ts")
    if lam.isna().any() or len(fcr) != N_BLOCKS or fcr["settlement_price_eur_mw"].isna().any():
        return pd.DataFrame(), []
    asset, rule, alerts = CFG.asset, CFG.rule, []
    pf = battery.solve_day(lam, blocks_of(lam.index), fcr["settlement_price_eur_mw"], asset, rule)
    best = np.nan
    if pf.status == "optimal":
        best = settle.settle(battery.to_bid(d, lam.index, block_starts(d), pf), lam, fcr, asset, rule)[1]["pnl_eur"]
        if abs(best - pf.objective) > EPS:
            alerts.append(f"{d}: perfect foresight settles at {best:.2f} EUR, its optimiser says {pf.objective:.2f}")
    else:
        alerts.append(f"{d}: perfect foresight not solved ({pf.status})")
    rows = []
    for strategy, (bid, extra) in bids.items():
        tot = settle.settle(bid, lam, fcr, asset, rule)[1]
        if tot["pnl_eur"] > best + EPS or tot["violations_delivered"]:
            alerts.append(f"{d} {strategy}: {tot['pnl_eur']:.2f} EUR vs {best:.2f} with perfect foresight, limits broken "
                          f"after curtailment: {tot['violations_delivered'] or 'none'}")
        rows.append({"delivery_date": str(d), "strategy": strategy, "pnl_eur": tot["pnl_eur"], "pf_eur": best,
                     "pnl_eur_mw": tot["pnl_eur"] / asset.p_mw, "pct_of_pf": 100 * tot["pnl_eur"] / best if best > 0 else np.nan,
                     **{k: tot[k] for k in ("fcr_eur", "da_eur", "curtail_eur", "degr_eur", "curtailed_mwh", "cycles",
                                            "soc_end_mwh", "fcr_mw_mean", "violations")}, **extra})
    return pd.DataFrame(rows), alerts
