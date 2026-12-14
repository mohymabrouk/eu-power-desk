"""Seasonal-naive baselines for 15-min day-ahead prices (research spec, section 4, arm A0).

A0: each quarter-hour of delivery day D is forecast by the price at the same Berlin clock time on D-7.
Its 21 quantiles add, per quarter-hour, the empirical quantiles (linear interpolation) of the last 28 days'
errors of that same rule.
A0_EPF: the standard naive of the EPF literature (Nowotarski et al. 2014; epftoolbox `naive_forecast`):
D-7 on Mon, Sat, Sun and D-1 on Tue-Fri, with quantiles from the last 28 days' errors of that rule (each past
day with its own weekday's lag). Both are reported (decided 2026-12-14): A0 as specified, A0_EPF as the
stronger floor. NAIVE_D1 (always D-1) is a check only, never a reported arm.

Point-in-time: the forecast for D is issued at 11:30 Berlin on D-1 and uses only prices with
available_ts <= that time (D-1 prices are public at 13:00 on D-2). Each forecast row stores the latest
available_ts it used.

Clock-time slots, 96 per day (00:00 .. 23:45 Berlin): hourly history (before 2025-10-01) fills its 4 slots
with the hour's price; on a 25-h day the repeated 02:00-03:00 slots hold the mean of both; on a 23-h day the
missing 02:00-03:00 slots repeat 01:45. Forecasts are written for the target day's real quarter-hours
(92 / 96 / 100), so both 02:xx quarter-hours of a 25-h day get the same slot forecast.

Run: uv run python -m eu_power_desk.a0   (validation window; the test window stays locked)
Writes data/forecasts/a0_validation.parquet and data/scores/a0_validation_*.parquet; REPORT in data/logs/a0.log.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import scoring
from .calendars import day_hours
from .common import BERLIN, DATA, berlin_ts, setup_logging, write_parquet
from .scoring import G21, QCOLS

def epf_lag(d: date) -> int:
    """Standard EPF naive: D-7 on Monday, Saturday and Sunday, D-1 on Tuesday to Friday."""
    return 7 if d.weekday() in (0, 5, 6) else 1


MODELS = {"A0": 7, "A0_EPF": epf_lag, "NAIVE_D1": 1}  # lag in days, or a rule giving the lag per delivery day
REFERENCES = ["A0", "A0_EPF"]  # reported floors; skill and DM are shown against both
WINDOW = 28  # days of past errors behind the quantiles
MIN_WINDOW = 21  # fewer usable error days than this -> no forecast for that zone-day
DECISION = (11, 30)  # Berlin time on D-1


def decision_ts(d: date) -> pd.Timestamp:
    return pd.Timestamp(berlin_ts(d - timedelta(days=1), *DECISION))


def slots(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    local = pd.DatetimeIndex(ts).tz_convert(BERLIN)
    return np.asarray(local.hour * 4 + local.minute // 15)


def slot_matrix(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One zone's prices as (days x 96 clock slots), and each day's availability (its latest available_ts)."""
    p = prices[["event_ts", "resolution_min", "price_eur_mwh", "available_ts"]].reset_index(drop=True)
    p = p.loc[p.index.repeat(p["resolution_min"] // 15)]  # hourly rows -> 4 quarter-hours
    p = p.assign(event_ts=p["event_ts"] + pd.to_timedelta(p.groupby(level=0).cumcount() * 15, unit="min"))
    p = p.assign(day=p["event_ts"].dt.tz_convert(BERLIN).dt.date, slot=slots(p["event_ts"]))
    m = p.pivot_table(index="day", columns="slot", values="price_eur_mwh", aggfunc="mean")
    m = m.reindex(columns=range(96)).ffill(axis=1)
    return m, p.groupby("day")["available_ts"].max()


def forecast_day(m: pd.DataFrame, avail: pd.Series, d: date, lag):
    """(21 x 96 slot quantiles, latest available_ts used) for delivery day d, or None if history is short.

    lag: days (int) or a rule date -> days; past errors use each past day's own lag."""
    def source(day: date) -> date:
        return day - timedelta(days=lag(day) if callable(lag) else lag)

    known = m.loc[m.index.isin(avail.index[avail <= decision_ts(d)])]
    window = [d - timedelta(days=k) for k in range(1, WINDOW + 1)]
    window = [w for w in window if w in known.index and source(w) in known.index]
    if source(d) not in known.index or len(window) < MIN_WINDOW:
        return None
    errors = known.loc[window].to_numpy() - known.loc[[source(w) for w in window]].to_numpy()
    q = known.loc[source(d)].to_numpy() + np.quantile(errors, G21, axis=0)
    used = [source(d), *window, *(source(w) for w in window)]
    return q, avail.loc[used].max()


def target_index(d: date) -> pd.DatetimeIndex:
    """The real quarter-hours (UTC) of Berlin delivery day d: 92, 96 or 100."""
    return pd.date_range(berlin_ts(d, 0), berlin_ts(d, 24), freq="15min", inclusive="left")


def run(prices: pd.DataFrame, days: list[date], models: dict = MODELS) -> tuple[pd.DataFrame, list]:
    """Forecasts for every zone, model and day. Returns (forecast rows, skipped (model, zone, day) list)."""
    scoring.assert_test_locked(days)
    out, skipped = [], []
    for zone, zp in prices.groupby("zone"):
        m, avail = slot_matrix(zp)
        for d in days:
            idx = target_index(d)
            for model, lag in models.items():
                res = forecast_day(m, avail, d, lag)
                if res is None:
                    skipped.append((model, zone, d))
                    continue
                q, used = res
                rows = pd.DataFrame(q[:, slots(idx)].T, columns=QCOLS)
                rows.insert(0, "model", model)
                rows.insert(1, "zone", zone)
                rows.insert(2, "delivery_date", d)
                rows.insert(3, "event_ts", idx)
                rows.insert(4, "issued_ts", decision_ts(d))
                rows.insert(5, "inputs_available_max", used)
                out.append(rows)
    return pd.concat(out, ignore_index=True), skipped


def checks(fc: pd.DataFrame, prices: pd.DataFrame, days: list[date]) -> list[str]:
    """Contract on the forecast table; returns a list of problems (empty = all good)."""
    problems = []
    n = fc.groupby(["model", "zone", "delivery_date"]).size()
    expected = n.index.get_level_values("delivery_date").map(lambda d: int(day_hours(d) * 4))
    if (n.to_numpy() != np.asarray(expected)).any():
        problems.append("rows per day do not match the DST calendar")
    if len(n) != len(MODELS) * prices["zone"].nunique() * len(days):
        problems.append(f"{len(MODELS) * prices['zone'].nunique() * len(days) - len(n)} model-zone-days missing")
    q = fc[QCOLS].to_numpy()
    if not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
        problems.append("quantiles NaN or crossing")
    if (fc["inputs_available_max"] > fc["issued_ts"]).any():
        problems.append("LOOK-AHEAD: an input was published after the issue time")
    target_avail = prices.set_index(["zone", "event_ts"])["available_ts"]
    later = fc.join(target_avail, on=["zone", "event_ts"])["available_ts"]
    if not (later.dropna() > fc.loc[later.notna(), "issued_ts"]).all():
        problems.append("a forecast was issued after its target price was public")
    return problems


def main() -> None:
    log = setup_logging("a0")
    days = scoring.days_between(*scoring.VALIDATION)
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    fc, skipped = run(prices, days)
    write_parquet(fc, DATA / "forecasts" / "a0_validation.parquet")
    log.info("forecasts: %d rows, %d model-zone-days, %d skipped (short history)", len(fc),
             fc.groupby(["model", "zone", "delivery_date"]).ngroups, len(skipped))

    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(fc, actual, days, references=REFERENCES)
    for name in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[name], DATA / "scores" / f"a0_validation_{name}.parquet")

    pd.set_option("display.width", 250)
    problems = checks(fc, prices, days)
    log.info("REPORT A0 / A0_EPF validation %s .. %s (%d days, 10 zones); NAIVE_D1 is a check, not an arm",
             days[0], days[-1], len(days))
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    log.info("REPORT dropped zone-days (not complete for every model): %d", len(res["dropped"]))
    log.info("REPORT CRPS (EUR/MWh), skill vs each floor, coverage (nominal 80%% / 90%%) with 95%% block-bootstrap "
             "CI, PIT tails (nominal 5%% each):\n%s", res["summary"].round(3).to_string(index=False))
    log.info("REPORT DM / GW of each model vs each floor (dm_p_model_better small = model better; "
             "mean_diff = floor - model):\n%s", res["tests"].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))


if __name__ == "__main__":
    main()
