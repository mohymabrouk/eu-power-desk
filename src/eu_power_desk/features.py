"""Point-in-time feature panel without weather (research spec, section 4; quant-dev spec, tests TS1/TS2/TS5).

One row per (zone, stage, delivery day D, real quarter-hour of D: 92 / 96 / 100). Decision times are
common.DECISIONS, Berlin wall clock on D-1 (FCR 07:30, DA 11:30).

Features
- p_d1, p_d2, p_d3, p_d7: price at the same Berlin clock slot on D-1, D-2, D-3, D-7; p_d1_min / max / mean over
  D-1's native rows. Clock slots as in A0: hourly history fills its 4 slots, a 25-h day's repeated hour holds the
  mean of both, a 23-h day's missing hour repeats 01:45.
- load_fc: ENTSO-E day-ahead total load forecast for the quarter-hour (hourly rows fill their 4 quarter-hours;
  15-min rows win on switch days). Its availability is the 10:00 D-1 legal deadline (available_ts_rule), so it is
  in the DA stage only. All of it is `revised_backfill`: kept out of the main results, used for the
  with/without ablation (load_pit_quality column).
- slot (0..95, Berlin clock), weekday (0 = Monday), is_holiday (national, per zone), is_dst_change,
  res_flag (60 = target day priced hourly, its price repeated over 4 quarter-hours; 15 = native; known ahead).
Label: y = price of the quarter-hour, public 13:00 D-1, after both decisions. Never a feature.

Weather group (opt-in, WEATHER_GROUPS; only in panel_weather.parquet, so the models without weather keep their inputs):
weather.FEATURES (zone means and train-only PCA scores on the quarter-hours, from weather.py) of one ECMWF run per row,
the first in NWP_RUNS[stage] published before the decision: the FCR decision may use the FCR-stage run (12z D-2) only;
the DA decision uses the DA-stage run (00z D-1), else the 12z D-2 run. nwp_run = the stage of the run used,
avail_nwp = its available_ts; no run on time -> NaN features and nwp_missing = True.

Leakage control: every input is selected with available_ts < decision_ts; each feature group keeps the latest
available_ts it used (avail_* columns, see GROUPS); check_leakage() raises LeakageError if any of them is not
before decision_ts, or if a feature has a value without provenance. build() always runs it, load() too.
load() refuses test-window rows until the pre-registration stamp is in a Bitcoin block.

Run: uv run python -m eu_power_desk.features   -> data/features/panel_noweather.parquet (delivery days from 2024-03-07)
     and, if data/weather/zone_features.parquet exists, data/features/panel_weather.parquet (the same + weather)
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import calendars, scoring, weather
from .common import BERLIN, DATA, DECISIONS, berlin_ts, setup_logging, write_parquet
from .entsoe import SDAC_15MIN

FIRST_DAY = date(2024, 3, 7)  # first train day of the covariate models (research spec, section 3)
PRICE_LAGS = (1, 2, 3, 7)
PANEL = DATA / "features" / "panel_noweather.parquet"
PANEL_WEATHER = DATA / "features" / "panel_weather.parquet"
GROUPS = {  # provenance column -> the features it covers
    "avail_prices": [f"p_d{k}" for k in PRICE_LAGS] + ["p_d1_min", "p_d1_max", "p_d1_mean"],
    "avail_load": ["load_fc"],
}
CALENDAR = ["slot", "weekday", "is_holiday", "is_dst_change", "res_flag"]
FEATURES = [f for cols in GROUPS.values() for f in cols] + CALENDAR
WEATHER_GROUPS = {"avail_nwp": weather.FEATURES}  # opt-in: not in FEATURES
NWP_RUNS = {"FCR": ("FCR",), "DA": ("DA", "FCR")}  # decision stage -> ECMWF runs (by stage) it may use, first preferred


class LeakageError(RuntimeError):
    """A feature input was not public before the decision it feeds."""


# ---------------------------------------------------------------- time helpers (shared with the models)

def decision_ts(d: date, stage: str = "DA") -> pd.Timestamp:
    """When the bid for delivery day d is made: Berlin wall clock on D-1, as UTC."""
    return pd.Timestamp(berlin_ts(d - timedelta(days=1), *DECISIONS[stage]))


def slots(ts) -> np.ndarray:
    """Berlin clock slot 0..95 of each timestamp."""
    local = pd.DatetimeIndex(ts).tz_convert(BERLIN)
    return np.asarray(local.hour * 4 + local.minute // 15)


def target_index(d: date) -> pd.DatetimeIndex:
    """The real quarter-hours (UTC) of Berlin delivery day d: 92, 96 or 100."""
    return pd.date_range(berlin_ts(d, 0), berlin_ts(d, 24), freq="15min", inclusive="left")


def to_quarter_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of 60- or 15-min resolution as quarter-hour rows (the value repeats); resolution_min is kept."""
    df = df.reset_index(drop=True)
    out = df.loc[df.index.repeat(df["resolution_min"] // 15)]
    step = pd.to_timedelta(out.groupby(level=0).cumcount() * 15, unit="min")
    return out.assign(event_ts=out["event_ts"] + step).reset_index(drop=True)


def slot_matrix(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One zone's prices as (days x 96 clock slots), and each day's availability (its latest available_ts)."""
    p = to_quarter_hours(prices[["event_ts", "resolution_min", "price_eur_mwh", "available_ts"]])
    p = p.assign(day=p["event_ts"].dt.tz_convert(BERLIN).dt.date, slot=slots(p["event_ts"]))
    m = p.pivot_table(index="day", columns="slot", values="price_eur_mwh", aggfunc="mean")
    m = m.reindex(columns=range(96)).ffill(axis=1)
    return m, p.groupby("day")["available_ts"].max()


def split_of(d: date) -> str:
    if d < scoring.VALIDATION[0]:
        return "train"
    if d <= scoring.VALIDATION[1]:
        return "validation"
    return "test" if d <= scoring.TEST[1] else "live"


# ---------------------------------------------------------------- feature groups

def price_features(prices: pd.DataFrame, days: list[date], stage: str):
    """Lagged prices per (day, slot) and D-1 stats per day, using only days public before the decision.

    Returns (dict name -> array (n_days, 96) or (n_days,), latest available_ts used per day)."""
    m, avail = slot_matrix(prices)
    decisions = pd.Series([decision_ts(d, stage) for d in days])
    out, used = {}, {}
    for k in PRICE_LAGS:
        src = [d - timedelta(days=k) for d in days]
        a = avail.reindex(src).reset_index(drop=True)
        ok = (a < decisions).to_numpy()  # missing days compare False
        vals = m.reindex(src).to_numpy(dtype=float, copy=True)
        vals[~ok] = np.nan
        out[f"p_d{k}"] = vals
        used[k] = a.where(ok)
        if k == 1:
            stats = prices.groupby("delivery_date")["price_eur_mwh"].agg(["min", "max", "mean"]).reindex(src)
            for s in ("min", "max", "mean"):
                out[f"p_d1_{s}"] = np.where(ok, stats[s].to_numpy(dtype=float), np.nan)
    return out, pd.DataFrame(used).max(axis=1)


def load_features(load: pd.DataFrame, grid: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Load forecast per grid row (aligned to grid), only where its rule availability precedes the decision."""
    q = to_quarter_hours(load[["event_ts", "resolution_min", "load_mw", "available_ts_rule", "pit_quality"]])
    q = q.sort_values("resolution_min").drop_duplicates("event_ts")  # 15-min rows win on switch days
    j = grid[["event_ts", "decision_ts"]].merge(q, on="event_ts", how="left", validate="many_to_one")
    ok = (j["available_ts_rule"] < j["decision_ts"]).to_numpy()
    return pd.DataFrame({
        "load_fc": np.where(ok, j["load_mw"].to_numpy(dtype=float), np.nan),
        "avail_load": j["available_ts_rule"].where(ok),
        "load_pit_quality": j["pit_quality"].where(ok),
    })


def weather_features(grid: pd.DataFrame, wx: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Weather group per grid row (aligned to grid, one decision stage): values of the first run in NWP_RUNS[stage]
    whose available_ts is before the row's decision; none -> NaN features, avail_nwp NaT, nwp_missing True."""
    keys = grid[["zone", "event_ts", "decision_ts"]].reset_index(drop=True)
    vals = np.full((len(keys), len(weather.FEATURES)), np.nan)
    avail = pd.Series(pd.NaT, index=keys.index, dtype=wx["available_ts"].dtype)
    run = np.full(len(keys), None, dtype=object)
    for r in NWP_RUNS[stage]:
        j = keys.merge(wx[wx["stage"] == r], on=["zone", "event_ts"], how="left", validate="many_to_one")
        take = (j["available_ts"] < j["decision_ts"]).to_numpy() & pd.isna(run)  # missing runs compare False
        vals[take] = j.loc[take, weather.FEATURES].to_numpy(float)
        avail[take] = j.loc[take, "available_ts"]
        run[take] = r
    out = pd.DataFrame(vals, columns=weather.FEATURES).astype(np.float32)
    return out.assign(avail_nwp=avail, nwp_run=run, nwp_missing=pd.isna(run))


def add_weather(panel: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """The panel plus the weather group (weather.FEATURES, avail_nwp, nwp_run, nwp_missing). Runs check_leakage."""
    wx = wx.assign(event_ts=wx["event_ts"].astype(panel["event_ts"].dtype))
    parts = [weather_features(rows, wx, stage).set_axis(rows.index)
             for stage, rows in panel.groupby("stage", sort=False)]
    out = pd.concat([panel, pd.concat(parts).reindex(panel.index)], axis=1)
    check_leakage(out)
    return out


# ---------------------------------------------------------------- panel

def build(prices: pd.DataFrame, load: pd.DataFrame, days: list[date], stages=tuple(DECISIONS)) -> pd.DataFrame:
    """The panel for every zone in `prices`, every stage and day. Runs check_leakage before returning."""
    day_pos = {d: i for i, d in enumerate(days)}
    base = pd.concat([pd.DataFrame({"delivery_date": d, "event_ts": target_index(d)}) for d in days],
                     ignore_index=True)
    base["slot"] = slots(base["event_ts"])
    pos = base["delivery_date"].map(day_pos).to_numpy()
    cal = calendars.build(min(days), max(days))[["zone", "delivery_date", "weekday", "is_holiday", "is_dst_change"]]

    frames = []
    for zone, zp in prices.groupby("zone"):
        label = to_quarter_hours(zp[["event_ts", "resolution_min", "price_eur_mwh"]]).set_index("event_ts")
        for stage in stages:
            grid = base.assign(zone=zone, stage=stage, decision_ts=base["delivery_date"].map(
                {d: decision_ts(d, stage) for d in days}))
            feats, avail_prices = price_features(zp, days, stage)
            for name, arr in feats.items():
                grid[name] = arr[pos, grid["slot"].to_numpy()] if arr.ndim == 2 else arr[pos]
            grid["avail_prices"] = pd.DatetimeIndex(avail_prices).take(pos)
            lz = load[load["zone"] == zone]
            grid = pd.concat([grid, load_features(lz, grid, stage)], axis=1)
            grid["y"] = label["price_eur_mwh"].reindex(grid["event_ts"]).to_numpy()
            frames.append(grid)

    panel = pd.concat(frames, ignore_index=True).merge(cal, on=["zone", "delivery_date"], how="left",
                                                        validate="many_to_one")
    panel["res_flag"] = np.where(panel["delivery_date"] < SDAC_15MIN, 60, 15)
    panel["split"] = panel["delivery_date"].map({d: split_of(d) for d in days})
    cols = ["zone", "stage", "split", "delivery_date", "event_ts", "decision_ts", *FEATURES, "y",
            *GROUPS, "load_pit_quality"]
    panel = panel[cols]
    check_leakage(panel)
    return panel


def check_leakage(panel: pd.DataFrame) -> None:
    """TS1: every input of every row was public strictly before that row's decision; no value without provenance.

    Any column named avail_* is checked, so a new feature group (or a canary) is covered automatically."""
    for col in [c for c in panel.columns if c.startswith("avail_")]:
        bad = panel[col].notna() & (panel[col] >= panel["decision_ts"])
        if bad.any():
            first = panel.loc[bad].iloc[0]
            raise LeakageError(f"{col}: {int(bad.sum())} rows use inputs published at or after the decision "
                               f"(first: {first['zone']} {first['stage']} {first['delivery_date']}, input "
                               f"{first[col]} vs decision {first['decision_ts']})")
    for col, feats in {**GROUPS, **WEATHER_GROUPS}.items():
        if col in panel.columns:
            orphan = panel[[f for f in feats if f in panel.columns]].notna().any(axis=1) & panel[col].isna()
            if orphan.any():
                raise LeakageError(f"{int(orphan.sum())} rows have {col} features without a recorded availability")


def load(splits=("train", "validation"), stage: str = "DA", path=None, with_weather: bool = False) -> pd.DataFrame:
    """Read the panel for some splits and one stage. Test rows only after the pre-registration stamp.
    with_weather=True reads panel_weather.parquet: the same rows plus the weather group."""
    if "test" in splits:
        scoring.assert_test_locked([scoring.TEST[0]])
    path = path or (PANEL_WEATHER if with_weather else PANEL)
    df = pd.read_parquet(path, filters=[("stage", "==", stage), ("split", "in", list(splits))])
    check_leakage(df)
    return df


def main() -> None:
    log = setup_logging("features")
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    load_fc = pd.read_parquet(DATA / "entsoe" / "load_fc.parquet",
                              columns=["zone", "event_ts", "resolution_min", "load_mw", "available_ts_rule",
                                       "pit_quality"])
    days = scoring.days_between(FIRST_DAY, prices["delivery_date"].max())
    panel = build(prices, load_fc, days)
    write_parquet(panel, PANEL)

    pd.set_option("display.width", 250)
    n = panel.groupby(["zone", "stage", "delivery_date"]).size()
    expected = n.index.get_level_values("delivery_date").map(lambda d: int(calendars.day_hours(d) * 4))
    log.info("REPORT panel %s .. %s: %d rows, %d zones, stages %s; leakage check (TS1): ok", days[0], days[-1],
             len(panel), panel["zone"].nunique(), sorted(panel["stage"].unique()))
    log.info("REPORT rows per zone-stage-day match the DST calendar: %s", bool((n.to_numpy() == expected).all()))
    log.info("REPORT load_fc rows in the FCR stage (must be 0): %d", int(panel.loc[panel["stage"] == "FCR",
                                                                                  "load_fc"].notna().sum()))
    missing = panel.groupby(["split", "stage"])[[*GROUPS["avail_prices"], "load_fc", "y"]].agg(lambda s: s.isna().mean())
    log.info("REPORT share missing by split and stage:\n%s", (100 * missing).round(2).to_string())
    gaps = panel[panel["y"].isna()].groupby("zone")["delivery_date"].unique()
    log.info("REPORT days without a label (no price): %s", {z: [str(d) for d in v] for z, v in gaps.items()})

    if not weather.TABLE.exists():
        log.info("REPORT no weather table (%s): panel_weather.parquet not built", weather.TABLE.name)
        return
    wx = pd.read_parquet(weather.TABLE, columns=["stage", "zone", "event_ts", "available_ts", *weather.FEATURES])
    pw = add_weather(panel, wx)
    write_parquet(pw, PANEL_WEATHER)
    log.info("REPORT panel_weather: %d rows, leakage check (TS1) with avail_nwp: ok", len(pw))
    runs = pw.groupby(["split", "stage"])["nwp_run"].value_counts(dropna=False).unstack().fillna(0).astype(int)
    log.info("REPORT rows by the run used (DA = 00z D-1, FCR = 12z D-2, nan = none on time -> NaN):\n%s",
             runs.to_string())
    for stage in DECISIONS:
        no = pw[(pw["stage"] == stage) & pw["nwp_missing"]].groupby("delivery_date")["zone"].nunique()
        log.info("REPORT %s stage: delivery days without weather: %d %s", stage, len(no),
                 weather.day_ranges(no.index)[:20])


if __name__ == "__main__":
    main()
