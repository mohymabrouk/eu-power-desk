"""A1: LEAR-QRA for 15-min day-ahead prices (research spec, section 4, arm A1).

LEAR (Lago, Marcjasz, De Schutter & Weron 2021; epftoolbox), adapted to 96 quarter-hour products:
- one LASSO per Berlin clock slot q (0..95) on asinh-scaled data (median / MAD scaling, as epftoolbox's
  'Invariant' scaler); alpha by AIC on the LARS path (LassoLarsIC) with noise variance = var(y), the rule of
  scikit-learn < 1.1 that epftoolbox ran on. Chosen on validation (2026-12-14, 4 zones x 5 refits): point MAE
  20.4 vs 22.0 EUR/MWh for scikit-learn's current OLS noise estimate, which overfits (DE-LU 19.2 vs 25.5);
  predictions are clipped to the training range +- 1 in asinh units, as unclipped sinh overflowed;
- inputs for delivery day D and slot q: the 24 hourly means of D-1, D-2, D-3 and D-7 (Lago's full-day lag
  vectors, kept hourly so the hourly-era history does not add 384 collinear columns), the slot-q prices of
  those four days, 7 weekday dummies and the zone's holiday flag for D (105 inputs);
- two calibration windows, 182 and 364 days ending the day before the refit; refit every 7 days;
- near-duplicate inputs are dropped before each fit (in the hourly era a slot's own lag equals its hour's mean,
  up to rounding, which can break scikit-learn's LARS); the slot's own lag is the one kept. If LARS still fails,
  the same AIC rule is applied on a coordinate-descent lasso path (counted as 'fallbacks' in the REPORT).
QRA (Nowotarski & Weron 2015): for each hour of the day (its 4 quarter-hours pooled) and each level of G21, a
linear quantile regression of the price on the two LEAR forecasts, fitted on the last 182 days of out-of-sample
LEAR forecasts, refit every 7 days; the 21 quantiles are then sorted (no crossing).

A1_WX (--weather): the same LEAR-QRA with the zone's weather for D added to every LASSO: the 5 zone means of the 00z
D-1 run (weather.VARS) at slot q and as 8 three-hour means over the day (LEAR's full-day exogenous vector at the
run's native resolution), 45 more inputs. Zone means only, no PCA scores: the QRA calibration starts before the PCA's
last fit day. Days without weather on time are left out of the fits. Everything else is unchanged, so A1_WX vs A1
measures what weather adds.

Point-in-time: a model refit on day a (used for a .. a+6) is fitted only on days whose prices were public before
11:30 on a-1; a forecast for D uses lag days public before 11:30 on D-1. Each row stores the latest
available_ts of everything it used. Clock slots as in a0 (DST days: see a0's docstring).

Run: uv run python -m eu_power_desk.a1 [--weather] [--warmup]   (validation, ~20 min on 8 cores; the test window
     stays locked; --warmup: scoring.WARMUP only -> data/forecasts/a1_*warmup.parquet, not scored)
Writes data/forecasts/a1_validation.parquet, data/forecasts/a1_lear_points.parquet, data/scores/a1_validation_*
(a1_weather_* with --weather).
"""

from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC, QuantileRegressor, lasso_path

from . import a0, calendars, features, scoring
from .common import DATA, setup_logging, write_parquet
from .features import decision_ts, slot_matrix, slots, target_index
from .scoring import G21, QCOLS
from .weather import VARS

LAGS = (1, 2, 3, 7)
WINDOWS = (182, 364)
QRA_WINDOW = 182
REFIT = 7
CLIP = 1.0  # predictions are kept within the training range +- 1 in asinh units (sinh would explode beyond)
OUT = DATA / "forecasts"


# ---------------------------------------------------------------- scaling (epftoolbox 'Invariant')

def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column median and MAD (normal-consistent, x 1.4826); a zero MAD becomes 1."""
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0) * 1.4826
    return med, np.where(mad > 1e-9, mad, 1.0)


def to_asinh(x, s):
    return np.arcsinh((x - s[0]) / s[1])


def from_asinh(z, s):
    return np.sinh(z) * s[1] + s[0]


# ---------------------------------------------------------------- one zone's data on a full calendar

class ZoneData:
    """Prices as (calendar days x 96 slots), NaN where missing, with per-day availability and calendar; with `weather`
    (one zone's DA-stage panel rows) also the weather for each delivery day (days x 96 slots x VARS)."""

    def __init__(self, prices: pd.DataFrame, holidays: set[date], weather: pd.DataFrame | None = None):
        m, avail = slot_matrix(prices)
        self.days = list(pd.date_range(m.index.min(), m.index.max(), freq="D").date)
        self.pos = {d: i for i, d in enumerate(self.days)}
        self.m = m.reindex(self.days).to_numpy(dtype=float)
        self.avail = pd.DatetimeIndex(avail.reindex(self.days))
        self.weekday = np.array([d.weekday() for d in self.days])
        self.holiday = np.array([d in holidays for d in self.days], dtype=float)
        self.hourly = self.m.reshape(len(self.days), 24, 4).mean(axis=2)
        self.wx = None
        if weather is not None:
            by_slot = weather.assign(slot=slots(weather["event_ts"])).groupby(["delivery_date", "slot"])[list(VARS)].mean()
            self.wx = np.stack([by_slot[v].unstack("slot").reindex(index=self.days, columns=range(96)).ffill(axis=1)
                                .to_numpy(dtype=float) for v in VARS], axis=2)
            self.wx_avail = pd.DatetimeIndex(weather.groupby("delivery_date")["avail_nwp"].max().reindex(self.days))

    def known(self, cutoff: pd.Timestamp) -> np.ndarray:
        """Days whose prices were public strictly before `cutoff` and are complete."""
        return np.asarray(self.avail < cutoff) & np.isfinite(self.m).all(axis=1)

    def usable(self, P: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Positions whose lag days are all known (and >= 7 days into the data)."""
        P = P[P >= max(LAGS)]
        ok = np.ones(len(P), dtype=bool)
        for lag in LAGS:
            ok &= known[P - lag]
        if self.wx is not None:
            ok &= np.isfinite(self.wx[P]).all(axis=(1, 2))
        return P[ok]

    def inputs(self, P: np.ndarray):
        """(hourly lags n x 96, slot lags n x 96 x 4, dummies n x 8) for delivery-day positions P; with weather, the
        first also holds its 8 three-hour means per variable and the second its slot values."""
        common = np.hstack([self.hourly[P - lag] for lag in LAGS])
        own = np.stack([self.m[P - lag] for lag in LAGS], axis=2)
        dummies = np.column_stack([np.eye(7)[self.weekday[P]], self.holiday[P]])
        if self.wx is not None:
            wx = self.wx[P]
            common = np.hstack([common, wx.reshape(len(P), 8, 12, len(VARS)).mean(axis=2).reshape(len(P), -1)])
            own = np.concatenate([own, wx], axis=2)
        return common, own, dummies


# ---------------------------------------------------------------- LEAR

def distinct_columns(X: np.ndarray, decimals: int = 9) -> np.ndarray:
    """Indices of the first of each group of (near-)identical columns, in order."""
    return np.sort(np.unique(np.round(X, decimals), axis=1, return_index=True)[1])


def aic_on_cd_path(X: np.ndarray, y: np.ndarray, noise_variance: float, n_alphas: int = 200):
    """LassoLarsIC's AIC rule on a coordinate-descent lasso path (fallback when LARS fails)."""
    xm, ym = X.mean(axis=0), y.mean()
    alphas, coefs, _ = lasso_path(X - xm, y - ym, alphas=n_alphas, eps=1e-4, max_iter=5000)
    rss = (((y - ym)[:, None] - (X - xm) @ coefs) ** 2).sum(axis=0)
    aic = len(y) * np.log(2 * np.pi * noise_variance) + rss / noise_variance + 2 * (coefs != 0).sum(axis=0)
    c = coefs[:, int(np.argmin(aic))]
    return c, ym - xm @ c


def lasso_aic(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, bool]:
    """(coef over all columns, intercept, used the fallback). Near-duplicate columns get a zero coefficient."""
    keep = distinct_columns(X)
    nv = max(np.var(y), 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = LassoLarsIC(criterion="aic", max_iter=2500, noise_variance=nv).fit(X[:, keep], y)
            c, b, fallback = fit.coef_, fit.intercept_, False
        except ValueError:  # degenerate LARS path
            (c, b), fallback = aic_on_cd_path(X[:, keep], y, nv), True
    coef = np.zeros(X.shape[1])
    coef[keep] = c
    return coef, float(b), fallback


def design(xc: np.ndarray, own_scaled: np.ndarray, dummies: np.ndarray) -> np.ndarray:
    """Slot q's inputs: its own lags first (kept over an identical hourly mean), hourly means, dummies."""
    return np.hstack([own_scaled, xc, dummies])


def fit_lear(z: ZoneData, T: np.ndarray) -> dict:
    """96 LASSO models fitted on delivery-day positions T."""
    common, own, dummies = z.inputs(T)
    sc = fit_scaler(common)
    xc = to_asinh(common, sc)
    models, fallbacks = [], 0
    for q in range(96):
        so, sy = fit_scaler(own[:, q, :]), fit_scaler(z.m[T, q][:, None])
        X = design(xc, to_asinh(own[:, q, :], so), dummies)
        y = to_asinh(z.m[T, q][:, None], sy)[:, 0]
        coef, icpt, fb = lasso_aic(X, y)
        fallbacks += fb
        models.append((coef, icpt, so, sy, (y.min() - CLIP, y.max() + CLIP)))
    return {"sc": sc, "models": models, "fallbacks": fallbacks}


def predict_lear(z: ZoneData, lear: dict, P: np.ndarray) -> np.ndarray:
    common, own, dummies = z.inputs(P)
    xc = to_asinh(common, lear["sc"])
    out = np.empty((len(P), 96))
    for q, (coef, icpt, so, sy, (lo, hi)) in enumerate(lear["models"]):
        X = design(xc, to_asinh(own[:, q, :], so), dummies)
        out[:, q] = from_asinh(np.clip(X @ coef + icpt, lo, hi)[:, None], sy)[:, 0]
    return out


# ---------------------------------------------------------------- QRA

def fit_qra(f: np.ndarray, y: np.ndarray, taus=G21) -> np.ndarray:
    """Quantile regression of y on [1, f] for each tau; returns (len(taus), 1 + f.shape[1]) coefficients."""
    out = []
    for tau in taus:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = QuantileRegressor(quantile=tau, alpha=0, solver="highs").fit(f, y)
        out.append(np.r_[r.intercept_, r.coef_])
    return np.array(out)


# ---------------------------------------------------------------- one zone, many days

def anchors(days: list[date], qra_window: int = QRA_WINDOW) -> tuple[list[date], list[date]]:
    """Refit days: (LEAR refits from qra_window days before the first day, QRA refits within the days)."""
    first, last = days[0], days[-1]
    k0 = -(-qra_window // REFIT)
    lear = [first + timedelta(days=REFIT * k) for k in range(-k0, (last - first).days // REFIT + 1)]
    return lear, [a for a in lear if a >= first]


def run_zone(zone: str, prices: pd.DataFrame, holidays: set[date], days: list[date],
             windows=WINDOWS, qra_window: int = QRA_WINDOW,
             weather: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """A1 forecasts for one zone (A1_WX if `weather` is given).

    Returns (forecast rows, LEAR point forecasts, skipped (zone, day) list, LEAR fits that used the fallback)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)  # one core per zone process
    except ImportError:
        pass
    z = ZoneData(prices, holidays, weather)
    lear_anchors, qra_anchors = anchors(days, qra_window)
    points = {w: np.full(z.m.shape, np.nan) for w in windows}
    used: dict[int, pd.Timestamp] = {}  # day position -> latest available_ts behind its LEAR forecasts
    fallbacks = 0
    for a in lear_anchors:
        if a not in z.pos:
            continue
        pa = z.pos[a]
        known = z.known(decision_ts(a))
        targets = np.array([p for p in range(pa, min(pa + REFIT, len(z.days)))
                            if z.usable(np.array([p]), z.known(decision_ts(z.days[p]))).size], dtype=int)
        if not len(targets):
            continue
        latest = []
        for w in windows:
            T = z.usable(np.arange(max(pa - w, 0), pa), known)
            T = T[known[T]]
            lear = fit_lear(z, T)
            fallbacks += lear["fallbacks"]
            points[w][targets] = predict_lear(z, lear, targets)
            latest.append(z.avail[T].max())
            if z.wx is not None:
                latest.append(z.wx_avail[T].max())
        for p in targets:
            used[p] = max([*latest, *(z.avail[p - lag] for lag in LAGS), *([] if z.wx is None else [z.wx_avail[p]])])

    rows, skipped = [], []
    wanted = set(days)
    for a in qra_anchors:
        week = [a + timedelta(days=k) for k in range(REFIT) if a + timedelta(days=k) in wanted]
        if a not in z.pos:
            skipped += [(zone, d) for d in week]
            continue
        pa = z.pos[a]
        known = z.known(decision_ts(a))
        cal = np.arange(max(pa - qra_window, 0), pa)
        cal = cal[known[cal] & np.all([np.isfinite(points[w][cal]).all(axis=1) for w in windows], axis=0)]
        if len(cal) < qra_window // 2:
            skipped += [(zone, d) for d in week]
            continue
        betas = []
        for h in range(24):
            cols = slice(4 * h, 4 * h + 4)
            f = np.column_stack([points[w][cal, cols].ravel() for w in windows])
            betas.append(fit_qra(f, z.m[cal, cols].ravel()))
        for d in week:
            p = z.pos.get(d)
            if p is None or not all(np.isfinite(points[w][p]).all() for w in windows):
                skipped.append((zone, d))
                continue
            q = np.empty((len(G21), 96))
            for h, beta in enumerate(betas):
                cols = slice(4 * h, 4 * h + 4)
                fp = np.column_stack([points[w][p, cols] for w in windows])  # 4 x n_windows
                q[:, cols] = beta[:, :1] + beta[:, 1:] @ fp.T
            q = np.sort(q, axis=0)
            idx = target_index(d)
            r = pd.DataFrame(q[:, slots(idx)].T, columns=QCOLS)
            r.insert(0, "model", "A1" if z.wx is None else "A1_WX")
            r.insert(1, "zone", zone)
            r.insert(2, "delivery_date", d)
            r.insert(3, "event_ts", idx)
            r.insert(4, "issued_ts", decision_ts(d))
            r.insert(5, "inputs_available_max", max(used[p], z.avail[cal].max()))
            rows.append(r)

    pts = []
    for w in windows:
        have = np.flatnonzero(np.isfinite(points[w]).all(axis=1))
        frame = pd.DataFrame(points[w][have], columns=list(range(96)))
        frame.insert(0, "delivery_date", [z.days[i] for i in have])
        pts.append(frame.melt(id_vars="delivery_date", var_name="slot", value_name=f"lear_{w}"))
    points_df = pts[0]
    for extra in pts[1:]:
        points_df = points_df.merge(extra, on=["delivery_date", "slot"], how="outer")
    points_df.insert(0, "zone", zone)
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), points_df, skipped, fallbacks


def _zone_job(args):
    return run_zone(*args)


def run(prices: pd.DataFrame, days: list[date], windows=WINDOWS, qra_window: int = QRA_WINDOW,
        workers: int | None = None, weather: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """A1 for every zone (one process per zone). Returns (forecasts, LEAR points, skipped, fallbacks per zone).
    weather: DA-stage panel rows (features.load(with_weather=True)) for A1_WX."""
    scoring.assert_test_locked(days)
    zones = sorted(prices["zone"].unique())
    cal = calendars.build(min(prices["delivery_date"]), max(days))
    hol = {z: set(cal.loc[(cal["zone"] == z) & cal["is_holiday"], "delivery_date"]) for z in zones}
    if weather is not None:
        features.check_leakage(weather)
    jobs = [(z, prices[prices["zone"] == z], hol[z], days, windows, qra_window,
             None if weather is None else weather[weather["zone"] == z]) for z in zones]
    workers = workers or min(len(zones), os.cpu_count() or 1)
    if workers == 1:
        results = [_zone_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_zone_job, jobs))
    fc = scoring.clip_to_limits(pd.concat([r[0] for r in results if len(r[0])], ignore_index=True))
    points = pd.concat([r[1] for r in results], ignore_index=True)
    return fc, points, [s for r in results for s in r[2]], {z: r[3] for z, r in zip(zones, results)}


def checks(fc: pd.DataFrame, days: list[date], zones: int) -> list[str]:
    """Contract on the forecast table; returns problems (empty = all good)."""
    problems = []
    n = fc.groupby(["zone", "delivery_date"]).size()
    expected = n.index.get_level_values("delivery_date").map(lambda d: int(calendars.day_hours(d) * 4))
    if (n.to_numpy() != np.asarray(expected)).any():
        problems.append("rows per day do not match the DST calendar")
    if len(n) != zones * len(days):
        problems.append(f"{zones * len(days) - len(n)} zone-days missing")
    q = fc[QCOLS].to_numpy()
    if not np.isfinite(q).all() or (np.diff(q, axis=1) < 0).any():
        problems.append("quantiles NaN or crossing")
    if (fc["inputs_available_max"] >= fc["issued_ts"]).any():
        problems.append("LOOK-AHEAD: an input was published after the issue time")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description="A1 LEAR-QRA on validation")
    p.add_argument("--weather", action="store_true", help="add the zone weather (model A1_WX)")
    p.add_argument("--warmup", action="store_true", help="forecast scoring.WARMUP instead of validation (not scored)")
    args = p.parse_args()
    with_weather = args.weather
    name, stem = ("A1_WX", "a1_weather") if with_weather else ("A1", "a1")
    log = setup_logging("a1")
    days = scoring.days_between(*(scoring.WARMUP if args.warmup else scoring.VALIDATION))
    prices = pd.read_parquet(DATA / "entsoe" / "da_price.parquet",
                             columns=["zone", "delivery_date", "event_ts", "resolution_min", "price_eur_mwh",
                                      "available_ts"])
    prices = prices[prices["delivery_date"] <= days[-1]]  # nothing after the window is needed (or allowed)
    wx = features.load(("train", "validation"), "DA", with_weather=True) if with_weather else None
    fc, points, skipped, fallbacks = run(prices, days, weather=wx)
    problems = checks(fc, days, prices["zone"].nunique())
    if args.warmup:
        write_parquet(fc, OUT / f"{stem}_warmup.parquet")
        log.info("REPORT %s warm-up %s .. %s: %d rows, skipped %d %s; contract: %s", name, days[0], days[-1], len(fc),
                 len(skipped), skipped[:5], "; ".join(problems) or "all checks ok")
        if problems:
            raise SystemExit("forecast contract failed: " + "; ".join(problems))
        return
    write_parquet(fc, OUT / f"{stem}_validation.parquet")
    write_parquet(points, OUT / f"{stem}_lear_points.parquet")

    base = pd.read_parquet(OUT / "a0_validation.parquet")
    base = base[base["model"].isin(a0.REFERENCES)]
    refs = list(a0.REFERENCES)
    if with_weather:
        base = pd.concat([base, pd.read_parquet(OUT / "a1_validation.parquet")], ignore_index=True)
        refs.append("A1")
    actual = prices[prices["delivery_date"].isin(days)]
    res = scoring.evaluate(pd.concat([base, fc], ignore_index=True), actual, days, references=refs)
    for part in ("summary", "tests", "daily", "dropped"):
        write_parquet(res[part], DATA / "scores" / f"{stem}_validation_{part}.parquet")

    # point accuracy of the two LEARs against the actual slot prices (diagnostic)
    m = pd.concat([slot_frame(g).assign(zone=zn) for zn, g in actual.groupby("zone")], ignore_index=True)
    pt = points[points["delivery_date"].isin(days)].merge(m, on=["zone", "delivery_date", "slot"])
    mae = pt.groupby("zone").apply(lambda g: pd.Series({f"mae_{c}": (g[c] - g["y"]).abs().mean()
                                                         for c in pt.columns if c.startswith("lear_")}))
    pd.set_option("display.width", 250)
    log.info("REPORT %s LEAR-QRA validation %s .. %s: %d rows, %d zone-days, skipped %d %s",
             name, days[0], days[-1], len(fc), fc.groupby(["zone", "delivery_date"]).ngroups, len(skipped), skipped[:5])
    log.info("REPORT forecast contract: %s", "all checks ok" if not problems else "; ".join(problems))
    log.info("REPORT LEAR fits on the coordinate-descent fallback (of 96 slots x %d windows x refits): %s",
             len(WINDOWS), fallbacks)
    log.info("REPORT LEAR point MAE by window (EUR/MWh, slot prices):\n%s", mae.round(2).to_string())
    log.info("REPORT CRPS, skill vs A0 / A0_EPF, coverage:\n%s", res["summary"].round(3).to_string(index=False))
    log.info("REPORT DM / GW vs each floor:\n%s",
             res["tests"][res["tests"]["model"] == name].round(4).to_string(index=False))
    log.info("REPORT CRPS by month:\n%s", res["monthly"].round(2).to_string())
    if with_weather:
        effect = scoring.compare(res["daily"], "A1_WX", "A1")
        write_parquet(effect, DATA / "scores" / f"{stem}_validation_effect.parquet")
        log.info("REPORT does weather help (A1_WX vs A1, one-sided DM, Holm over zones):\n%s",
                 effect.round(4).to_string(index=False))
    if problems:
        raise SystemExit("forecast contract failed: " + "; ".join(problems))


def slot_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """One zone's prices as long (delivery_date, slot, y) rows on the 96-slot clock."""
    m, _ = slot_matrix(prices)
    out = m.reset_index().melt(id_vars=m.index.name or "index", var_name="slot", value_name="y")
    return out.rename(columns={m.index.name or "index": "delivery_date"})


if __name__ == "__main__":
    main()
