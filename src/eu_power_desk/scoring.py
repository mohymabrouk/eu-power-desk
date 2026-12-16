"""Scoring for probabilistic day-ahead price forecasts (research spec, section 5).

- CRPS from the 21 quantiles of G21 with trapezoidal weights; daily loss = mean CRPS over the day's
  quarter-hours; skill CRPSS = 1 - sum(L_model) / sum(L_ref).
- Diebold-Mariano on the day-level loss differential (Ziel & Weron), Newey-West variance with
  bandwidth floor(4 (T/100)^(2/9)), HLN correction and t(T-1) critical values.
- Giacomini-White conditional test, one step ahead, instruments (1, delta_{d-1}); chi2(2). Secondary.
- PI80 / PI90 coverage with a 7-day moving-block bootstrap CI over days; PIT bins; minimum detectable effect.

With lag 0 and no HLN, `dm_test` equals epftoolbox's multivariate DM; `gw_test` equals its multivariate GW
(both checked in tests/test_scoring.py against numbers produced by epftoolbox itself).

Every model is compared on the same days: days where any model or the actual price is incomplete are
dropped and listed. The test window is locked until the pre-registration stamp is in a Bitcoin block.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from . import entsoe, stamp
from .calendars import day_hours
from .common import ROOT

G21 = np.array([0.01, *np.round(np.arange(0.05, 0.951, 0.05), 2), 0.99])
QCOLS = [f"q{round(t * 100):02d}" for t in G21]  # q01, q05, q10, ..., q95, q99
INTERVALS = {"PI80": ("q10", "q90", 0.80), "PI90": ("q05", "q95", 0.90)}

WARMUP = (date(2025, 6, 1), date(2025, 9, 30))  # rolling out-of-sample forecasts for recalibration and scenarios only
VALIDATION = (date(2025, 10, 1), date(2026, 2, 28))
TEST = (date(2026, 3, 1), date(2026, 11, 30))
PREREG = ROOT / "prereg" / "v1.yaml"  # unlocks the test window once its .ots proof is in a Bitcoin block


def days_between(first: date, last: date) -> list[date]:
    return list(pd.date_range(first, last, freq="D").date)


def assert_test_locked(days) -> None:
    """Refuse any test-window day until the pre-registration is stamped and the stamp is in a Bitcoin block.

    The proof (prereg/v1.yaml.ots) must commit to the file as it is now; the test is then run once."""
    hit = sorted({d for d in days if TEST[0] <= d <= TEST[1]})
    if hit and not stamp.confirmed_height(PREREG):
        raise RuntimeError(
            f"{len(hit)} test-window day(s) requested ({hit[0]} .. {hit[-1]}) but the pre-registration "
            f"{PREREG.name} has no Bitcoin-confirmed OpenTimestamps proof ({PREREG.name}.ots: "
            f"{stamp.ots_status(PREREG)})"
        )


# ---------------------------------------------------------------- per-observation scores

def trapezoid_weights(taus=G21) -> np.ndarray:
    """Weights w_k so that sum_k w_k f(tau_k) is the trapezoid rule for the integral of f over [tau_1, tau_K]."""
    t = np.asarray(taus, dtype=float)
    w = np.empty_like(t)
    w[1:-1] = (t[2:] - t[:-2]) / 2
    w[0] = (t[1] - t[0]) / 2
    w[-1] = (t[-1] - t[-2]) / 2
    return w


def pinball(y, q, tau):
    """rho_tau(y - q) = u (tau - 1[u < 0]) with u = y - q."""
    u = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return u * (tau - (u < 0))


def crps(y, q, taus=G21) -> np.ndarray:
    """CRPS of each row: 2 sum_k w_k rho_{tau_k}(y - q_k). y: (n,), q: (n, K) non-decreasing along K."""
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)
    taus = np.asarray(taus, dtype=float)
    u = y[:, None] - q
    return 2 * (u * (taus - (u < 0))) @ trapezoid_weights(taus)


def check_quantiles(q) -> None:
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all():
        raise ValueError("quantiles contain NaN or inf")
    if (np.diff(q, axis=1) < 0).any():
        raise ValueError("quantiles cross (not non-decreasing in tau)")


def clip_to_limits(fc: pd.DataFrame) -> pd.DataFrame:
    """Quantiles cut to the SDAC clearing limits of their delivery day (every arm, live and backtest; decided 2026-12-16).

    The price cannot land outside the limits, so cutting there can only lower the pinball loss."""
    if fc.empty:
        return fc
    limits = fc["delivery_date"].map({d: entsoe.price_limits(d) for d in fc["delivery_date"].unique()})
    return fc.assign(**fc[QCOLS].clip(limits.str[0], limits.str[1], axis=0))


def pit_bins(y, q, taus=G21) -> pd.DataFrame:
    """Share of outcomes in each of the K+1 bins the quantiles cut [0, 1] into, next to the bin's nominal width."""
    k = (np.asarray(y, dtype=float)[:, None] > np.asarray(q, dtype=float)).sum(axis=1)
    edges = np.r_[0.0, np.asarray(taus, dtype=float), 1.0]
    observed = np.bincount(k, minlength=len(edges) - 1) / len(k)
    return pd.DataFrame({"tau_lo": edges[:-1], "tau_hi": edges[1:], "expected": np.diff(edges), "observed": observed})


# ---------------------------------------------------------------- tests on daily losses

def nw_bandwidth(T: int) -> int:
    """floor(4 (T/100)^(2/9)): 5 for T = 275 (test), 4 for 151 (validation), 3 for 30 (live)."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def nw_variance(x, lag: int) -> float:
    """Long-run variance with Bartlett weights: gamma_0 + 2 sum_j (1 - j/(lag+1)) gamma_j, gamma_j with 1/T."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    T = len(x)
    omega = xc @ xc / T
    for j in range(1, lag + 1):
        omega += 2 * (1 - j / (lag + 1)) * (xc[j:] @ xc[:-j]) / T
    return float(omega)


def dm_test(loss_a, loss_b, lag: int | None = None, hln: bool = True) -> dict:
    """Diebold-Mariano test of equal accuracy on daily losses, delta_d = loss_a - loss_b.

    stat > 0 means B has the lower loss. p_b_better is one-sided (H1: B more accurate than A),
    p_two_sided is for any difference. lag=None uses the spec bandwidth.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("loss series contain NaN; align models on common days first")
    T = len(d)
    lag = nw_bandwidth(T) if lag is None else lag
    omega = nw_variance(d, lag)
    if omega <= 0:
        return {"stat": np.nan, "p_b_better": np.nan, "p_two_sided": np.nan, "lag": lag, "T": T}
    stat = d.mean() / np.sqrt(omega / T)
    if hln:  # Harvey-Leybourne-Newbold for h = 1: sqrt((T + 1 - 2h + h(h - 1)/T) / T)
        stat *= np.sqrt((T - 1) / T)
        dist = stats.t(T - 1)
    else:
        dist = stats.norm
    return {"stat": float(stat), "p_b_better": float(dist.sf(stat)),
            "p_two_sided": float(2 * dist.sf(abs(stat))), "lag": lag, "T": T}


def gw_test(loss_a, loss_b) -> dict:
    """Giacomini-White conditional test, one step ahead, instruments h_{d-1} = (1, delta_{d-1}).

    GW = T zbar' Omega^-1 zbar with Z_d = h_{d-1} delta_d and Omega = Z'Z / T; chi2 with 2 degrees of freedom.
    p is for any difference; p_b_better signs the statistic by the mean differential (as epftoolbox does).
    Our refits use expanding windows, so this is a secondary, descriptive test (spec, section 5).
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("loss series contain NaN; align models on common days first")
    Z = np.column_stack([d[1:], d[:-1] * d[1:]])
    T = len(Z)
    zbar = Z.mean(axis=0)
    stat = float(T * zbar @ np.linalg.solve(Z.T @ Z / T, zbar))
    signed = np.sign(d[1:].mean()) * stat
    return {"stat": stat, "p": float(stats.chi2.sf(stat, 2)), "p_b_better": float(stats.chi2.sf(signed, 2)), "T": T}


def mde(loss_a, loss_b, lag: int | None = None, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable mean daily loss difference: (z_{1-alpha/2} + z_power) sigma_HAC / sqrt(T) (~2.80 sigma/sqrt(T))."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    T = len(d)
    lag = nw_bandwidth(T) if lag is None else lag
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * np.sqrt(nw_variance(d, lag) / T))


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error): reject where the adjusted p is <= alpha."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    steps = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(steps, 1.0)
    return out


def compare(daily: pd.DataFrame, model: str, ref: str) -> pd.DataFrame:
    """Does `model` beat `ref`? One row per zone (one-sided DM, Holm over the zones) plus POOLED, the single DM test on
    the cross-zone mean daily loss (days every zone has). `daily` = evaluate()'s common-days losses."""
    loss = daily.pivot_table(index=["zone", "delivery_date"], columns="model", values="loss")[[ref, model]]
    wide = loss.unstack("zone").dropna()
    groups = [(z, g[ref].to_numpy(), g[model].to_numpy()) for z, g in loss.groupby(level="zone")]
    groups.append(("POOLED", wide[ref].mean(axis=1).to_numpy(), wide[model].mean(axis=1).to_numpy()))
    rows = []
    for zone, a, b in groups:
        dm, m = dm_test(a, b), mde(a, b)
        rows.append({"zone": zone, "model": model, "vs": ref, "T": dm["T"], "crps_ref": a.mean(), "crps": b.mean(),
                     "skill": 1 - b.sum() / a.sum(), "dm_stat": dm["stat"], "p_better": dm["p_b_better"],
                     "mde_pct_of_ref": m / a.mean()})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.r_[holm(out["p_better"].to_numpy()[:-1]), np.nan]
    return out


def block_bootstrap_ci(hits, n, block: int = 7, reps: int = 10_000, level: float = 0.95, seed: int = 0):
    """CI for a coverage rate sum(hits)/sum(n) from a moving-block bootstrap over days.

    hits, n: per-day counts. Days, and quarter-hours within a day, are dependent, so whole 7-day blocks
    are resampled. Fixed seed: same data, same interval.
    """
    hits = np.asarray(hits, dtype=float)
    n = np.asarray(n, dtype=float)
    T = len(hits)
    if T < block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T - block + 1, size=(reps, -(-T // block)))
    idx = (starts[..., None] + np.arange(block)).reshape(reps, -1)[:, :T]
    rates = hits[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.quantile(rates, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


# ---------------------------------------------------------------- tables

def score(forecast: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Per-quarter-hour CRPS and interval hits.

    forecast: model, zone, delivery_date, event_ts, q01..q99. actual: zone, event_ts, price_eur_mwh.
    Rows without an actual price are dropped here and the day then counts as incomplete.
    """
    assert_test_locked(forecast["delivery_date"].unique())
    check_quantiles(forecast[QCOLS].to_numpy())
    df = forecast.merge(actual[["zone", "event_ts", "price_eur_mwh"]], on=["zone", "event_ts"], how="inner",
                        validate="many_to_one")
    y = df["price_eur_mwh"].to_numpy()
    q = df[QCOLS].to_numpy()
    out = df[["model", "zone", "delivery_date", "event_ts"]].assign(y=y, crps=crps(y, q))
    out["pit_bin"] = (y[:, None] > q).sum(axis=1)  # 0 = below q01, ..., 21 = above q99 (bins of pit_bins)
    for name, (lo, hi, _) in INTERVALS.items():
        out[f"hit_{name}"] = (y >= df[lo].to_numpy()) & (y <= df[hi].to_numpy())
    return out


def daily_losses(scores: pd.DataFrame) -> pd.DataFrame:
    """Daily loss per model, zone and day, with `complete` = every quarter-hour of the Berlin day scored."""
    g = scores.groupby(["model", "zone", "delivery_date"])
    out = g.agg(loss=("crps", "mean"), n=("crps", "size"),
                **{f"hits_{k}": (f"hit_{k}", "sum") for k in INTERVALS}).reset_index()
    expected = out["delivery_date"].map({d: int(day_hours(d) * 4) for d in out["delivery_date"].unique()})
    out["complete"] = out["n"].eq(expected)
    return out


def common_days(daily: pd.DataFrame, models: list[str], days: list[date]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep (zone, day) pairs where every model has a complete scored day. Returns (kept rows, dropped pairs)."""
    zones = sorted(daily["zone"].unique())
    full = pd.MultiIndex.from_product([zones, days], names=["zone", "delivery_date"])
    ok = (daily[daily["complete"] & daily["model"].isin(models)]
          .groupby(["zone", "delivery_date"])["model"].nunique().reindex(full, fill_value=0).eq(len(models)))
    keep = ok[ok].index
    dropped = ok[~ok].reset_index()[["zone", "delivery_date"]]
    kept = daily.set_index(["zone", "delivery_date"]).loc[lambda x: x.index.isin(keep)].reset_index()
    return kept[kept["model"].isin(models)], dropped


def evaluate(forecasts: pd.DataFrame, actual: pd.DataFrame, days: list[date],
             references: list[str]) -> dict[str, pd.DataFrame]:
    """Summary per zone and model on common days: CRPS, CRPSS vs each reference, coverage with CIs, PIT tails,
    DM / GW / MDE of every other model against each reference, and CRPS by month."""
    models = sorted(forecasts["model"].unique(), key=lambda m: (m not in references, m))
    if not set(references) <= set(models):
        raise ValueError(f"references {references} not all among the models {models}")
    scores = score(forecasts, actual)
    daily, dropped = common_days(daily_losses(scores), models, days)
    scores = scores.merge(daily[["model", "zone", "delivery_date"]], on=["model", "zone", "delivery_date"])
    losses = daily.pivot_table(index=["zone", "delivery_date"], columns="model", values="loss")  # common days: no gaps

    rows, tests = [], []
    for (zone, model), g in daily.groupby(["zone", "model"]):
        loss = losses.loc[zone, model]
        row = {"zone": zone, "model": model, "days": len(g), "crps": loss.mean()}
        for ref in references:
            r = losses.loc[zone, ref]
            row[f"crpss_vs_{ref}"] = 1 - loss.sum() / r.sum() if r.sum() > 0 else np.nan  # NaN if ref is perfect
        for k in INTERVALS:
            lo, hi = block_bootstrap_ci(g[f"hits_{k}"], g["n"])
            row |= {f"cov_{k}": g[f"hits_{k}"].sum() / g["n"].sum(), f"cov_{k}_lo": lo, f"cov_{k}_hi": hi}
        pit = scores.loc[(scores["zone"] == zone) & (scores["model"] == model), "pit_bin"]
        row |= {"below_q05": (pit <= 1).mean(), "above_q95": (pit >= len(G21) - 1).mean()}  # nominal 5% each
        rows.append(row)
        for ref in references:
            if model == ref or (model in references and references.index(model) < references.index(ref)):
                continue  # each pair of references is tested once: later reference vs earlier one
            a, b = losses.loc[zone, ref].to_numpy(), loss.to_numpy()
            dm, gw, m = dm_test(a, b), gw_test(a, b), mde(a, b)
            tests.append({"zone": zone, "model": model, "vs": ref, "T": dm["T"], "nw_lag": dm["lag"],
                          "mean_diff": (a - b).mean(), "dm_stat": dm["stat"],
                          "dm_p_model_better": dm["p_b_better"], "dm_p_two_sided": dm["p_two_sided"],
                          "gw_stat": gw["stat"], "gw_p": gw["p"], "mde": m,
                          "mde_pct_of_ref": m / a.mean() if a.mean() > 0 else np.nan,
                          "acf1_diff": float(pd.Series(a - b).autocorr(1))})
    monthly = (daily.assign(month=pd.to_datetime(daily["delivery_date"]).dt.strftime("%Y-%m"))
               .pivot_table(index=["zone", "model"], columns="month", values="loss", aggfunc="mean"))
    pit = (scores.groupby(["zone", "model"])["pit_bin"].value_counts(normalize=True)
           .unstack(fill_value=0.0).reindex(columns=range(len(G21) + 1), fill_value=0.0))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests = tests.sort_values(["vs", "model", "zone"], ignore_index=True)
    return {"summary": pd.DataFrame(rows), "tests": tests, "monthly": monthly, "pit": pit,
            "daily": daily, "dropped": dropped}
