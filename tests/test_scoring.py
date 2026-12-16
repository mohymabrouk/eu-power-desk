"""Scoring code checked against known answers, epftoolbox's own output, and simulated null hypotheses."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from conftest import write_ots
from eu_power_desk import scoring
from eu_power_desk.a0 import target_index
from eu_power_desk.scoring import G21, QCOLS


# ---------------------------------------------------------------- CRPS

def test_grid_and_weights():
    assert len(G21) == 21 and G21[0] == 0.01 and G21[-1] == 0.99 and np.allclose(np.diff(G21)[1:-1], 0.05)
    assert QCOLS[:3] == ["q01", "q05", "q10"] and QCOLS[-1] == "q99"
    w = scoring.trapezoid_weights()
    assert w.sum() == pytest.approx(0.98)
    f = np.cos(3 * G21) + G21**2  # any function: weights reproduce the trapezoid rule
    assert w @ f == pytest.approx(np.sum(np.diff(G21) * (f[1:] + f[:-1]) / 2))


def test_pinball_by_hand():
    assert scoring.pinball(10, 8, 0.9) == pytest.approx(1.8)
    assert scoring.pinball(8, 10, 0.9) == pytest.approx(0.2)
    assert scoring.pinball(5, 5, 0.3) == 0


def test_crps_of_a_point_forecast_is_098_mae():
    # all 21 quantiles equal c: 2 sum w_k rho_k(u) = 0.98 |u| exactly (the integral is truncated to [0.01, 0.99])
    y = np.array([-40.0, 0.0, 3.5, 120.0])
    q = np.full((4, 21), 3.5)
    assert np.allclose(scoring.crps(y, q), 0.98 * np.abs(y - 3.5))


def normal_crps(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def test_crps_matches_closed_form_normal():
    y = np.linspace(-4, 6, 41)
    taus = (np.arange(4000) + 0.5) / 4000  # dense grid: the quantile form converges to the exact CRPS
    q = np.tile(1.0 + 2.0 * stats.norm.ppf(taus), (len(y), 1))
    assert np.allclose(scoring.crps(y, q, taus), normal_crps(y, 1.0, 2.0), rtol=2e-3, atol=2e-3)


def test_g21_truncation_bias_is_small_and_equal_for_all_models():
    # On G21 the tails beyond [0.01, 0.99] are cut for every model alike; for a normal it costs ~2-3%.
    y = stats.norm.ppf((np.arange(2000) + 0.5) / 2000)
    q = np.tile(stats.norm.ppf(G21), (len(y), 1))
    ratio = scoring.crps(y, q).mean() / normal_crps(y, 0, 1).mean()
    assert 0.95 < ratio < 1.0


def test_quantile_contract():
    good = np.tile(np.arange(21.0), (3, 1))
    scoring.check_quantiles(good)
    crossing = good.copy()
    crossing[1, 5] = 100
    with pytest.raises(ValueError, match="cross"):
        scoring.check_quantiles(crossing)
    missing = good.copy()
    missing[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        scoring.check_quantiles(missing)


def test_pit_is_flat_for_a_calibrated_forecast():
    y = np.random.default_rng(1).standard_normal(50_000)
    q = np.tile(stats.norm.ppf(G21), (len(y), 1))
    pit = scoring.pit_bins(y, q)
    assert pit["expected"].sum() == pytest.approx(1) and len(pit) == 22
    assert np.allclose(pit["observed"], pit["expected"], atol=0.006)


# ---------------------------------------------------------------- DM / GW / MDE

def test_newey_west_by_hand():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert scoring.nw_variance(x, 0) == pytest.approx(1.25)
    assert scoring.nw_variance(x, 1) == pytest.approx(1.25 + 2 * 0.5 * 0.3125)


def test_bandwidths_from_the_spec():
    assert [scoring.nw_bandwidth(T) for T in (275, 151, 30)] == [5, 4, 3]


def toy_epftoolbox():
    """Deterministic hourly toy data; the reference p-values below were produced by epftoolbox
    (github.com/jeslago/epftoolbox, Apache-2.0) DM/GW, version='multivariate', norm=1, on exactly this input."""
    d = np.arange(60)[:, None].astype(float)
    h = np.arange(24)[None, :].astype(float)
    real = 50 + 20 * np.sin(2 * np.pi * h / 24) + 5 * np.sin(0.7 * d)
    e1 = 3.0 * np.sin(1.3 * d + 0.5 * h) + 2.0 * np.cos(0.37 * d * h)
    e2 = 2.9 * np.sin(2.1 * d + 0.9 * h + 1.0) + 2.0 * np.cos(0.53 * d * h + 0.2) + 0.2 * np.sin(0.9 * d)
    return np.abs(e1).mean(axis=1), np.abs(e2).mean(axis=1)  # daily losses of forecasts 1 and 2


def test_dm_equals_epftoolbox():
    l1, l2 = toy_epftoolbox()
    assert scoring.dm_test(l1, l2, lag=0, hln=False)["p_b_better"] == pytest.approx(0.0034652945065347662, rel=1e-9)
    assert scoring.dm_test(l2, l1, lag=0, hln=False)["p_b_better"] == pytest.approx(0.9965347054934652, rel=1e-9)


def test_gw_equals_epftoolbox():
    l1, l2 = toy_epftoolbox()
    assert scoring.gw_test(l1, l2)["p_b_better"] == pytest.approx(0.03574984733841602, rel=1e-8)
    assert scoring.gw_test(l2, l1)["p_b_better"] == pytest.approx(1.0)


def test_dm_hln_and_newey_west_are_more_cautious():
    l1, l2 = toy_epftoolbox()
    plain = scoring.dm_test(l1, l2, lag=0, hln=False)["p_b_better"]
    assert scoring.dm_test(l1, l2, lag=0, hln=True)["p_b_better"] > plain


def ar1(rng, n_sims, T, phi):
    e = rng.standard_normal((n_sims, T))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0] / np.sqrt(1 - phi**2)
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def test_dm_false_alarm_rate_is_about_5_percent():
    # Two equally good forecasts, independent days: without lags the test is exact (5.0%); the spec's
    # Newey-West lag 4 + HLN gives ~6%.
    d = ar1(np.random.default_rng(7), 4000, 151, 0.0)
    exact = np.array([scoring.dm_test(x, np.zeros_like(x), lag=0)["p_two_sided"] for x in d])
    spec = np.array([scoring.dm_test(x, np.zeros_like(x))["p_two_sided"] for x in d])
    assert 0.04 < (exact < 0.05).mean() < 0.06
    assert 0.04 < (spec < 0.05).mean() < 0.075


def test_dm_over_rejects_with_autocorrelated_losses():
    # Known small-sample weakness of Newey-West HAC tests, measured 2026-12-14: with AR(1) daily loss
    # differentials (phi = 0.3, T = 151) the spec's DM flags ~8% instead of 5%; ignoring the lags would flag ~15%.
    # Flagged for the pre-registration (option: fixed-b / EWC variance). This test pins the current behaviour.
    d = ar1(np.random.default_rng(7), 4000, 151, 0.3)
    spec = (np.array([scoring.dm_test(x, np.zeros_like(x))["p_two_sided"] for x in d]) < 0.05).mean()
    no_lags = (np.array([scoring.dm_test(x, np.zeros_like(x), lag=0)["p_two_sided"] for x in d]) < 0.05).mean()
    assert 0.06 < spec < 0.10 and no_lags > 0.12


def test_dm_detects_a_real_difference():
    rng = np.random.default_rng(8)
    better = [scoring.dm_test(0.5 + x, np.zeros_like(x))["p_b_better"] for x in ar1(rng, 500, 151, 0.3)]
    assert (np.array(better) < 0.05).mean() > 0.9


def test_gw_false_alarm_rate_is_about_5_percent():
    d = np.random.default_rng(9).standard_normal((4000, 151))
    p = np.array([scoring.gw_test(x, np.zeros_like(x))["p"] for x in d])
    assert 0.03 < (p < 0.05).mean() < 0.075


def test_mde_formula():
    x = np.random.default_rng(3).standard_normal(151)
    expected = (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * np.sqrt(scoring.nw_variance(x, 4) / 151)
    assert scoring.mde(x, np.zeros_like(x)) == pytest.approx(expected)
    assert stats.norm.ppf(0.975) + stats.norm.ppf(0.8) == pytest.approx(2.80, abs=0.01)


def test_block_bootstrap_ci():
    rng = np.random.default_rng(4)
    n = np.full(151, 96)
    hits = rng.binomial(96, 0.8, size=151)
    lo, hi = scoring.block_bootstrap_ci(hits, n)
    assert lo < hits.sum() / n.sum() < hi and lo < 0.8 < hi and hi - lo < 0.03
    assert scoring.block_bootstrap_ci(hits, n) == (lo, hi)  # fixed seed: reproducible


# ---------------------------------------------------------------- tables and the test lock

def test_test_window_is_locked(monkeypatch, tmp_path):
    scoring.assert_test_locked([date(2025, 10, 1), date(2026, 2, 28), date(2026, 12, 15)])  # validation, live
    with pytest.raises(RuntimeError, match="pre-registration"):
        scoring.assert_test_locked([date(2026, 2, 28), date(2026, 3, 1)])

    prereg = tmp_path / "v1.yaml"
    prereg.write_text("status: FROZEN\n", encoding="utf-8")
    monkeypatch.setattr(scoring, "PREREG", prereg)
    with pytest.raises(RuntimeError, match="missing"):  # no proof at all
        scoring.assert_test_locked([date(2026, 3, 1)])
    (tmp_path / "v1.yaml.ots").write_bytes(b"not a proof")
    with pytest.raises(RuntimeError, match="invalid"):
        scoring.assert_test_locked([date(2026, 3, 1)])
    write_ots(prereg, height=None)  # submitted but not yet in a Bitcoin block
    with pytest.raises(RuntimeError, match="pending"):
        scoring.assert_test_locked([date(2026, 3, 1)])
    write_ots(prereg)
    scoring.assert_test_locked([date(2026, 3, 1)])  # confirmed: open
    prereg.write_text("status: FROZEN\nedited after the stamp\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after stamping"):
        scoring.assert_test_locked([date(2026, 3, 1)])


def synthetic_case():
    """One zone, 14 validation days, actual = 50; model A always 2 off, model B 1 off but missing one day."""
    days = scoring.days_between(date(2025, 11, 3), date(2025, 11, 16))
    frames, actual = [], []
    for d in days:
        idx = target_index(d)
        actual.append(pd.DataFrame({"zone": "NL", "delivery_date": d, "event_ts": idx, "price_eur_mwh": 50.0}))
        for model, off in (("A", 2.0), ("B", 1.0)):
            if model == "B" and d == days[5]:
                continue
            q = pd.DataFrame(np.tile(50 + off + np.linspace(-0.5, 0.5, 21), (len(idx), 1)), columns=QCOLS)
            frames.append(q.assign(model=model, zone="NL", delivery_date=d, event_ts=idx))
    return pd.concat(frames, ignore_index=True), pd.concat(actual, ignore_index=True), days


def test_evaluate_uses_common_days_only():
    fc, actual, days = synthetic_case()
    res = scoring.evaluate(fc, actual, days, references=["A"])
    assert res["dropped"]["delivery_date"].tolist() == [days[5]]
    s = res["summary"].set_index("model")
    assert s.loc["A", "days"] == s.loc["B", "days"] == 13
    assert s.loc["B", "crps"] < s.loc["A", "crps"] and s.loc["B", "crpss_vs_A"] > 0 and s.loc["A", "crpss_vs_A"] == 0
    t = res["tests"].iloc[0]
    assert t["model"] == "B" and t["T"] == 13 and t["mean_diff"] > 0


def test_incomplete_actual_day_is_dropped():
    fc, actual, days = synthetic_case()
    actual = actual.drop(actual.index[actual["delivery_date"] == days[0]][:4])  # 4 quarter-hours missing
    res = scoring.evaluate(fc, actual, days, references=["A"])
    assert set(res["dropped"]["delivery_date"]) == {days[0], days[5]}


def test_score_refuses_test_window():
    fc, actual, _ = synthetic_case()
    fc = fc.assign(delivery_date=fc["delivery_date"] + timedelta(days=150))
    with pytest.raises(RuntimeError, match="pre-registration"):
        scoring.score(fc, actual)


def test_holm_matches_the_textbook_steps():
    # sorted 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> running maximum
    np.testing.assert_allclose(scoring.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(scoring.holm([0.5, 0.9]), [1.0, 1.0])  # capped at 1


def test_compare_is_dm_per_zone_plus_one_pooled_test():
    rng = np.random.default_rng(0)
    days = scoring.days_between(date(2025, 10, 1), date(2025, 12, 31))
    rows = []
    for zone, gain in (("A", 2.0), ("B", 0.0)):
        ref = rng.gamma(9, 1.5, len(days))
        rows += [("REF", zone, d, x) for d, x in zip(days, ref)]
        rows += [("NEW", zone, d, x) for d, x in zip(days, ref - gain + rng.normal(0, 1, len(days)))]
    daily = pd.DataFrame(rows, columns=["model", "zone", "delivery_date", "loss"])
    out = scoring.compare(daily, "NEW", "REF").set_index("zone")
    wide = daily.pivot_table(index=["zone", "delivery_date"], columns="model", values="loss")
    assert out.loc["A", "p_better"] == scoring.dm_test(wide.loc["A", "REF"], wide.loc["A", "NEW"])["p_b_better"]
    assert out.loc["A", "p_holm"] < 0.001 and out.loc["B", "p_holm"] > 0.05
    pooled = wide.groupby("delivery_date").mean()
    assert np.isclose(out.loc["POOLED", "skill"], 1 - pooled["NEW"].sum() / pooled["REF"].sum())
    assert np.isnan(out.loc["POOLED", "p_holm"]) and out.loc["POOLED", "T"] == len(days)


def test_clip_to_limits_follows_the_day_and_never_raises_the_loss():
    """Each day is cut at its own SDAC limits (floor -600 from 2026-05-29); a price inside the limits scores no worse."""
    q = np.linspace(-900, 4300, len(scoring.QCOLS))
    days = [date(2026, 5, 28), date(2026, 5, 29)]
    fc = pd.DataFrame([q, q], columns=scoring.QCOLS).assign(delivery_date=days)
    out = scoring.clip_to_limits(fc)
    assert out["q01"].tolist() == [-500, -600] and out["q99"].tolist() == [4000, 4000]
    assert (np.diff(out[scoring.QCOLS], axis=1) >= 0).all()
    assert (out[["q25", "q50", "q75"]] == fc[["q25", "q50", "q75"]]).all().all()
    for y in (-500.0, 0.0, 4000.0):
        y = np.full(2, y)
        assert (scoring.crps(y, out[scoring.QCOLS]) < scoring.crps(y, fc[scoring.QCOLS])).all()
    assert scoring.clip_to_limits(pd.DataFrame()).empty
