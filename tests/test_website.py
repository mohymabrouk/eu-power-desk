"""The results page: every number comes from the tables, and nothing private gets in."""

import re
from datetime import date, timedelta
from xml.etree import ElementTree

import pandas as pd
import pytest

from eu_power_desk import scoring, website
from eu_power_desk.final_test import tidy

ZONES = ["DE-LU", "FR"]
LOSS = {"A0_EPF": 20.0, "A1": 15.0, "A1_WX": 12.0, "A2": 16.0, "A2_WX": 13.0, "A2_WX_CAL": 11.0, "A3_NOCOV": 14.0,
        "A4_NOCOV": 12.5, "A4_WX": 10.0}


def tables(folder, first=scoring.VALIDATION[0]):
    rows = [{"model": m, "zone": z, "delivery_date": first + timedelta(days=i), "loss": v, "n": 96,
             "hits_PI80": 77, "hits_PI90": 72 if m == "A2_WX" else 86, "complete": True}
            for m, v in LOSS.items() for z in ZONES for i in range(3)]
    pd.DataFrame(rows).to_parquet(folder / "recal_validation_daily.parquet")
    arms = {"PF": 250.0, **{a: 200.0 + 5 * k for k, a in enumerate(website.STRATEGIES)}}
    pd.DataFrame({"arm": list(arms), "eur_per_mw_day": list(arms.values()), "pct_of_pf": [v / 2.5 for v in arms.values()],
                  "fcr_eur_day": 98765.4}).to_parquet(folder / "stochastic_summary.parquet")
    DIFF.to_parquet(folder / "stochastic_differences.parquet")


DIFF = pd.DataFrame([{"a": "SP-COP-A4_WX", "b": "SP-COP-A1_WX", "diff_eur_mw_day": 9.0, "ci_lo": 5.0, "ci_hi": 13.0},
                     {"a": "SP-COP-A4_WX", "b": "PTO-A4_WX", "diff_eur_mw_day": 0.7, "ci_lo": -0.2, "ci_hi": 1.4}])


def live(folder):
    log = {"stage": "DA", "zones_complete": 10, "first_gen_time": "2026-12-16T13:22:14+00:00", "margin_s": 76000}
    pd.DataFrame([{**log, "delivery_date": "2026-12-18", "file": "a.csv", "on_time": True, "created_ts": "1"},
                  {**log, "delivery_date": "2026-12-19", "file": "late.csv", "on_time": False, "created_ts": "2"},
                  ]).to_csv(folder / "decision_log.csv", index=False)
    pd.DataFrame([{"model": "A0", "zone": z, "delivery_date": "2026-12-18", "loss": v, "file": "a.csv"}
                  for z, v in zip(ZONES, (30.0, 31.0))]).to_csv(folder / "scores.csv", index=False)


def test_numbers_on_the_page_come_from_the_tables(tmp_path):
    tables(tmp_path)
    live(tmp_path)
    page = website.build(tmp_path, tmp_path)
    text = re.sub(r"<[^>]+>", " ", page)
    assert "50%" in text  # best model 10 vs naive 20
    assert "89.6%" in text  # 86 of 96 inside the band
    assert "the better forecast pays off, and the cleverer optimiser adds nothing measurable here" in text
    assert "Validation results only" in text and "What we claimed" not in text
    assert "same day last week 30.5" in text and "2026-12-18" in text
    assert "2026-12-19" not in text  # late: not in the record
    assert "Chronos-2 with weather" not in text  # A3_WX is not in the tables, so not on the page


def results(path, h1=1.0, h5=(4.0, 1.0, 7.0)):
    """The final test's table in final_test.py's format: other numbers than the validation tables."""
    rows = [{"zone": z, "model": m, "crps": v + 1, "cov_PI80": 0.8, "cov_PI90": 0.885, "days": 270}
            for m, v in LOSS.items() for z in [*ZONES, "POOLED"]]
    holm = [{"zone": z, "model": "A4_WX", "vs": "X", "skill": 0.123, "reject": r}
            for z, r in ((ZONES[0], 1.0), (ZONES[1], 0.0), ("POOLED", h1))]
    h4 = [{"zone": z, "model": "A4_WX", "within": w, "reject": r} for z, w, r in (
        (ZONES[0], 1, None), (ZONES[1], 0, None), ("ALL", 1, 0))]
    arms = {"PF": 260.0, "SP-COP-A4_WX": 222.0, "PTO-A4_WX": 221.0, "SP-COP-A1_WX": 218.0}
    bat = pd.DataFrame({"arm": list(arms), "eur_per_mw_day": list(arms.values()), "pct_of_pf": [v / 2.6 for v in arms.values()]})
    d = dict(zip(("diff_eur_mw_day", "ci_lo", "ci_hi"), h5)) | {"reject": float(h5[1] > 0)}
    pairs = {"H5": ("SP-COP-A4_WX", "SP-COP-A1_WX"), "H6": ("SP-COP-A4_WX", "DA-COP-A4_WX"),
             "battery_differences": ("SP-COP-A4_WX", "PTO-A4_WX")}
    out = [tidy("scores", pd.DataFrame(rows)), tidy("H4", pd.DataFrame(h4)), tidy("battery", bat, model="arm"),
           *(tidy(h, pd.DataFrame(holm)) for h in ("H1", "H2", "H3")),
           *(tidy(k, pd.DataFrame([{"a": a, "b": b, **d}]), model="a", vs="b") for k, (a, b) in pairs.items())]
    pd.concat(out, ignore_index=True).to_parquet(path)
    return path


def test_the_final_test_replaces_the_validation_numbers(tmp_path):
    tables(tmp_path)
    assert "Validation results only" in website.build(tmp_path, tmp_path, tmp_path / "test_v1.parquet")  # not run yet
    page = website.build(tmp_path, tmp_path, results(tmp_path / "test_v1.parquet"))
    text = " ".join(re.sub(r"<[^>]+>", " ", page).split())
    assert "Final test, 01 Mar 2026 to 30 Nov 2026 (270 days" in text and "Validation results only" not in text
    assert "48%" in text and "88.5%" in text  # 11 vs 21
    assert "with the same weather 12.3% lower error, clear in 1 of 2 zones Yes" in text  # H1: the pooled test decides
    assert "Weather lowers its error 12.3% lower error, clear in 1 of 2 zones In 1 of 2 zones" in text
    assert "at least 8 of 10 zones 1 of 2 zones No" in text
    assert "than with the regression +4.0 EUR per MW and day (95% interval +1.0 to +7.0) Yes" in text
    shown = re.sub(r"<[^>]+>", " ", page.split("<main>")[1].split("</main>")[0])
    assert "+9.0" not in shown and "250.0" not in shown and "260.0" in shown  # nothing left of validation


def test_a_failed_claim_is_shown_as_failed(tmp_path):
    tables(tmp_path)
    page = website.build(tmp_path, tmp_path, results(tmp_path / "t.parquet", h1=0.0, h5=(-2.0, -5.0, 1.0)))
    text = " ".join(re.sub(r"<[^>]+>", " ", page).split())
    assert "clear in 1 of 2 zones Not shown" in text
    assert "-2.0 EUR per MW and day (95% interval -5.0 to +1.0) Not shown" in text
    assert "the better forecast adds nothing measurable here" in text


def test_page_is_self_contained_and_shows_no_reserve_revenue(tmp_path):
    tables(tmp_path)
    page = website.build(tmp_path, tmp_path)  # no live logs at all
    assert not re.search(r"(src|href)=|https?://|@import|url\(", page)
    assert "98765" not in page and "No live forecast yet" in page
    assert "Private draft" in page and "noindex" in page


def test_days_outside_validation_are_refused(tmp_path):
    tables(tmp_path, first=date(2026, 3, 1))
    with pytest.raises(RuntimeError, match="validation"):
        website.build(tmp_path, tmp_path)


def test_readme_charts_come_from_the_tables(tmp_path):
    tables(tmp_path)
    charts = website.readme_charts(website.validation_numbers(tmp_path))
    assert set(charts) == {"accuracy.svg", "weather_by_zone.svg", "battery.svg"}
    for name, text in charts.items():
        ElementTree.fromstring(text)  # well-formed
        assert f"assets/{name}" in (website.ROOT / "README.md").read_text(encoding="utf-8")
    assert ">20.0<" in charts["accuracy.svg"] and ">10.0<" in charts["accuracy.svg"]  # naive and best model
    assert "Chronos-2 with weather" not in charts["accuracy.svg"]  # not in the tables
