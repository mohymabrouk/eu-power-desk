"""The results page: every number comes from the tables, and nothing private gets in."""

import re
from datetime import date, timedelta

import pandas as pd
import pytest

from eu_power_desk import scoring, website

ZONES = ["DE-LU", "FR"]
LOSS = {"A0_EPF": 20.0, "A1": 15.0, "A1_WX": 12.0, "A2": 16.0, "A2_WX": 13.0, "A2_WX_CAL": 10.0, "A3_NOCOV": 14.0}


def tables(folder, first=scoring.VALIDATION[0]):
    rows = [{"model": m, "zone": z, "delivery_date": first + timedelta(days=i), "loss": v, "n": 96,
             "hits_PI80": 77, "hits_PI90": 72 if m == "A2_WX" else 86, "complete": True}
            for m, v in LOSS.items() for z in ZONES for i in range(3)]
    pd.DataFrame(rows).to_parquet(folder / "recal_validation_daily.parquet")
    arms = {"PF": 250.0, **{a: 200.0 + 5 * k for k, a in enumerate(website.STRATEGIES)}}
    pd.DataFrame({"arm": list(arms), "eur_per_mw_day": list(arms.values()), "pct_of_pf": [v / 2.5 for v in arms.values()],
                  "fcr_eur_day": 98765.4}).to_parquet(folder / "stochastic_summary.parquet")
    pd.DataFrame([{"a": "PTO-A2_WX", "b": "PTO-A1", "diff_eur_mw_day": 9.0, "ci_lo": 5.0, "ci_hi": 13.0},
                  {"a": "SP-COP-A2_WX", "b": "PTO-A2_WX", "diff_eur_mw_day": 0.7, "ci_lo": -0.2, "ci_hi": 1.4},
                  ]).to_parquet(folder / "stochastic_differences.parquet")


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
    assert "89.6%" in text  # 86 of 96 inside the corrected band
    assert "adds nothing measurable here" in text  # interval around 0
    assert "A0 30.5" in text and "2026-12-18" in text
    assert "2026-12-19" not in text  # late: not in the record
    assert "Chronos-3" not in text.split("Chronos models")[0]  # not in the tables, so not on the page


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
