import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest

from eu_power_desk import entsoe
from eu_power_desk.calendars import day_hours
from eu_power_desk.common import berlin_ts

LOG = logging.getLogger("test")
NS = "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"


def a44_xml(points: dict[int, float], start: str, end: str, res: str = "PT15M", curve: str = "A03") -> str:
    pts = "".join(f"<Point><position>{p}</position><price.amount>{v}</price.amount></Point>" for p, v in points.items())
    return (
        f'<?xml version="1.0" encoding="utf-8"?><Publication_MarketDocument xmlns="{NS}">'
        "<mRID>doc1</mRID><revisionNumber>1</revisionNumber><TimeSeries><mRID>1</mRID>"
        "<businessType>A62</businessType><contract_MarketAgreement.type>A01</contract_MarketAgreement.type>"
        f"<currency_Unit.name>EUR</currency_Unit.name><curveType>{curve}</curveType>"
        f"<Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval>"
        f"<resolution>{res}</resolution>{pts}</Period></TimeSeries></Publication_MarketDocument>"
    )


def test_a03_points_are_forward_filled_and_flagged(tmp_path):
    path = tmp_path / "day.xml"
    path.write_text(a44_xml({1: 10.0, 2: 11.0, 5: 12.0}, "2026-05-31T22:00Z", "2026-06-01T22:00Z"))
    df = entsoe.parse_file(path, "price.amount")
    assert len(df) == 96
    assert df["value"].tolist()[:6] == [10.0, 11.0, 11.0, 11.0, 12.0, 12.0]
    assert int(df["a03_filled"].sum()) == 93
    assert df["currency"].eq("EUR").all() and df["revision_number"].eq(1).all()


def day_rows(day, res, price, seq="", contract="A01", currency="EUR", zone="DE-LU"):
    n = int(day_hours(day) * 60 / res)
    return pd.DataFrame(
        {
            "zone": zone,
            "delivery_date": day,
            "event_ts": pd.date_range(berlin_ts(day, 0), periods=n, freq=f"{res}min"),
            "resolution_min": res,
            "price_eur_mwh": price if np.ndim(price) else np.full(n, float(price)),
            "classification_seq": seq,
            "contract_type": contract,
            "currency": currency,
            "a03_filled": False,
        }
    )


DAY = date(2026, 6, 1)


def test_sdac_keeps_seq1_and_drops_other_auctions():
    df = pd.concat([day_rows(DAY, 15, 50, seq="1"), day_rows(DAY, 15, 70, seq="2"),
                    day_rows(DAY, 15, 90, seq="1", contract="A07")])
    out = entsoe.select_sdac(df, LOG)
    assert len(out) == 96 and out["price_eur_mwh"].eq(50).all()


def test_sdac_unknown_series_stops_the_run():
    with pytest.raises(RuntimeError, match="unknown"):
        entsoe.select_sdac(day_rows(DAY, 15, 50, seq="3"), LOG)


def test_sdac_drops_non_eur():
    df = pd.concat([day_rows(DAY, 15, 50), day_rows(DAY, 15, 200, currency="PLN", zone="PL")])
    out = entsoe.select_sdac(df, LOG)
    assert set(out["zone"]) == {"DE-LU"}


def test_sdac_collapses_hourly_prices_published_as_quarter_hours():
    old = date(2025, 7, 1)
    out = entsoe.select_sdac(day_rows(old, 15, np.repeat(np.arange(24.0), 4)), LOG)
    assert len(out) == 24 and out["resolution_min"].eq(60).all()
    assert out["price_eur_mwh"].tolist() == list(np.arange(24.0))


def test_sdac_rejects_different_quarter_hours_before_the_switch():
    old = date(2025, 7, 1)
    with pytest.raises(RuntimeError, match="differ within an hour"):
        entsoe.select_sdac(day_rows(old, 15, np.arange(96.0)), LOG)


def test_sdac_rejects_a_short_day():
    with pytest.raises(RuntimeError, match="wrong number of rows"):
        entsoe.select_sdac(day_rows(DAY, 15, 50).iloc[:95], LOG)


@pytest.mark.parametrize("day, limits", [
    (date(2021, 1, 1), (-500, 3000)),
    (date(2022, 5, 10), (-500, 3000)),  # traded on 2022-05-09, before the +4000 cap
    (date(2022, 5, 11), (-500, 4000)),
    (date(2026, 5, 28), (-500, 4000)),
    (date(2026, 5, 29), (-600, 4000)),  # first delivery day with the -600 floor
    (date(2026, 12, 15), (-600, 4000)),
])
def test_sdac_price_limits_by_delivery_day(day, limits):
    assert entsoe.price_limits(day) == limits
