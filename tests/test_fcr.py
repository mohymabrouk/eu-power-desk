from datetime import date

import numpy as np
import pandas as pd

from eu_power_desk import fcr

BLOCKS = ["NEGPOS_00_04", "NEGPOS_04_08", "NEGPOS_08_12", "NEGPOS_12_16", "NEGPOS_16_20", "NEGPOS_20_24"]


def results_file(path, day: date, prefix: str, tender: int = 1):
    pd.DataFrame(
        {
            "DATE_FROM": [pd.Timestamp(day)] * 6,
            "DATE_TO": [pd.Timestamp(day)] * 6,
            "PRODUCT_TYPE": ["FCR"] * 6,
            "TENDER_NUMBER": [tender] * 6,
            "PRODUCTNAME": BLOCKS,
            "CROSSBORDER_SETTLEMENTCAPACITY_PRICE_[EUR/MW]": np.arange(6.0),
            f"{prefix}_DEMAND_[MW]": [570.0] * 6,
            f"{prefix}_SETTLEMENTCAPACITY_PRICE_[EUR/MW]": np.arange(6.0) + 10,
            f"{prefix}_DEFICIT(-)_SURPLUS(+)_[MW]": [0.0] * 6,
        }
    ).to_excel(path, index=False)


def test_old_country_codes_are_normalised(tmp_path):
    path = tmp_path / "old.xlsx"
    results_file(path, date(2021, 6, 1), "DE")
    rows = fcr.parse_results_file(path, date(2021, 6, 1))
    assert {r["country"] for r in rows} == {"GERMANY"}
    assert [r["settlement_price_eur_mw"] for r in rows] == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]


def test_first_block_is_three_hours_on_the_march_dst_day(tmp_path):
    day = date(2026, 3, 29)
    path = tmp_path / "dst.xlsx"
    results_file(path, day, "GERMANY")
    rows = pd.DataFrame(fcr.parse_results_file(path, day))
    hours = (pd.to_datetime(rows["block_end_ts"]) - pd.to_datetime(rows["block_start_ts"])).dt.total_seconds() / 3600
    assert hours.tolist() == [3, 4, 4, 4, 4, 4]


def test_german_price_prefers_first_auction_and_falls_back_to_second():
    def rows(day, tender, price):
        return pd.DataFrame({"delivery_date": day, "block_start_ts": pd.Timestamp("2026-01-01", tz="UTC"),
                             "country": "GERMANY", "tender_number": tender, "settlement_price_eur_mw": [price]})

    both, only_second = date(2023, 5, 15), date(2021, 10, 3)
    df = pd.concat([rows(both, 1, 10.0), rows(both, 2, np.nan), rows(only_second, 2, 1634.52)])
    out = fcr.german_price(df).set_index("delivery_date")
    assert out.loc[both, "settlement_price_eur_mw"] == 10.0 and out.loc[both, "tender_number"] == 1
    assert out.loc[only_second, "tender_number"] == 2
