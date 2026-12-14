"""Delivery-day calendar per zone: day length (DST), period counts, weekday, public holidays.

Writes
  data/calendar/calendar.parquet   one row per (zone, delivery_date), 2018-10-01 -> 2027-12-31

Run: uv run python -m eu_power_desk.calendars

Delivery days are Europe/Berlin days (SDAC uses CET/CEST for all 10 zones). Holidays are national
public holidays from the `holidays` package (DE-LU uses Germany's national list; regional holidays
are not included). The calendar is known in advance, so it needs no available_ts.
"""

from __future__ import annotations

from datetime import date

import holidays
import pandas as pd

from .common import DATA, berlin_ts, setup_logging, write_parquet

START, END = date(2018, 10, 1), date(2027, 12, 31)
HOLIDAY_COUNTRY = {
    "DE-LU": "DE", "FR": "FR", "NL": "NL", "AT": "AT", "PL": "PL",
    "CZ": "CZ", "HU": "HU", "SE3": "SE", "SE4": "SE", "NO2": "NO",
}
OUT = DATA / "calendar" / "calendar.parquet"


def day_hours(d: date) -> float:
    """Length of Berlin delivery day `d` in hours: 23 (March DST change), 25 (October) or 24."""
    return (berlin_ts(d, 24) - berlin_ts(d, 0)).total_seconds() / 3600


def build(start: date = START, end: date = END) -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D").date
    hours = {d: day_hours(d) for d in days}
    years = range(start.year, end.year + 1)
    frames = []
    for zone, country in HOLIDAY_COUNTRY.items():
        hol = holidays.country_holidays(country, years=years)
        frames.append(
            pd.DataFrame(
                {
                    "zone": zone,
                    "delivery_date": days,
                    "day_start_ts": pd.to_datetime([berlin_ts(d, 0) for d in days], utc=True),
                    "day_hours": [hours[d] for d in days],
                    "n_hours": [int(hours[d]) for d in days],
                    "n_quarter_hours": [int(hours[d] * 4) for d in days],
                    "is_dst_change": [hours[d] != 24 for d in days],
                    "weekday": [d.weekday() for d in days],  # 0 = Monday
                    "is_weekend": [d.weekday() >= 5 for d in days],
                    "is_holiday": [d in hol for d in days],
                    "holiday_name": [hol.get(d) for d in days],
                    "holiday_country": country,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    log = setup_logging("calendars")
    cal = build()
    write_parquet(cal, OUT)
    one = cal[cal["zone"] == "DE-LU"]
    log.info("REPORT %d rows, %d zones, %s -> %s", len(cal), cal["zone"].nunique(), START, END)
    log.info("REPORT DST change days: %s",
             {str(d): int(n) for d, n in zip(one.loc[one["is_dst_change"], "delivery_date"],
                                             one.loc[one["is_dst_change"], "n_quarter_hours"])})
    per_year = cal[cal["is_holiday"]].assign(year=lambda x: pd.to_datetime(x["delivery_date"]).dt.year)
    log.info("REPORT public holidays per zone in 2026: %s",
             per_year[per_year["year"] == 2026].groupby("zone").size().to_dict())


if __name__ == "__main__":
    main()
