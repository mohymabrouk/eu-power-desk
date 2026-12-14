"""Compare every ENTSO-E day-ahead price series with Energy-Charts, zone by zone and year by year.

Used to decide which ENTSO-E series is the SDAC price, and to catch parsing errors.
Reads data/entsoe/da_price_all.parquet and data/prices/energy_charts_da.parquet.

Run: uv run python -m eu_power_desk.crosscheck
"""

from __future__ import annotations

import pandas as pd

from .common import DATA, setup_logging

TOL = 0.01  # EUR/MWh


def compare() -> pd.DataFrame:
    ent = pd.read_parquet(DATA / "entsoe" / "da_price_all.parquet")
    ec = pd.read_parquet(DATA / "prices" / "energy_charts_da.parquet")
    ec = ec[["zone", "event_ts", "resolution_min", "price_eur_mwh"]].rename(
        columns={"price_eur_mwh": "ec_price", "resolution_min": "ec_res"}
    )
    m = ent.merge(ec, on=["zone", "event_ts"], how="left")
    m["year"] = pd.to_datetime(m["delivery_date"]).dt.year
    m["same_res"] = m["resolution_min"] == m["ec_res"]
    m["diff"] = (m["price_eur_mwh"] - m["ec_price"]).abs()
    keys = ["zone", "classification_seq", "resolution_min", "contract_type", "year"]
    out = m.groupby(keys).agg(
        rows=("event_ts", "size"),
        ec_rows=("ec_price", "count"),
        same_res=("same_res", "mean"),
        match=("diff", lambda s: float((s <= TOL).mean()) if s.notna().any() else float("nan")),
        max_diff=("diff", "max"),
    )
    return out.reset_index()


def main() -> None:
    log = setup_logging("crosscheck")
    out = compare()
    pd.set_option("display.width", 200)
    log.info("REPORT ENTSO-E series vs Energy-Charts (match = share of rows within %.2f EUR/MWh):\n%s",
             TOL, out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
