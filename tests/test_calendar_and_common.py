import logging
from datetime import date
from types import SimpleNamespace

import pytest

from eu_power_desk import calendars, common
from eu_power_desk.common import berlin_ts, redact


@pytest.mark.parametrize(
    "day, quarter_hours",
    [
        (date(2025, 10, 26), 100),  # clocks back: 25 h
        (date(2026, 3, 29), 92),  # clocks forward: 23 h
        (date(2026, 10, 25), 100),
        (date(2027, 3, 28), 92),
        (date(2026, 6, 1), 96),
    ],
)
def test_delivery_day_length(day, quarter_hours):
    assert calendars.day_hours(day) * 4 == quarter_hours


def test_berlin_ts_is_utc():
    assert berlin_ts(date(2026, 1, 15), 13).hour == 12  # CET = UTC+1
    assert berlin_ts(date(2026, 7, 15), 13).hour == 11  # CEST = UTC+2


def test_calendar_table():
    cal = calendars.build(date(2026, 1, 1), date(2026, 12, 31))
    assert len(cal) == 365 * 10
    assert cal.groupby("zone")["n_quarter_hours"].sum().eq(365 * 96).all()  # 92 + 100 cancel out
    assert cal.loc[cal["delivery_date"] == date(2026, 12, 25), "is_holiday"].all()
    se_sundays = cal[(cal["weekday"] == 6) & cal["zone"].isin(["SE3", "SE4"])]
    assert se_sundays["is_holiday"].mean() < 0.1  # Sundays must not count as Swedish holidays


def test_redact_hides_token():
    text = redact("https://web-api.tp.entsoe.eu/api?securityToken=abc-123&documentType=A44")
    assert "abc-123" not in text and "documentType=A44" in text


def test_redact_hides_telegram_tokens():
    fake = "123456789:AAH" + "x" * 32  # shape of a bot token, not a real one
    url = redact(f"ConnectError for https://api.telegram.org/bot{fake}/sendMessage")
    assert fake not in url and "/bot***/sendMessage" in url
    bare = redact(f"token {fake} rejected")
    assert fake not in bare and "rejected" in bare
    assert redact("2026-12-14 10:15:30 price 12:34") == "2026-12-14 10:15:30 price 12:34"  # times are not tokens


def test_free_gb_measures_the_nearest_existing_folder(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(common.shutil, "disk_usage", lambda p: seen.append(p) or SimpleNamespace(free=12.5e9))
    assert common.free_gb(tmp_path / "not" / "yet" / "there") == 12.5
    assert seen == [tmp_path]


def test_logging_keeps_request_urls_with_tokens_out(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA", tmp_path)
    logger = common.setup_logging("test_quiet_http")
    try:
        assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING  # its INFO lines carry full URLs
        assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING
    finally:
        for h in logger.handlers:
            h.close()
        logger.handlers.clear()
