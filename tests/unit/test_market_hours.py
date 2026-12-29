"""Every clock state and border minute, holidays beside weekends, and the ends of the calendar."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest
from typer.testing import CliRunner

from ideation.tools.market_hours import IST, CalendarError, is_session, next_session, status

pytestmark = pytest.mark.unit


def at(day: str, hm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hm}").replace(tzinfo=IST)


@pytest.mark.parametrize(
    ("hm", "state"),
    [
        ("08:59", "closed"),
        ("09:00", "pre_open"),
        ("09:14", "pre_open"),
        ("09:15", "open"),
        ("15:29", "open"),
        ("15:30", "closing_auction"),
        ("15:40", "closing_auction"),
        ("15:44", "closing_auction"),
        ("15:45", "closed"),
        ("15:49", "closed"),
        ("15:50", "post_close"),
        ("15:59", "post_close"),
        ("16:00", "closed"),
    ],
)
def test_borders_under_the_current_timetable(hm: str, state: str) -> None:
    assert status(at("2027-01-05", hm)).state == state


@pytest.mark.parametrize(
    ("hm", "state"),
    [("15:14", "open"), ("15:15", "closing_auction"), ("15:34", "closing_auction"), ("15:35", "closed")],
)
def test_earlier_auction_timetable(hm: str, state: str) -> None:
    assert status(at("2026-12-04", hm)).state == state


def test_timetable_changes_on_7_december_2026() -> None:
    assert status(at("2026-12-07", "15:15")).state == "open"


def test_next_open_and_close() -> None:
    s = status(at("2027-01-05", "08:00"))
    assert (s.next_open, s.next_close) == (at("2027-01-05", "09:15"), at("2027-01-05", "15:30"))
    s = status(at("2027-01-05", "09:15"))
    assert (s.next_open, s.next_close) == (at("2027-01-06", "09:15"), at("2027-01-05", "15:30"))
    s = status(at("2027-01-05", "15:30"))
    assert s.next_close == at("2027-01-06", "15:30")


def test_utc_input_is_converted_and_naive_refused() -> None:
    assert status(datetime(2027, 1, 5, 3, 45, tzinfo=UTC)).state == "open"
    with pytest.raises(ValueError, match="timezone"):
        status(datetime(2027, 1, 5, 10, 0))


def test_holidays_next_to_weekends() -> None:
    s = status(at("2027-03-26", "10:00"))  # Friday holiday
    assert (s.state, s.next_open) == ("holiday", at("2027-03-29", "09:15"))
    assert status(at("2027-03-27", "10:00")).state == "weekend"
    assert status(at("2027-04-13", "16:30")).next_open == at("2027-04-16", "09:15")  # 14, 15 April shut
    assert status(at("2027-04-16", "16:30")).next_open == at("2027-04-20", "09:15")  # weekend then 19 April
    assert "Republic Day" in status(at("2027-01-26", "10:00")).reason
    diwali = status(at("2027-10-29", "18:00"))
    assert diwali.state == "holiday"
    assert "Muhurat" in diwali.reason


def test_2026_without_session_data_is_only_probable() -> None:
    s = status(at("2026-12-29", "10:00"))
    assert (s.state, s.calendar_loaded) == ("open", False)
    assert "not loaded" in s.reason
    assert status(at("2027-01-05", "10:00")).calendar_loaded
    # 2027 is loaded, but the next open seen from 2026 may still be assumed
    assert status(at("2026-12-31", "16:30")).next_open == at("2027-01-01", "09:15")


def test_past_2026_dates_are_checked_against_sessions() -> None:
    sessions = [date(2026, 1, 30), date(2026, 2, 1), date(2026, 2, 2), date(2026, 2, 4)]
    assert is_session(date(2026, 2, 1), sessions)  # special Sunday session
    assert not is_session(date(2026, 2, 3), sessions)
    assert status(at("2026-02-03", "10:00"), sessions).state == "holiday"
    assert is_session(date(2026, 2, 5), sessions)  # after the data ends: probably open
    assert next_session(date(2026, 2, 2), sessions) == date(2026, 2, 4)


@pytest.mark.parametrize("day", ["2026-07-28", "2026-07-31"])
def test_timings_before_august_2026_are_unknown(day: str) -> None:
    s = status(at(day, "10:00"))
    assert (s.state, s.next_open, s.next_close) == ("unknown", None, None)
    assert s.reason.count("timings before 2026-08-03") == 1
    assert "run out" not in s.reason


def test_assumed_earlier_times_are_labelled() -> None:
    assert "assumed" in status(at("2026-12-04", "15:50")).reason
    assert "assumed" not in status(at("2026-12-07", "15:50")).reason


def test_calendar_runs_out() -> None:
    last = status(at("2027-12-31", "10:00"))
    assert (last.state, last.next_open, last.next_close) == ("open", None, at("2027-12-31", "15:30"))
    assert "run out" in last.reason
    for day in ("2028-01-01", "2028-01-03"):
        s = status(at(day, "10:00"))
        assert (s.state, s.next_open, s.next_close) == ("unknown", None, None)
        assert "run out" in s.reason
    with pytest.raises(CalendarError):
        is_session(date(2028, 1, 3))
    with pytest.raises(CalendarError):
        next_session(date(2027, 12, 31))


def test_status_serialises_and_cli_runs() -> None:
    from ideation.cli import app

    res = CliRunner().invoke(app, ["market-status", "--at", "2027-01-05T10:00", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["state"] == "open"
