"""NSE cash equity market clock. ``now`` is always passed in; nothing here reads the clock.

Where the calendar or timetable is not known, the answer says so instead of guessing.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from ideation.agents.facts import jsonable

IST = ZoneInfo("Asia/Kolkata")

_ZERODHA = (  # secondary source for the closing auction timings
    "https://support.zerodha.com/category/trading-and-markets/trading-faqs/general/articles/closing-auction-session"
)
_OQUILIA = "https://www.oquilia.com/news/nse-trading-holidays-2027-list-muhurat-trading"
_DEVDISCOURSE = (
    "https://www.devdiscourse.com/article/business/"
    "4024516-nse-releases-trading-holidays-schedule-for-calendar-year-2027"
)
SOURCES = (_ZERODHA, _OQUILIA, _DEVDISCOURSE)


@dataclass(frozen=True)
class Timetable:
    pre_open: time
    open: time
    close: time  # end of continuous trading (stocks without F&O)
    auction_start: time  # closing auction, F&O stocks only
    auction_end: time
    post_start: time
    post_end: time


# source: _ZERODHA; effective 2026-12-07
CURRENT = Timetable(time(9, 0), time(9, 15), time(15, 30), time(15, 30), time(15, 45), time(15, 50), time(16, 0))
CURRENT_FROM = date(2026, 12, 7)
# source: _ZERODHA; effective 2026-08-03 to 2026-12-06. Pre-open, continuous and post-close are assumed unchanged.
EARLIER = Timetable(time(9, 0), time(9, 15), time(15, 30), time(15, 15), time(15, 35), time(15, 50), time(16, 0))
EARLIER_FROM = date(2026, 8, 3)

HOLIDAY_YEAR = 2027
# NSE circular NSE/CMTR/78111 dated 22 Dec 2026; sources: _OQUILIA, _DEVDISCOURSE; effective calendar year 2027
HOLIDAYS_2027 = {
    date(2027, 1, 26): "Republic Day",
    date(2027, 3, 10): "NSE holiday",
    date(2027, 3, 22): "NSE holiday",
    date(2027, 3, 26): "NSE holiday",
    date(2027, 4, 14): "NSE holiday",
    date(2027, 4, 15): "NSE holiday",
    date(2027, 4, 19): "NSE holiday",
    date(2027, 5, 17): "NSE holiday",
    date(2027, 6, 16): "NSE holiday",
    date(2027, 10, 29): "Diwali (a Muhurat session is held; its timing is not yet notified)",
}
CALENDAR_END = date(2027, 12, 31)
RUN_OUT = f"The trading calendar has run out: nothing is loaded after {CALENDAR_END}."
NO_TIMINGS = f"Session timings before {EARLIER_FROM} are not loaded."
ASSUMED_TIMES = (
    f"Only the closing auction times are sourced for {EARLIER_FROM} to {CURRENT_FROM - timedelta(days=1)}; "
    "the other times are assumed to match the later timetable."
)
NOT_LOADED = "Holiday calendar not loaded for this date; a weekday is treated as probably open."


class CalendarError(ValueError):
    """The calendar cannot say whether this date trades."""


@dataclass(frozen=True)
class MarketStatus:
    state: str  # open, pre_open, closing_auction, post_close, closed, holiday, weekend, unknown
    now: datetime
    next_open: datetime | None  # next start of continuous trading after now
    next_close: datetime | None  # next end of continuous trading after now
    reason: str
    calendar_loaded: bool  # False when any date behind this answer is only assumed to trade
    sources: list[str]

    def to_json(self) -> dict[str, Any]:
        return jsonable(asdict(self))


@dataclass(frozen=True)
class _Day:
    trades: bool
    known: bool  # False: assumed from the weekday alone
    closed_state: str = ""
    why: str = ""


def _day(d: date, sessions: Collection[date] | None) -> _Day:
    """Past sessions in the data beat the weekend rule (special sessions) wherever there is no holiday list."""
    if d > CALENDAR_END:
        raise CalendarError(RUN_OUT)
    covered = bool(sessions) and d.year != HOLIDAY_YEAR and min(sessions) <= d <= max(sessions)
    if covered and d in sessions:
        return _Day(True, True)
    if d.weekday() >= 5:
        return _Day(False, True, "weekend", f"{d:%A}: the market is closed.")
    if covered:
        return _Day(False, True, "holiday", "No session in the data for this weekday: NSE holiday.")
    if d.year == HOLIDAY_YEAR:
        name = HOLIDAYS_2027.get(d)
        return _Day(False, True, "holiday", f"{name}.") if name else _Day(True, True)
    if d.year < 2026:
        raise CalendarError(f"No calendar or session data for {d}.")
    return _Day(True, False)


def is_session(d: date, sessions: Collection[date] | None = None) -> bool:
    """Whether NSE trades on ``d``. For 2026 weekdays outside ``sessions`` True means probably."""
    return _day(d, sessions).trades


def next_session(after: date, sessions: Collection[date] | None = None) -> date:
    """First session strictly after ``after``."""
    d = after + timedelta(days=1)
    while not is_session(d, sessions):
        d += timedelta(days=1)
    return d


def _timetable(d: date) -> Timetable | None:
    if d >= CURRENT_FROM:
        return CURRENT
    return EARLIER if d >= EARLIER_FROM else None


def _next_at(now: datetime, field: str, sessions: Collection[date] | None) -> tuple[datetime | None, bool, str]:
    """Next ``open`` or ``close`` after ``now``, whether that day is known to trade, and why there is none."""
    d = now.date()
    try:
        while True:
            day, hours = _day(d, sessions), _timetable(d)
            if day.trades:
                if hours is None:  # a later day with timings would not be the next one
                    return None, False, NO_TIMINGS
                at = datetime.combine(d, getattr(hours, field), tzinfo=IST)
                if at > now:
                    return at, day.known, ""
            d += timedelta(days=1)
    except CalendarError as e:
        return None, False, str(e)


def _phase(t: time, h: Timetable) -> tuple[str, str]:
    """State and reason at time ``t`` on a trading day; intervals include their start and exclude their end."""
    if h.pre_open <= t < h.open:
        return "pre_open", "Pre-open session."
    if h.auction_start <= t < h.auction_end:
        if h is CURRENT:
            if t < time(15, 31):
                part = "waiting for order entry"
            elif t < time(15, 40):
                part = "order entry"
            else:
                part = "matching, no order entry"
            return "closing_auction", f"Closing auction, F&O stocks only ({part}); other stocks closed at 15:30."
        others = "other stocks trade until 15:30" if t < h.close else "other stocks closed at 15:30"
        return "closing_auction", f"Closing auction, F&O stocks only; {others}."
    if h.open <= t < h.close:
        return "open", "Continuous trading."
    if h.post_start <= t < h.post_end:
        return "post_close", "Post-close session."
    if t < h.pre_open:
        return "closed", "Before the pre-open session."
    if t < h.post_start:
        return "closed", "Between the closing auction and the post-close session."
    return "closed", "Trading has ended for the day."


def status(now: datetime, sessions: Collection[date] | None = None) -> MarketStatus:
    """What the market is doing at ``now`` (timezone-aware) and when it next opens and closes."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    now = now.astimezone(IST)
    try:
        day = _day(now.date(), sessions)
    except CalendarError as e:
        return MarketStatus("unknown", now, None, None, str(e), False, list(SOURCES))

    next_open, open_known, no_open = _next_at(now, "open", sessions)
    next_close, close_known, no_close = _next_at(now, "close", sessions)
    hours = _timetable(now.date())
    if not day.trades:
        state, reason = day.closed_state, day.why
    elif hours is None:
        state, reason = "unknown", NO_TIMINGS
    else:
        state, reason = _phase(now.time(), hours)

    loaded = day.known and (next_open is None or open_known) and (next_close is None or close_known)
    notes = [reason, ASSUMED_TIMES if hours is EARLIER else "", "" if loaded else NOT_LOADED, no_open, no_close]
    reason = " ".join(dict.fromkeys(n for n in notes if n))
    return MarketStatus(state, now, next_open, next_close, reason, loaded, list(SOURCES))
