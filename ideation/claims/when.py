# ruff: noqa: E501
"""Dates people say aloud ("by Q3", "end of next year", "in 12 to 18 months") as a first and last possible day.

A phrase that can mean two things ("this year": April to March, or January to December) gets the wider span, so that a
promise is never called late because of how its date was read.
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date

MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}  # noqa: SIM905
_MONTH = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "twelve": 12, "fifteen": 15, "eighteen": 18, "couple of": 2, "few": 6}  # fmt: skip
_N = r"\d{1,2}|" + "|".join(sorted(_WORDS, key=len, reverse=True))
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": 4}
_FISCAL = r"(?:FY|fiscal(?:\s+year)?|financial\s+year)"
_YY = r"(?:20\d\d|\d\d)(?:\s?[-/]\s?'?(?:20)?\d\d)?(?!\d|,\d|\.\d|\s*(?:%|crores?|per\s?cent))"
_REL = r"(?:this|the\s+current|current|next|the\s+next|coming)\s+(?:financial\s+|fiscal\s+|calendar\s+)?(?:year|fiscal)\b(?!\s+(?:or|to)\s+(?:two|three))"
_OF = r"(?:\s*,?\s*(?:of|in)?\s*(?:the\s+)?)"


@dataclass(frozen=True, slots=True)
class When:
    first: date
    last: date
    label: str
    start: int = 0
    end: int = 0


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(p, re.IGNORECASE)


_PART = _rx(
    rf"\b(?:(?P<q>Q\s?[1-4]|(?:first|second|third|fourth|last)\s+quarter)|(?P<h>H\s?[12]|(?:first|second)\s+half))(?:\b|(?=FY))"
    rf"(?:{_OF}\[?(?:(?P<cal>CY|calendar(?:\s+year)?)\s*'?\s*(?P<cy>{_YY})|{_FISCAL}?\s*'?\s*(?P<fy>{_YY})|(?P<rel>{_REL}))\]?)?"
)
_YEAR = _rx(rf"\b(?:(?P<cal>CY|calendar(?:\s+year)?)|{_FISCAL})\s*'?\s*(?P<y>{_YY})")
_RELYEAR = _rx(rf"\b(?P<rel>{_REL})|\b(?:end\s+of|by)\s+(?:the\s+)?(?P<end>year(?:[- ]end)?)\b|\b(?P<ye>year[- ]end)\b")
_PLAIN = _rx(r"\b(?:by|in|for|before|during|until|of|end|around)\s+(?:the\s+)?(?:year\s+)?(?P<y>20[2-4]\d)(?:\s?[-/]\s?(?P<z>(?:20)?\d\d))?\b(?!\s*(?:crores?|%|MW|tons?))")
_MON = re.compile(
    rf"\b(?P<m>{_MONTH})\b(?:\.|\s+end)?(?:\s*(?:of|,)?\s*(?:(?P<y>20\d\d)|['’`]\s?(?P<yy>\d\d)|(?P<d>\d\d?)(?:st|nd|rd|th)?\b(?:,?\s*(?P<dy>20\d\d))?|(?P<rel>(?i:this|next)\s+(?:(?i:financial|calendar|fiscal)\s+)?(?i:year))))?"
)
_RELQ = _rx(r"\b(?P<w>this|the\s+current|current|ongoing|next|coming|the\s+next|the\s+coming|following)\s+(?P<u>quarter|month|half)\b")
_SPAN = _rx(
    rf"\b(?:(?:in|within|over|during)\s+(?:the\s+)?(?:about\s+|around\s+|another\s+)?(?:next\s+|coming\s+)?|(?:next|coming|another)\s+)(?:a\s+)?(?:(?P<a>{_N})\s*(?:-|to|or)\s*)?(?P<b>{_N})\s+(?P<u>weeks?|months?|quarters?|years?)\b(?!\s+(?:ago|back|old))"
    rf"|\b(?:(?P<a2>{_N})\s*(?:-|to|or)\s*)?(?P<b2>{_N})\s+(?P<u2>weeks?|months?|quarters?|years?)\s+(?:from\s+(?:now|today)|time\b)"
)
_JOIN = _rx(r"^\s*(?:,|/|-|to|or|and|or\s+early|and\s+early|or\s+maximum\s+by|by|end|of|early|latest|the|\]|\[|\(|\)|\s)*\s*$")


def month_end(y: int, m: int) -> date:
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return date(y, m, monthrange(y, m)[1])


def add_months(d: date, n: int) -> date:
    return month_end(d.year, d.month + n)


def fiscal_year(d: date) -> int:
    return d.year + (d.month >= 4)


def quarter_end(d: date) -> date:
    return month_end(d.year, (d.month - 1) // 3 * 3 + 3)


def _yy(text: str) -> int:
    """'2026-27' -> 2027, '28' -> 2028: the year a fiscal year ends in."""
    return int(re.split(r"[-/]", text)[-1].strip(" '")) % 100 + 2000


def _rel_shift(rel: str) -> int:
    return int(bool(re.search(r"next|coming", rel, re.IGNORECASE)))


def _month_no(name: str) -> int:
    return MONTHS[name[:3].lower()]


def _part(m: re.Match[str], now: date) -> tuple[date, date] | None:
    q, h = m.group("q"), m.group("h")
    word = (q or h).lower()
    n = int(word[-1]) if word[-1].isdigit() else _ORDINAL[word.split()[0]]
    size = 3 if q else 6
    if m.group("cy"):
        y = _yy(m.group("cy"))
        return date(y, size * (n - 1) + 1, 1), month_end(y, size * n)
    if m.group("rel") and "calendar" in m.group("rel").lower():
        y = now.year + _rel_shift(m.group("rel"))
        return date(y, size * (n - 1) + 1, 1), month_end(y, size * n)
    if m.group("fy"):
        fy = _yy(m.group("fy"))
    else:
        fy = fiscal_year(now) + (_rel_shift(m.group("rel")) if m.group("rel") else 0)
        if m.group("rel") and _rel_shift(m.group("rel")) and now.month in (4, 5, 6):
            return None  # just after the year end "next year" may be the one that has begun
        if not m.group("rel") and month_end(fy - 1, 3 + size * n) < now:
            fy += 1
    last = month_end(fy - 1, 3 + size * n)
    return add_months(last, -size) + (date(2001, 1, 2) - date(2001, 1, 1)), last


def _relative_year(text: str, now: date) -> tuple[date, date]:
    ahead = _rel_shift(text)
    fiscal, calendar = date(fiscal_year(now) + ahead, 3, 31), date(now.year + ahead, 12, 31)
    if re.search(r"fiscal|financial", text, re.IGNORECASE):
        return (date(fiscal.year - 1, 4, 1) if ahead else now), fiscal
    if "calendar" in text.lower():
        return (date(calendar.year, 1, 1) if ahead else now), calendar
    first = min(date(fiscal.year - 1, 4, 1), date(calendar.year, 1, 1)) if ahead and now.month not in (4, 5, 6) else now
    return first, max(fiscal, calendar)


def _month(m: re.Match[str], now: date, s: str) -> tuple[date, date] | None:
    mon = _month_no(m.group("m"))
    before = s[max(0, m.start() - 22) : m.start()].lower()
    named = m.group("y") or m.group("dy") or (m.group("yy") and "20" + m.group("yy"))
    day = m.group("d")
    if m.group("m") == "May" and not (named or re.search(r"(?:by|in|of|end|before|during|or|to|around|-)\s*(?:the\s+)?$", before)):
        return None
    if not named and day and now.year % 100 <= int(day) <= now.year % 100 + 8:
        named = f"20{day}"  # "by July 26": the year, as people say it on these calls
    if named:
        y = int(named)
    elif m.group("rel"):
        y = now.year + _rel_shift(m.group("rel"))
        if _rel_shift(m.group("rel")) and now.month > 3 and mon <= 3:
            return None
    else:
        y = now.year + (month_end(now.year, mon) < now)
    return date(y, mon, 1), month_end(y, mon)


def _count(text: str | None) -> int:
    return 0 if not text else int(text) if text.isdigit() else _WORDS[re.sub(r"\s+", " ", text.lower())]


def _span(m: re.Match[str], now: date) -> tuple[date, date]:
    n, unit = _count(m.group("b") or m.group("b2")), (m.group("u") or m.group("u2")).lower().rstrip("s")
    months = {"week": 1, "month": n, "quarter": 3 * n + 1, "year": 12 * n}[unit]
    return now, add_months(now, months + 1)


def find(s: str, now: date) -> list[When]:
    """Every date in a sentence said on ``now``, in order; adjoining ones ("Q3 or Q4", "FY28, FY29") become one."""
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    got: list[When] = []

    def take(m: re.Match[str], span: tuple[date, date] | None) -> None:
        if span and not any(m.start() < w.end and w.start < m.end() for w in got):
            got.append(When(span[0], span[1], re.sub(r"\s+", " ", m.group(0)).strip(" ,"), m.start(), m.end()))

    for m in _PART.finditer(s):
        take(m, _part(m, now))
    for m in _YEAR.finditer(s):
        y = _yy(m.group("y"))
        take(m, (date(y, 1, 1), date(y, 12, 31)) if m.group("cal") else (date(y - 1, 4, 1), date(y, 3, 31)))
    for m in _MON.finditer(s):
        take(m, _month(m, now, s))
    for m in _RELQ.finditer(s):
        ahead = "next" in m.group("w").lower() or "coming" in m.group("w").lower() or "following" in m.group("w").lower()
        unit = m.group("u").lower()
        end = {"quarter": add_months(quarter_end(now), 3 * ahead), "month": add_months(now, 1 + ahead),
               "half": add_months(quarter_end(now), 3 + 6 * ahead)}[unit]  # fmt: skip
        take(m, (now, end))
    for m in _SPAN.finditer(s):
        take(m, _span(m, now))
    for m in _RELYEAR.finditer(s):
        take(m, _relative_year(m.group(0), now))
    for m in _PLAIN.finditer(s):
        y = int(m.group("y"))
        take(m, (date(y, 1, 1), date(y, 12, 31)) if not m.group("z") else (date(y, 4, 1), date(_yy(m.group("z")), 3, 31)))
    got.sort(key=lambda w: w.start)
    out: list[When] = []
    for w in got:
        if out and _JOIN.match(s[out[-1].end : w.start]):
            p = out[-1]
            label = re.sub(r"\s+", " ", s[p.start : w.end])
            out[-1] = When(min(p.first, w.first), max(p.last, w.last), label, p.start, w.end)
        else:
            out.append(w)
    return out
