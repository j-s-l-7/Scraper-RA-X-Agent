# ruff: noqa: E501, SIM905
"""Management's numeric guidance as records, and what later happened to it.

Precision first: a sentence yields a record only when it holds exactly one known metric, exactly one value and one
target period, is about the whole company, says what will happen (not what did) and carries no condition or negation.
Anything else is skipped. Amounts are Rs crore; percentages are percent numbers; years are April to March.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import pandas as pd

from ideation.agents.facts import Quote, is_missing

NEW, RAISED, CUT, MAINTAINED = "new", "raised", "cut", "maintained"
MET, BEAT, MISSED, NOT_DUE, NOT_COMPARABLE = "met", "beat", "missed", "not yet due", "not comparable"


@dataclass(frozen=True, slots=True)
class Guidance:
    metric: str
    low: float | None
    high: float | None
    unit: str
    """'%' or 'cr' or 'n' (count) or a physical unit."""
    period: str
    """'FY27', 'H2 FY27' or 'medium term'."""
    fy: int | None = None
    half: int = 0
    direction: str = NEW
    quote: Quote | None = field(default=None, compare=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.metric, self.unit, self.period

    @property
    def mid(self) -> float:
        ends = [v for v in (self.low, self.high) if v is not None]
        return sum(ends) / len(ends)


@dataclass(frozen=True, slots=True)
class Outcome:
    guidance: Guidance
    outcome: str
    actual: float | None = None
    reason: str = ""


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?i){pattern}")


# ── the metric ───────────────────────────────────────────────────────────────────────────────────────────────
_GROW = r"(?:growth|grow(?:ing)?)"
METRICS: dict[str, tuple[re.Pattern[str], str]] = {
    # name: (pattern, kind of value: 'pct', 'amount', 'count', 'amount_or_pct')
    "ebitda_margin": (_rx(r"\bebitda\s+margins?\b"), "pct"),
    "operating_margin": (_rx(r"\b(?:operating|ebit)\s+margins?\b"), "pct"),
    "volume_growth": (_rx(rf"\bvolume\s+{_GROW}\b|\b{_GROW}\s+in\s+(?:sales\s+)?volumes?\b|\bsales\s+volume\s+{_GROW}\b"), "pct"),
    "revenue_growth": (
        _rx(rf"\b(?:revenues?|top[- ]?line|sales)\s+{_GROW}(?:\s+guidance)?\b|\b{_GROW}\s+in\s+(?:revenues?|top[- ]?line|sales)\b|"
            r"\b(?:revenues?|top[- ]?line)\s+to\s+grow\b|\bgrow\s+(?:our\s+)?(?:revenues?|top[- ]?line)\b"),
        "pct",
    ),
    "loan_growth": (_rx(rf"\b(?:loan(?:\s+book)?|aum|advances|credit)\s+{_GROW}\b|\b{_GROW}\s+in\s+(?:loans|aum|advances|loan book)\b|\bgrow\s+(?:our\s+)?(?:loan book|aum|advances)\b|\b(?:loan book|aum|advances)\s+to\s+grow\b"), "pct"),
    "credit_cost": (_rx(r"\bcredit\s+costs?\b"), "pct"),
    "tax_rate": (_rx(r"\b(?:effective\s+)?tax\s+rate\b"), "pct"),
    "capex": (_rx(r"\b(?:capex|capital\s+expenditure)\b"), "amount"),
    "order_inflow": (_rx(r"\border\s+(?:inflows?|intake)\b"), "amount_or_pct"),
    "debt": (_rx(r"\b(?:net\s+|gross\s+|total\s+|peak\s+|long[- ]term\s+)?debt\b(?![- ]?(?:to|equity|free|service|ebitda|market|fund))"), "amount"),
    "revenue": (_rx(r"\b(?:revenues?|top[- ]?line|turnover)\b"), "amount"),
    "store_additions": (_rx(r"\b(?:add|adding|open|opening)\b[^.]{0,30}?\b(?:stores|branches|outlets|restaurants)\b"), "count"),
    "capacity_additions": (_rx(r"\b(?:add|adding)\b[^.]{0,40}?\b(?:mw|gw|mtpa|million tonnes(?: per annum)?|beds|rooms|keys)\b"), "capacity"),
}  # fmt: skip

_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_PCT = r"(?:%|percent\b|per cent\b)"
_DASH = r"\s*(?:-|to|and|~)\s*"
PCT_VALUE = _rx(
    rf"(?<![\d.,])(?:(?P<lo>{_NUM})\s*(?:{_PCT})?{_DASH})?(?P<hi>{_NUM})\s*(?P<plus>\+)?\s*{_PCT}(?P<after>\s*(?:\+|plus\b|and above\b|or more\b|kind of plus\b))?"
)
_CCY = r"(?:inr|rs\.?|₹|rupees?)\s*"
_SCALE = {"lakh crore": 100000.0, "crore": 1.0, "crores": 1.0, "cr": 1.0, "billion": 100.0, "million": 0.1}
_SCALE_RX = r"(?P<scale>lakh\s+crores?|crores?|cr\b|billion|million)"
AMOUNT_VALUE = _rx(
    rf"(?<![\d.,$])(?:{_CCY})?(?:(?P<lo>{_NUM})\s*(?:{_SCALE_RX.replace('scale', 'scale0')}\s*)?{_DASH}(?:{_CCY})?)?(?P<hi>{_NUM})\s*(?P<plus>\+)?\s*{_SCALE_RX}(?P<after>\s*(?:\+|plus\b|and above\b|or more\b))?"
)
COUNT_VALUE = _rx(r"(?<![\d.,])(?:(?P<lo>\d{1,4})\s*(?:-|to|and)\s*)?(?P<hi>\d{1,4})(?P<plus>\+)?\s+(?:(?:new|more|additional|net)\s+){0,3}(?:stores|branches|outlets|restaurants)")  # fmt: skip
CAPACITY_VALUE = _rx(
    rf"(?<![\d.,])(?:(?P<lo>{_NUM})\s*(?:-|to)\s*)?(?P<hi>{_NUM})\s*(?P<plus>\+)?\s*(?P<phys>mw|gw|mtpa|million tonnes(?: per annum)?|beds|rooms|keys)\b"
)
_FLOOR = _rx(
    r"\b(?:at least|minimum(?: of)?|north of|upwards? of|in excess of|more than|over|above|higher than)\b[^0-9%]{0,25}$"
)
_CEILING = _rx(
    r"\b(?:up ?to|below|under|less than|not (?:more|higher) than|maximum(?: of)?|within|lower than|south of)\b[^0-9%]{0,12}$"
)


def _number(s: str) -> float:
    return float(s.replace(",", ""))


def _bounds(s: str, m: re.Match[str], lo: float | None, hi: float) -> tuple[float | None, float | None]:
    before = s[max(0, m.start() - 40) : m.start()]
    if lo is not None:
        if re.search(r"(?i)\bfrom\s+$", before):
            return hi, hi  # "raised from X to Y": the guidance is Y
        return (lo, hi) if lo <= hi else (None, None)
    groups = m.groupdict()
    if groups.get("plus") or groups.get("after") or _FLOOR.search(before):
        return hi, None
    if _CEILING.search(before):
        return None, hi
    return hi, hi


def values(s: str, kind: str) -> list[tuple[int, float | None, float | None, str]]:
    """Every value of one kind in a sentence as (offset, low, high, unit)."""
    out: list[tuple[int, float | None, float | None, str]] = []
    if kind in ("pct", "amount_or_pct"):
        for m in PCT_VALUE.finditer(s):
            lo, hi = m.group("lo"), _number(m.group("hi"))
            low, high = _bounds(s, m, _number(lo) if lo else None, hi)
            out.append((m.start(), low, high, "%"))
    if kind in ("amount", "amount_or_pct"):
        for m in AMOUNT_VALUE.finditer(s):
            scale = _SCALE[re.sub(r"\s+", " ", m.group("scale").lower()).replace("lakh crores", "lakh crore")]
            first = m.group("scale0")
            lo = m.group("lo")
            if first and re.sub(r"\s+", " ", first.lower()).rstrip("s") != m.group("scale").lower().rstrip("s"):
                return []  # "900 million to 1 billion" and the like: not worth guessing
            low, high = _bounds(s, m, _number(lo) * scale if lo else None, _number(m.group("hi")) * scale)
            out.append((m.start(), low, high, "cr"))
    if kind == "count":
        for m in COUNT_VALUE.finditer(s):
            low, high = _bounds(s, m, _number(m.group("lo")) if m.group("lo") else None, _number(m.group("hi")))
            out.append((m.start(), low, high, "n"))
    if kind == "capacity":
        for m in CAPACITY_VALUE.finditer(s):
            low, high = _bounds(s, m, _number(m.group("lo")) if m.group("lo") else None, _number(m.group("hi")))
            out.append((m.start(), low, high, m.group("phys").lower().replace(" per annum", "")))
    return out


# ── the target period ────────────────────────────────────────────────────────────────────────────────────────
_FY = r"(?:fy|fiscal(?:\s+year)?|financial\s+year|\byear(?=\s*'\d))\s*'?\s*(?:(?:20)?\d\d\s*-\s*'?\s*)?(?P<y>(?:20)?\d\d)\b"
_SPAN = _rx(
    r"\b(?:from|starting|since|till|until)\s+(?:the\s+)?(?:(?:end|beginning)\s+of\s+)?(?:fy|fiscal)"
    r"|\bfy\s*'?\s*(?:20)?\d\d\s*(?:and|&|to|or|,)\s*(?:fy\s*)?'?\s*(?:20)?\d\d\b"
)
_OWN = _rx(r"\b(?:we|our|us|company|guidance)\b")
_AGAINST = _rx(r"\b(?:compared (?:to|with)|over|versus|vs\.?) (?:the )?(?:previous|last) (?:year|fiscal)\b")
_BY = _rx(r"\bby\s+(?:(?:another|about|around|approximately|roughly|nearly|at least)\s+)*(?:(?:inr|rs\.?|₹)\s*)?$")
_A_CHANGE = _rx(r"^\s*(?:of\s+)?(?:improvement|expansion|increase|reduction|decline|decrease|jump|growth in margin)")
_SHORT_RANGE = _rx(r"(?<![\w.,%])(?:20\d\d\s*-\s*|'\d\d\s*-\s*')(?P<y>\d\d)\b(?!\s*(?:%|crores?))")
FY_REF = _rx(rf"\b(?:(?P<half>h[12]|(?:first|second)\s+half\s+(?:of\s+)?(?:the\s+)?))?\s*{_FY}")
_THIS = _rx(r"\b(?:this|the current|current) (?:fiscal(?: year)?|financial year|year|fy)\b|\bfor the (?:full )?year\b|\bfull[- ]year\b(?! of)")  # fmt: skip
_NEXT = _rx(r"\b(?:next|coming) (?:fiscal(?: year)?|financial year|year)\b(?!s)")
_SECOND_HALF = _rx(r"\b(?:h2|second half)\b")
_MEDIUM = _rx(
    r"\b(?:medium[- ]term|long[- ]term(?! debt)|(?:next|over the next|coming) (?:\d|two|three|four|five)(?:\s*(?:-|to)\s*(?:\d|three|four|five))? years)\b"
)
_STANDING = _rx(
    r"\b(?:maintain(?:s|ing)?|reiterat\w+|retain(?:s|ing)?|reaffirm\w*|stick(?:ing)? (?:to|with)|stand(?:s)? by|revis\w+|rais\w+|upgrad\w+)\b[^.]{0,60}\bguidance\b|\bguidance\b[^.]{0,60}\b(?:remains|stays|is maintained|maintained|unchanged|intact)\b"
)
# a rate reached at year end, or a programme finished by a year: neither is that year's figure
_NOT_THE_YEAR = _rx(r"\brun[- ]?rate\b|\bexit(?:ing)?\b|\bcomplet\w+\b[^.]{0,30}\bby\b")
_QUARTER = _rx(r"\bq[1-4]\b|\bquarter\b|\bmonths?\b")


def current_fy(d: date) -> int:
    return d.year + (d.month >= 4)


def target_period(s: str, doc_date: date) -> tuple[str, int | None, int] | None:
    """(label, fiscal year, half) of the one period the sentence is about, or None."""
    s = s.replace("’", "'").replace("‘", "'")
    now = current_fy(doc_date)
    if _SPAN.search(s):
        return None
    years = {(int(m.group("y")) % 100 + 2000, m.group("half") or "") for m in FY_REF.finditer(s)}
    if not years:
        years = {(int(m.group("y")) + 2000, "") for m in _SHORT_RANGE.finditer(s)}
    # a year written out settles what "this year" or "next year" meant
    relative = [False, False] if years else [bool(_THIS.search(s)), bool(_NEXT.search(s))]
    medium = bool(_MEDIUM.search(s)) and not years  # "long-term growth" beside a named year is description
    if not years and not any(relative) and not medium and doc_date.month not in (4, 5, 6) and _STANDING.search(s):
        relative = [True, False]  # guidance "maintained" or "raised" with no year named is this year's
    if len(years) + sum(relative) + medium != 1:
        return None
    if medium:
        return "medium term", None, 0
    half = 0
    if years:
        fy, word = next(iter(years))
        half = (1 if word.lower() in ("h1",) or word.lower().startswith("first") else 2) if word else 0
    else:
        if relative[1] and doc_date.month in (4, 5, 6):
            return None  # on a fourth-quarter call "next year" may be the one that has just begun
        fy = now + relative[1]
    if not half and _SECOND_HALF.search(s) and not _THIS.search(s):
        half = 2
    if fy < now or fy > now + 8:
        return None
    label = f"FY{fy % 100:02d}"
    return (f"H{half} {label}" if half else label), fy, half


# ── what disqualifies a sentence ─────────────────────────────────────────────────────────────────────────────
_AHEAD = _rx(
    r"\b(?:expect(?:s|ing)?|guidance|guiding|guide|target(?:s|ing|ed)?|aim(?:s|ing)?|will|shall|should|plan(?:s|ning|ned)?|"
    r"going to|looking (?:at|to)|confident|anticipat\w+|on track|outlook|we see|envisag\w+)\b"
)
_PAST = _rx(
    r"\b(?:was|were|had|grew|stood|achieved|delivered|reported|recorded|registered|posted|came in|has been|have been|last (?:year|fiscal|quarter)|"
    r"previous (?:year|fiscal)|as (?:on|at)|so far|till date|already|have (?:done|incurred|spent|made|invested)|exceeded|surpassed|started)\b"
)
_HEDGE = _rx(
    r"\b(?:not|no|never|cannot|if|unless|assuming|assume|may|might|could|would|hope|hopefully|difficult|challeng\w+|"
    r"industry|market|sector|economy|country|gdp|peers?|competitors?|segment|vertical|division|subsidiar\w+|joint venture|"
    r"business|portfolio|category|geograph\w+|domestic|export|international|overseas|india business|(?-i:US)\b|europe|standalone|"
    r"basis points|bps|higher by|lower by|additional|incremental|cagr|"
    r"quarter on quarter|sequential\w*|earlier|previously|used to|cumulative|each|per)\b|n't\b|\$|usd|dollar"
)
# words allowed right before a metric; any other word there names a part of the company ("gold loan growth")
_WHOLE = frozenset(
    "least upto around a an the our we us in of for on at to and or with is be are as its company company's consolidated overall total "
    "full year annual expect expects expecting target targeting aim aiming guide guiding guidance achieve achieving "
    "deliver delivering maintain maintaining see seeing have having will shall should looking plan planning "
    "around about approximately strong healthy robust double digit single mid high low overall, year, that this "
    "planned estimated current fiscal blended reported maintain, keep keeping clock clocking posting post sustain "
    "sustaining continue minimum maximum average next coming h1 h2 also so fy term medium long targeted incremental "
    "operating guided maintain similar roughly".split()
)


def _whole_company(s: str, at: int, metric: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z'0-9]*", s[:at].lower())
    if not words:
        return True
    last = words[-1]
    return last in _WHOLE or bool(re.fullmatch(r"fy\d*", last)) or metric in ("store_additions", "capacity_additions")


_PART = _rx(
    r"\b(?:alone|in the new|for the new|add(?:s|ing)? to (?:the|our)|these \d|apart from|excluding (?!one-time)|other than|except|put together|front|brands?|contracts?|joint ventures?|"
    r"gbp|eur|pounds?|euros?|out of (?:these|those|the) orders|itself|crores of orders)\b|[£€]"
)
# "revenue from <something>", "growth in <something>": anything but a period, a range or an amount names a part
_OF_WHAT = _rx(
    r"^(?:\s+(?!from\b|in\b|for\b)[a-z]+){0,2}?\s+(?:from|in|for)\s+(?!fy|'?\d|fiscal|financial|this|next|the (?:current|next|coming|full|"
    r"range|financial|fiscal|year|medium)|that\s+\d|a range|range|inr|rs|₹|excess|medium|constant|around|about|between|terms)\w"
)
_WHOLE_REVENUE = _rx(
    r"\b(?:(?:our|consolidated|overall|total|company'?s?|full[- ]year)\s+(?:\w+\s+){0,2}?(?:revenues?|top[- ]?line|turnover)"
    r"|(?:revenues?|top[- ]?line|turnover)\s+(?:guidance|target|outlook)"
    r"|(?:target\w*|guid\w+|expect(?:ing)?)\s+(?:(?!crore|it\b|inr|rs)\w+\s+){0,3}?(?:revenues?|top[- ]?line|turnover)"
    r"|target\w*\s+[^.]{0,45}?\b(?:top[- ]?line|turnover)|as a whole)\b"
)
_ONE_PIECE = _rx(
    r"\b(?:add(?:s|ing)?|units?|venture|capacit(?:y|ies)|pipeline|help\w*|contribut\w+|generate|gold loan)\b"
)
_REMAINDER = _rx(r"\b(?:another|remaining|balance|yet to)\b")
_PAY_DOWN = _rx(
    r"\b(?:reduc\w+|repay\w*|pa(?:y|id) (?:down|off)|bring(?:ing)? down)\b(?![^.]{0,40}?\b(?:to|at|below|under)\s+(?:about\s+|around\s+)?(?:inr|rs|₹|\d))"
)
_OTHER_FIGURE = _rx(r"\b(?:margins?|ebitda|pat|profits?)\b")


def disqualified_by_echo(s: str) -> bool:
    """Someone repeating the company's words back to it."""
    return bool(re.search(r"(?i)\byou(?:'ve| have| had| are| were)\b", s))


def disqualified(s: str) -> bool:
    """Not a forward statement by the company about itself: past, conditional, negated, or about someone else."""
    plain = _AGAINST.sub(" ", s)
    if disqualified_by_echo(s):
        return True
    return bool(
        _PART.search(s)
        or "?" in s
        or not _AHEAD.search(s)
        or not _OWN.search(s)
        or _HEDGE.search(plain)
        or _PAST.search(plain)
    )


def _wrong_kind(s: str, name: str) -> bool:
    """Words showing that the figure is not the whole company's level for the year."""
    if name == "revenue":
        return not _WHOLE_REVENUE.search(s) or bool(_ONE_PIECE.search(s))
    if name == "debt":
        return bool(_PAY_DOWN.search(s) or _ONE_PIECE.search(s))
    if name == "capex":
        return bool(_REMAINDER.search(s))
    return name == "store_additions" and "gold loan" in s.lower()


def read_sentence(s: str, doc_date: date) -> Guidance | None:
    """The record a sentence supports, or None. ``quote`` is left for the caller."""
    s = s.replace("–", "-").replace("—", "-").replace("’", "'")
    if disqualified(s):
        return None
    found = [(name, m, kind) for name, (rx, kind) in METRICS.items() for m in rx.finditer(s)]
    # "revenue growth" also contains "revenue": the longer metric wins
    found = [
        f for f in found
        if not any(o is not f and o[1].start() <= f[1].start() and f[1].end() <= o[1].end() and o[0] != f[0] for o in found)
    ]  # fmt: skip
    if len({f[0] for f in found}) != 1:
        return None
    name, match, kind = found[0]
    if _NOT_THE_YEAR.search(s):
        return None
    if _wrong_kind(s, name):
        return None
    if not _whole_company(s, match.start(), name):
        return None
    if name != "store_additions" and _OF_WHAT.match(s[match.end() :]):
        return None
    every = values(s, "amount_or_pct") if kind in ("pct", "amount", "amount_or_pct") else values(s, kind)
    if len(every) != 1:
        return None
    at, low, high, unit = every[0]
    if name not in ("ebitda_margin", "capex") and _OTHER_FIGURE.search(
        s[min(match.end(), at) : max(match.start(), at)]
    ):
        return None  # the figure belongs to the other thing named between them
    growth = name.endswith("growth") or name == "order_inflow"
    if (
        not growth
        and (_BY.search(s[:at]) or re.search(r"(?i)\b(?:revenue|debt|turnover) (?:increase|growth|reduction)", s))
    ) or _A_CHANGE.search(re.sub(rf"^.{{{at}}}[^A-Za-z]*(?:%|percent|per cent|crores?)?", "", s)):
        return None
    wanted = {"pct": ("%",), "amount": ("cr",), "amount_or_pct": ("%", "cr")}.get(kind)
    if (wanted and unit not in wanted) or (low is None and high is None) or _QUARTER.search(s):
        return None
    top = high if high is not None else low
    if unit == "%" and not (0 < top <= (15 if name == "credit_cost" else 45 if name == "tax_rate" else 100)):
        return None
    period = target_period(s, doc_date)
    if period is None:
        return None
    return Guidance(name, low, high, unit, period[0], period[1], period[2])


def extract(sents: list[Any], doc_date: date, make_quote: Any) -> list[Guidance]:
    """Records from management sentences; two different values for one metric and period cancel each other."""
    out: dict[tuple[str, str, str], Guidance | None] = {}
    for sent in sents:
        g = read_sentence(sent.text, doc_date)
        if g is None:
            continue
        if g.key in out:
            old = out[g.key]
            if old is not None and (old.low, old.high) != (g.low, g.high):
                out[g.key] = None
            continue
        out[g.key] = replace(g, quote=make_quote(sent, f"guidance_{g.metric}"))
    return [g for g in out.values() if g is not None]


def compare(current: list[Guidance], previous: list[Guidance]) -> list[Guidance]:
    """Set each record's direction against the same metric, unit and period one call earlier ('new' if not there)."""
    before = {g.key: g for g in previous}
    out = []
    for g in current:
        old = before.get(g.key)
        if old is None:
            direction = NEW
        else:
            step = g.mid - old.mid
            direction = MAINTAINED if abs(step) <= 1e-9 + 0.005 * abs(old.mid) else RAISED if step > 0 else CUT
        out.append(replace(g, direction=direction))
    return out


# ── delivery ─────────────────────────────────────────────────────────────────────────────────────────────────
_LOWER_IS_BETTER = ("debt",)
_NO_FIGURE = {
    "operating_margin": "the reported results give EBITDA margin, which may not be the margin meant",
    "volume_growth": "volumes are not in the reported results",
    "order_inflow": "order inflow is not in the reported results",
    "loan_growth": "the loan book is not in the reported results",
    "credit_cost": "credit cost is not in the reported results",
    "tax_rate": "the tax rate is not in the reported results",
    "store_additions": "store counts are not in the reported results",
    "capacity_additions": "capacity is not in the reported results",
}


def _value(df: pd.DataFrame, end: date, column: str) -> float | None:
    if column not in df.columns or end not in df.index:
        return None
    v = df.loc[end, column]
    return None if is_missing(v) else float(v)


def _periods(g: Guidance) -> list[date]:
    if g.half == 2:
        return [date(g.fy - 1, 12, 31), date(g.fy, 3, 31)]
    if g.half == 1:
        return [date(g.fy - 1, 6, 30), date(g.fy - 1, 9, 30)]
    return [date(g.fy, 3, 31)]


def _sum(df: pd.DataFrame, ends: list[date], column: str) -> float | None:
    vals = [_value(df, e, column) for e in ends]
    return None if any(v is None for v in vals) else sum(vals)


def _actual(g: Guidance, df: pd.DataFrame, ends: list[date]) -> tuple[float | None, str]:
    missing = "the reported results do not have it"
    if g.metric == "revenue":
        return _sum(df, ends, "rev"), missing
    if g.metric == "revenue_growth":
        now = _sum(df, ends, "rev")
        base = _sum(df, [e.replace(year=e.year - 1) for e in ends], "rev")
        return (None, "no base-year revenue") if now is None or not base or base <= 0 else (100 * (now / base - 1), "")
    if g.metric == "ebitda_margin":
        rev, ebitda = _sum(df, ends, "rev"), _sum(df, ends, "ebitda")
        if rev and ebitda is not None and rev > 0:
            return 100 * ebitda / rev, ""
        return (_value(df, ends[0], "opm") if len(ends) == 1 else None), missing
    if g.metric == "capex":
        return _sum(df, ends, "capex"), missing
    return _value(df, ends[-1], "debt"), missing


def judge(g: Guidance, actual: float) -> str:
    """Within the range (with a small tolerance) is met. For debt, lower is better; capex off plan is a miss."""
    tol = 0.5 if g.unit == "%" else 0.02 * abs(g.mid)
    low = None if g.low is None else g.low - tol
    high = None if g.high is None else g.high + tol
    above = high is not None and actual > high
    below = low is not None and actual < low
    if not above and not below:
        return MET
    if g.metric == "capex":
        return MISSED
    if g.metric in _LOWER_IS_BETTER:
        return BEAT if below else MISSED
    return BEAT if above else MISSED


def delivery(guidance: list[Guidance], actuals: Any) -> list[Outcome]:
    """Past guidance against reported results. ``actuals`` holds DataFrames ``a`` (annual) and ``q`` (quarterly),
    indexed by period-end date, as attributes or mapping keys."""
    get = actuals.get if isinstance(actuals, dict) else lambda k: getattr(actuals, k, None)
    a, q = get("a"), get("q")
    out = []
    for g in guidance:
        if g.fy is None:
            out.append(Outcome(g, NOT_COMPARABLE, reason="no fixed target year"))
            continue
        if g.metric in _NO_FIGURE:
            out.append(Outcome(g, NOT_COMPARABLE, reason=_NO_FIGURE[g.metric]))
            continue
        df, ends = (q, _periods(g)) if g.half else (a, _periods(g))
        if df is None or not len(df.index):
            out.append(Outcome(g, NOT_COMPARABLE, reason="no reported results supplied"))
        elif max(ends) > max(df.index):
            out.append(Outcome(g, NOT_DUE, reason="the period has not been reported"))
        else:
            actual, why = _actual(g, df, ends)
            if actual is None:
                out.append(Outcome(g, NOT_COMPARABLE, reason=why))
            else:
                out.append(Outcome(g, judge(g, actual), actual))
    return out
