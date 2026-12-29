"""The typed contract shared by every agent, the memo writer, the weekly pack and the API.

One rule holds everything together: **text never contains a typed number**. A sentence names a stored fact
(``"Trades at {valuation.pe}"``) and the renderer inserts the value, so a wrong sign, a wrong company or an invented
figure cannot be written. Agents, templates and the LLM all use the same path (``Dossier.render``).

* ``Fact``    one value with its unit, date and source.
* ``Gap``     a value that is absent, with the reason. Missing data is stated, never guessed.
* ``Quote``   verbatim text from a filing, with document, page and hash.
* ``Check``   one pass/fail judgement, worded with facts.
* ``Section`` one agent's output for one company (or the market).
* ``Dossier`` all sections for one company.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Literal

Status = Literal["good", "neutral", "bad", "unknown"]
STATUSES: tuple[str, ...] = ("good", "neutral", "bad", "unknown")
KEY = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)+")
PLACEHOLDER = re.compile(r"\{(?:([A-Z0-9&_\-]+):)?([a-z0-9_]+(?:\.[a-z0-9_]+)+)\}")
"""``{valuation.pe}`` or, in a memo about several companies, ``{TCS:valuation.pe}``."""


DOC_KINDS = {
    "concall_transcript": "earnings call",
    "concall_ppt": "investor presentation",
    "annual_report": "annual report",
    "credit_rating": "rating rationale",
}


class UnknownFactError(KeyError):
    """A template names a fact that does not exist."""


# ── formatting ──────────────────────────────────────────────────────────────────────────────────────────────────
def group_indian(x: float, decimals: int = 0) -> str:
    """12345678.9 -> '1,23,45,679' (lakh/crore grouping)."""
    s = f"{abs(x):.{decimals}f}"
    whole, _, frac = s.partition(".")
    head, tail = whole[:-3], whole[-3:]
    while len(head) > 2:
        tail, head = f"{head[-2:]},{tail}", head[:-2]
    out = f"{head},{tail}" if head else tail
    neg = "-" if x < 0 and float(s) != 0 else ""
    return neg + out + (f".{frac}" if frac else "")


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float):
        return not math.isfinite(v)
    try:
        return bool(v != v)  # NaT / pandas NA-likes
    except (TypeError, ValueError):
        return False


def _signed(x: float, d: int) -> str:
    s = f"{x:+,.{d}f}"
    return s[1:] if float(s.replace(",", "")) == 0 else s


_NUM = {
    "x": lambda v: f"{v:,.1f}x",
    "%": lambda v: f"{v:,.1f}%",
    "%+": lambda v: f"{_signed(v, 1)}%",
    "pp+": lambda v: f"{_signed(v, 1)} pp",
    "bp+": lambda v: f"{_signed(v, 0)} bp",
    "cr": lambda v: f"Rs {group_indian(v)} cr" if abs(v) >= 100 else f"Rs {v:,.1f} cr",
    "inr": lambda v: f"Rs {group_indian(v, 2)}",
    "inr0": lambda v: f"Rs {group_indian(v)}",
    "days": lambda v: f"{v:,.0f} day{'' if round(v) == 1 else 's'}",
    "days1": lambda v: f"{v:,.1f} days",
    "n": lambda v: group_indian(v),
    "n+": lambda v: ("+" if v > 0 else "") + group_indian(v),
    "score": lambda v: f"{v:.0f}",
    "ratio": lambda v: f"{v:,.2f}",
    "ratio+": lambda v: _signed(v, 2),
    "ratio3": lambda v: f"{v:.3f}",
}
TEXT_UNITS = ("text", "date", "")
UNITS: tuple[str, ...] = (*_NUM, *TEXT_UNITS)


def fmt(value: Any, unit: str = "") -> str:
    """Display form of a value. Percentages are percent numbers (12.3 -> '12.3%'), money is in the unit named."""
    if is_missing(value):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        return f"{value.day} {value:%b %Y}"
    if unit in _NUM:
        return _NUM[unit](float(value))
    return str(value)


# ── the records ─────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, slots=True)
class Fact:
    key: str
    label: str
    value: Any
    unit: str = ""
    as_of: date | None = None
    source: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not KEY.fullmatch(self.key):
            raise ValueError(f"bad fact key {self.key!r}: use section.name in lower case")
        if self.unit not in UNITS:
            raise ValueError(f"unknown unit {self.unit!r} for {self.key}")

    def text(self) -> str:
        return fmt(self.value, self.unit)


@dataclass(frozen=True, slots=True)
class Gap:
    key: str
    label: str
    reason: str


@dataclass(frozen=True, slots=True)
class Quote:
    """Verbatim words from a filing. ``text`` must occur on ``page`` of the document (checked by the extractor)."""

    topic: str
    text: str
    doc_type: str
    period: str
    page: int
    doc_date: date | None = None
    path: str = ""
    sha: str = ""
    speaker: str = ""

    def cite(self) -> str:
        return f"{DOC_KINDS.get(self.doc_type, self.doc_type)}, {self.period}, p.{self.page}"


@dataclass(frozen=True, slots=True)
class Check:
    """One judgement. ``text`` is a template; ``weight`` 1 (minor) to 3 (major) orders the thesis and the bear case."""

    key: str
    label: str
    status: Status
    text: str = ""
    weight: int = 1

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status!r} for {self.key}")


@dataclass(slots=True)
class Table:
    name: str
    title: str
    columns: list[str]
    rows: list[list[Any]]
    units: list[str] = field(default_factory=list)
    as_of: date | None = None
    source: str = ""
    note: str = ""

    def cells(self) -> list[list[str]]:
        u = self.units or [""] * len(self.columns)
        return [[fmt(v, u[i]) for i, v in enumerate(r)] for r in self.rows]


@dataclass(slots=True)
class Section:
    name: str
    title: str
    facts: list[Fact] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    """Templates; rendered through ``Dossier.render``."""
    quotes: list[Quote] = field(default_factory=list)

    def add(self, key: str, label: str, value: Any, unit: str = "", as_of: date | None = None, source: str = "",
            note: str = "", reason: str = "") -> Fact | None:  # fmt: skip
        """Store a value as a Fact, or as a Gap with the reason when it is missing. ``key`` may omit the section."""
        k = key if "." in key else f"{self.name}.{key}"
        if is_missing(value):
            self.gaps.append(Gap(k, label, reason or "not available in the data"))
            return None
        if hasattr(value, "item"):
            value = value.item()
        f = Fact(k, label, value, unit, as_of, source, note)
        self.facts.append(f)
        return f

    def _has(self, template: str, dossier: Dossier | None) -> bool:
        for m in PLACEHOLDER.finditer(template):
            symbol, key = m.groups()
            if symbol:
                continue  # another company's fact is checked when the text is rendered
            if key.partition(".")[0] == self.name:
                found = any(f.key == key for f in self.facts)
            elif dossier is None:
                raise ValueError(f"{key} belongs to another section than {self.name}: pass the dossier")
            else:
                found = dossier.get(key) is not None
            if not found:
                return False
        return True

    def say(self, template: str, dossier: Dossier | None = None) -> bool:
        """Add a sentence, or drop it (returns False) when a fact it names is missing. A sentence that uses facts of
        other sections needs ``dossier``."""
        if not self._has(template, dossier):
            return False
        self.lines.append(template)
        return True

    def check(self, key: str, label: str, status: Status, text: str = "", weight: int = 1,
              dossier: Dossier | None = None) -> None:  # fmt: skip
        """Add a judgement. Its text is left out when a fact it names is missing."""
        if text and not self._has(text, dossier):
            text = ""
        self.checks.append(Check(f"{self.name}.{key}", label, status, text, weight))

    def get(self, key: str) -> Any:
        k = key if "." in key else f"{self.name}.{key}"
        return next((f.value for f in self.facts if f.key == k), None)


@dataclass(slots=True)
class Dossier:
    company_id: int
    symbol: str
    name: str
    as_of: date
    sections: dict[str, Section] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def put(self, s: Section) -> None:
        dup = {f.key for f in s.facts} & {f.key for o in self.sections.values() if o.name != s.name for f in o.facts}
        if dup:
            raise ValueError(f"{self.symbol}: duplicate fact keys {sorted(dup)[:5]}")
        self.sections[s.name] = s

    def facts(self) -> Iterator[Fact]:
        for s in self.sections.values():
            yield from s.facts

    def fact(self, key: str) -> Fact:
        for f in self.facts():
            if f.key == key:
                return f
        raise UnknownFactError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.fact(key).value
        except UnknownFactError:
            return default

    def checks(self, status: str | None = None) -> list[Check]:
        out = [c for s in self.sections.values() for c in s.checks if status is None or c.status == status]
        return sorted(out, key=lambda c: -c.weight)

    def gaps(self) -> list[Gap]:
        return [g for s in self.sections.values() for g in s.gaps]

    def quotes(self) -> list[Quote]:
        return [q for s in self.sections.values() for q in s.quotes]

    def render(self, template: str, others: Iterable[Dossier] = ()) -> str:
        """Fill the placeholders. A fact that does not exist raises :class:`UnknownFactError`."""
        return render(template, self, others)

    def to_json(self) -> dict[str, Any]:
        return jsonable(asdict(self))


def render(template: str, main: Dossier | None, others: Iterable[Dossier] = ()) -> str:
    by_symbol = {d.symbol: d for d in others}
    if main is not None:
        by_symbol.setdefault(main.symbol, main)

    def sub(m: re.Match[str]) -> str:
        sym, key = m.group(1), m.group(2)
        d = by_symbol.get(sym) if sym else main
        if d is None:
            raise UnknownFactError(m.group(0))
        return d.fact(key).text()

    return PLACEHOLDER.sub(sub, template)


def jsonable(x: Any) -> Any:
    """Plain JSON types; NaN and infinities become null."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, (datetime, date)):
        return None if is_missing(x) else x.isoformat()
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x if isinstance(x, (str, int, float, bool)) or x is None else str(x)
