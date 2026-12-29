# ruff: noqa: E501
"""Numeric promises in sentences that carry more than one figure, and targets for a single quarter.

``guidance.read_sentence`` takes a sentence only when it holds one measure and one value. Prepared remarks usually say
"revenue growth of 18% to 22% with an EBITDA margin of about 13%", so this module pairs each measure with the value
next to it and applies the same tests to the words around the pair. Outcomes are judged by ``guidance.delivery``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from ideation.claims import guidance as G
from ideation.claims import when as W
from ideation.claims.pages import flat


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(rf"(?i){p}")


METRICS: dict[str, tuple[re.Pattern[str], str]] = {
    **{k: G.METRICS[k] for k in ("ebitda_margin", "operating_margin", "volume_growth", "revenue_growth", "loan_growth", "credit_cost", "capex", "order_inflow", "debt", "revenue")},
    "ebitda": (_rx(r"\bebitda\b(?!\s*(?:margins?|growth|level|per\b|/))"), "amount"),
    "profit": (_rx(r"\b(?:pat|net profit|profit after tax)\b(?!\s*(?:margins?|growth))"), "amount"),
    "other": (_rx(r"\b(?:pat|profit|gross|net interest|ebit|contribution)\s+(?:margins?|growth)\b|\b(?:roce|roe|roa|nim|gnpa|cagr|market share|utili[sz]ation|tax|dividend|exports?|inflation|royalty|interest|yield|occupancy|ebitda growth|growth in (?:ebitda|pat|profits?)|order book)\b"), ""),
}  # fmt: skip
"""``other``: measures that are not read, named so that their figure is not given to a neighbour."""
AFTER, BEFORE = 60, 28
_NOT = _rx(
    r"\b(?:not|no|never|cannot|if|unless|assuming|may|might|could|would|hope|hopefully|perhaps|maybe|industry|market|sector|economy|gdp|peers?|competitors?|customers?|segment|vertical|division|"
    r"subsidiar\w+|joint venture|jv|standalone|basis points|bps|higher by|lower by|additional|incremental|cagr|cumulative|each|per|run[- ]?rate|exit(?:ing)?|earlier|previously|potential|peak|"
    r"steady state|capacity|at least one|spent|incurred|approved|capitali[sz]ed|out of|hospitals?|(?:food|\w+ing|\w+al|\w+ic|\w+ts|new|this|that|core) business|on the \w+ side)\b|n't\b|\$|\busd\b|dollar|\?"
)
_REVISED = _rx(r"\b(?:revis\w+|retired|upgrad\w+|downgrad\w+|previous(?:ly)?|initial(?:ly)?|earlier|original(?:ly)?|bump\w*|instead of|incurred|spent)\b")
_CLAUSE = re.compile(r"(?i);\s*|,?\s+(?:but|while|whereas|because|although|versus|vs\.?|compared (?:to|with)|as against)\s+|\.\s+|,\s+(?:and\s+)?(?:we|which|where|this|so)\s+")
_QTR = _rx(r"\bq(?P<q>[1-4])\s*(?:of\s*)?(?:fy|fiscal|financial year)?\s*'?(?P<y>(?:20)?\d\d)?\b(?!\s*(?:%|crore))")
_ANY_QTR = _rx(r"\bq[1-4]\b|\bquarters?\b|\bmonths?\b|\bnine[- ]month")


@dataclass(frozen=True, slots=True)
class Quarterly:
    """A target for one quarter: ``end`` is its last day."""

    end: date
    label: str


def _clause(s: str, a: int, b: int) -> tuple[int, int]:
    left, right = 0, len(s)
    for m in _CLAUSE.finditer(s):
        if m.end() <= a:
            left = m.end()
        elif m.start() >= b:
            right = m.start()
            break
    return left, right


def _metrics(s: str) -> list[tuple[str, int, int, str]]:
    got = [(n, m.start(), m.end(), kind) for n, (rx, kind) in METRICS.items() for m in rx.finditer(s)]
    return sorted(g for g in got if not any(o is not g and o[1] <= g[1] and g[2] <= o[2] and (o[2] - o[1]) > (g[2] - g[1]) for o in got))


def _values(s: str) -> list[tuple[int, int, float | None, float | None, str]]:
    out = []
    for rx, unit in ((G.PCT_VALUE, "pct"), (G.AMOUNT_VALUE, "amount")):
        found = G.values(s, unit)
        spans = [m.span() for m in rx.finditer(s)]
        if len(found) != len(spans):
            return []
        out += [(a, b, lo, hi, u) for (a, b), (_, lo, hi, u) in zip(spans, found, strict=True)]
    return sorted(out, key=lambda v: v[0])


def pairs(s: str) -> list[tuple[tuple[str, int, int, str], tuple[int, int, float | None, float | None, str]]]:
    """Each measure with the value next to it; a value near two measures goes to neither unless one is clearly nearer."""
    metrics, vals = _metrics(s), _values(s)
    options = []
    for mi, (name, a, b, kind) in enumerate(metrics):
        unit = {"pct": "%", "amount": "cr"}.get(kind)
        for vi, v in enumerate(vals):
            if unit and v[4] != unit:
                continue
            lo, hi = (b, v[0]) if v[0] >= b else (v[1], a)
            gap = hi - lo
            if gap < 0 or gap > (AFTER if v[0] >= b else BEFORE):
                continue
            if any(lo <= o[1] < hi for o in metrics if o[0] != name) or any(lo <= w[0] < hi for w in vals):
                continue
            options.append((gap, mi, vi, name))
    options.sort()
    used_m: set[int] = set()
    used_v: set[int] = set()
    out = []
    for _, mi, vi, _ in options:
        if mi in used_m or vi in used_v:
            continue
        used_m.add(mi)
        used_v.add(vi)
        if metrics[mi][0] != "other":
            out.append((metrics[mi], vals[vi]))
    return out


def _quarter(part: str, said: date) -> Quarterly | None:
    hits = list(_QTR.finditer(part))
    if len(hits) != 1:
        return None
    n = int(hits[0].group("q"))
    fy = int(hits[0].group("y")) % 100 + 2000 if hits[0].group("y") else G.current_fy(said)
    end = _end(n, fy)
    return Quarterly(end, f"Q{n} FY{fy % 100:02d}") if end >= said else None


def read(s: str, said: date) -> list[G.Guidance]:
    """Every figure the sentence promises for the whole company and one named period."""
    s = flat(s).replace("–", "-").replace("—", "-").replace("’", "'")
    if len(s) > 480 or not G._AHEAD.search(s) or G.disqualified_by_echo(s):
        return []
    if _REVISED.search(s) or len({w.last for w in W.find(s, said) if w.last > said}) > 1:
        return []  # the old figure beside the new one, or two target dates
    out = []
    for (name, a, b, _), (va, vb, low, high, unit) in pairs(s):
        lo, hi = _clause(s, min(a, va), max(b, vb))
        part = s[lo:hi]
        if not G._AHEAD.search(s[: max(b, vb)]) or not G._OWN.search(s) or _NOT.search(G._AGAINST.sub(" ", part)) or G._PAST.search(G._AGAINST.sub(" ", part)):
            continue
        if G._PART.search(part) or G._NOT_THE_YEAR.search(part) or not G._whole_company(s, a, name) or G._OF_WHAT.match(s[b:]):
            continue
        if G._BY.search(s[:va]) or G._A_CHANGE.search(s[vb:]) or (name in ("revenue", "debt", "capex") and G._wrong_kind(part, name)):
            continue
        top = high if high is not None else low
        if top is None or (unit == "%" and not 0 < top <= (15 if name == "credit_cost" else 100)):
            continue
        quarter = _quarter(part, said) or (_quarter(s, said) if not G.FY_REF.search(part) else None)
        if quarter is not None:
            out.append(G.Guidance(name, low, high, unit, quarter.label, quarter.end.year + (quarter.end.month > 3), 0))
            continue
        if _ANY_QTR.search(part):
            continue
        period = G.target_period(part, said) or G.target_period(s, said)
        if period is not None and period[1] is not None:
            out.append(G.Guidance(name, low, high, unit, *period))
    return out


def extract(sents: list[Any], said: date) -> list[tuple[G.Guidance, Any]]:
    """(record, sentence) for one call; two different values for one measure and period cancel each other."""
    out: dict[tuple, tuple[G.Guidance, Any] | None] = {}
    for sent in sents:
        one = G.read_sentence(sent.text, said)
        for g in [one] if one else read(sent.text, said):
            old = out.get(g.key, (g, sent))
            if old is not None and (old[0].low, old[0].high) != (g.low, g.high):
                out[g.key] = None
            else:
                out[g.key] = old
    return [v for v in out.values() if v is not None]


UNSURE_DEBT = "reported borrowings include leases and are before cash, which may not be the debt meant"
UNSURE_SIZE = "the figure is far from the company's own size, so it may be for one part of it"


def _comparable(g: G.Guidance, actual: float) -> str:
    """Why a figure that was looked up still says nothing about the promise; empty when it does."""
    if g.metric == "debt":
        return UNSURE_DEBT
    if g.unit == "cr" and g.metric != "capex" and not 0.5 * actual <= g.mid <= 3 * max(actual, 1):
        return UNSURE_SIZE
    return ""


def outcomes(found: list[G.Guidance], actuals: Any) -> list[G.Outcome]:
    """Each promise against reported results, with the reason when they cannot settle it."""
    out = []
    for o in _looked_up(found, actuals):
        why = _comparable(o.guidance, o.actual) if o.actual is not None else ""
        out.append(G.Outcome(o.guidance, G.NOT_COMPARABLE, reason=why) if why else o)
    return out


def _looked_up(found: list[G.Guidance], actuals: Any) -> list[G.Outcome]:
    """``guidance.delivery`` for whole years and halves; quarters and amounts of profit are looked up here."""
    get = actuals.get if isinstance(actuals, dict) else lambda k: getattr(actuals, k, None)
    out = []
    for g in found:
        if g.period[0] != "Q" and g.metric not in ("ebitda", "profit"):
            out += G.delivery([g], actuals)
            continue
        if g.metric in G._NO_FIGURE:
            out.append(G.Outcome(g, G.NOT_COMPARABLE, reason=G._NO_FIGURE[g.metric]))
            continue
        quarter = int(g.period[1]) if g.period[0] == "Q" else 0
        df = get("q" if quarter or g.half else "a")
        ends = [_end(quarter, g.fy)] if quarter else G._periods(g)
        if df is None or not len(df.index):
            out.append(G.Outcome(g, G.NOT_COMPARABLE, reason="no reported results supplied"))
        elif max(ends) > max(df.index):
            out.append(G.Outcome(g, G.NOT_DUE, reason="the period has not been reported"))
        else:
            column = {"ebitda": "ebitda", "profit": "np"}.get(g.metric)
            actual, why = (G._sum(df, ends, column), "the reported results do not have it") if column else G._actual(g, df, ends)
            out.append(G.Outcome(g, G.NOT_COMPARABLE, reason=why) if actual is None else G.Outcome(g, G.judge(g, actual), actual))
    return out


def last_day(g: G.Guidance) -> date:
    """The last day of the target period of a record with a fiscal year."""
    return _end(int(g.period[1]), g.fy) if g.period[0] == "Q" else max(G._periods(g))


def _end(quarter: int, fy: int) -> date:
    year, month = (fy, 3) if quarter == 4 else (fy - 1, 3 + 3 * quarter)
    return date(year, month, 31 if month in (3, 12) else 30)
