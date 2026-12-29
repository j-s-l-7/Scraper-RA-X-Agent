# ruff: noqa: E501
"""Management's record of keeping its promises, over about three years of calls: the reading of one document, and the
facts, sentences, tables and the one judgement written into the ``filings`` section.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date
from statistics import median
from typing import Any

from ideation.agents.facts import Gap, Quote, Section, Table, fmt, is_missing
from ideation.claims import figures as F
from ideation.claims import guidance as G
from ideation.claims import presentation, storyline
from ideation.claims import promises as P
from ideation.claims import topics as T
from ideation.claims.pages import Pages, body_lines, flat, sentences
from ideation.claims.speakers import split_turns

VERSION = "record-16"
"""Bump when a rule in promises.py, figures.py, when.py or storyline.py changes: it is part of the cache key."""
CALLS, DECKS = 12, 12
MONTHS = 40
MIN_RESOLVED = 4
"""Fewer known results than this say nothing about a management."""
GOOD, BAD = 0.7, 0.5
RECENT = 4
MIN_SIDE = 3
SHOWN = 30
KEPT, MISSED, DELAYED = "kept", "missed", "delayed"
CHECK = "promises_kept"
_RESULT = {P.DELIVERED: KEPT, P.LATE: DELAYED, P.DELAYED: DELAYED, G.MET: KEPT, G.BEAT: KEPT, G.MISSED: MISSED}
_UNSCORED = ("capex", "tax_rate")
"""A tax rate is a forecast, not a promise. Spending less than planned may be thrift or delay, so it is shown and not judged."""

Check = Callable[[str, str, int, str], dict[str, Any] | None]


# ── one document ─────────────────────────────────────────────────────────────────────────────────────────────
def _verified(items: Iterable[Any], check: Check) -> list[dict[str, Any]]:
    out = []
    for x in items:
        q = check("promise", x.text, x.page, x.speaker)
        if q:
            out.append({**P.pack(x), "page": q["page"]})
    return out


def read_call(pages: Pages, said: date, label: str, check: Check) -> dict[str, Any]:
    turns = split_turns(pages)
    sents = T.management_sentences(turns)
    kind = T.sector_kind("\n".join(t.text for t in turns), label)
    common = P.common_words(s.text for s in sents)
    guidance = []
    for g, s in F.extract(sents, said):
        q = check(f"guidance_{g.metric}", s.text, s.page, s.speaker)
        if q:
            guidance.append({**asdict(g), "quote": q})
    return {
        "n": len(sents),
        "kind": kind,
        "rates": T.mention_rates(sents, kind),
        "guidance": guidance,
        "promises": _verified(P.read_promises(sents, said, common), check),
        "events": _verified(P.read_events(sents, said, common), check),
        "words": P.vocabulary(sents),
        "heard": P.every_word(t for _, t in pages),
        "subjects": storyline.subjects(sents, common, {t.speaker for t in turns}),
    }


def read_deck(pages: Pages, said: date, check: Check) -> dict[str, Any]:
    """A presentation is read for what it says was finished; its plans are rows of tables more often than sentences."""
    sents = [
        T.Sentence(s, n, "", False)
        for n, lines in body_lines(pages)
        for block in presentation.bullets(lines)
        for s in sentences(flat(block))
        if 6 <= len(s.split()) <= 60 and sum(c.isdigit() for c in s) / len(s) < 0.18
    ]
    return {"n": 0, "heard": P.every_word(t for _, t in pages), "events": _verified((e for e in P.read_events(sents, said) if e.kind == "done"), check)}


def source(doc: Any, data: dict[str, Any], period: str) -> P.Source:
    return P.Source(
        doc.doc_date,
        period,
        doc.doc_type,
        data["n"],
        [P.unpack(P.Promise, x) for x in data.get("promises", ())],
        [P.unpack(P.Event, x) for x in data["events"]],
        data.get("words", {}),
        doc,
        frozenset(data.get("heard", ())),
    )


def announcements(rows: Any, as_of: date) -> list[P.Source]:
    """Exchange headlines that report something done. They have no page, so they are cited by date."""
    if rows is None or not len(rows):
        return []
    out = []
    for r in rows.to_dict("records") if hasattr(rows, "to_dict") else rows:
        title, day = r.get("title"), r.get("period_label")
        if is_missing(title) or is_missing(day):
            continue
        try:
            said = date.fromisoformat(str(day)[:10])
        except ValueError:
            continue
        event = P.headline(str(title), said) if said <= as_of else None
        if event:
            out.append(P.Source(said, fmt(said), "announcement", 0, events=[event]))
    return out


# ── the figures ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Figure:
    """One numeric promise: said first on ``said``, then perhaps changed."""

    first: G.Guidance
    period: str
    said: date
    latest: G.Guidance
    latest_period: str
    steps: list[str] = field(default_factory=list)
    outcome: G.Outcome | None = None


def _span(g: G.Guidance) -> str:
    unit = {"%": "%", "cr": " cr", "n": ""}.get(g.unit, f" {g.unit}")
    lo, hi = g.low, g.high
    if lo is None or hi is None:
        return f"{'at least' if hi is None else 'up to'} {fmt(lo if hi is None else hi, 'ratio').removesuffix('.00')}{unit}"
    parts = [fmt(v, "ratio").removesuffix(".00") for v in dict.fromkeys((lo, hi))]
    return f"{' to '.join(parts)}{unit}"


def figures(calls: list[tuple[date, str, list[G.Guidance]]], actuals: Any) -> list[Figure]:
    """``calls``: (date, period, its guidance), any order."""
    out: dict[tuple, Figure] = {}
    for said, period, found in sorted(calls, key=lambda c: c[0]):
        for g in found:
            f = out.get(g.key)
            if f is None:
                out[g.key] = Figure(g, period, said, g, period)
                continue
            step = G.compare([g], [f.latest])[0]
            if step.direction != G.MAINTAINED:
                f.steps.append(f"{step.direction} to {_span(g)} ({period})")
            f.latest, f.latest_period = step, period
    if actuals is not None:
        for f, o in zip(out.values(), F.outcomes([f.first for f in out.values()], actuals), strict=True):
            f.outcome = o
    return list(out.values())


# ── the section ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Item:
    """One promise with a known result, whichever kind it is."""

    topic: str
    result: str
    due: date


def _due(g: G.Guidance) -> date:
    return F.last_day(g)


def items(figs: list[Figure], trails: list[P.Trail]) -> list[Item]:
    """What is counted. An amount and its growth rate for one period are one promise; the one said first counts."""
    seen: set[tuple[str, str]] = set()
    out = []
    for f in sorted(figs, key=lambda f: f.said):
        key = (f.first.metric.removesuffix("_growth"), f.first.period)
        if f.outcome and f.outcome.outcome in _RESULT and f.first.metric not in _UNSCORED and key not in seen:
            seen.add(key)
            out.append(Item("figures", _RESULT[f.outcome.outcome], _due(f.first)))
    return out + [Item(t.promise.topic, _RESULT[t.status], t.promise.last) for t in trails if t.status in _RESULT]


def write(s: Section, figs: list[Figure], trails: list[P.Trail], calls: list[tuple[date, str]], direction: dict[tuple, str]) -> None:
    """``calls``: (date, period) of the transcripts read, newest first. ``direction``: of each figure on the latest call."""
    day = calls[0][0]
    s.add("promise_calls", "Earnings calls read for promises", len(calls), "n", day)
    s.add("promise_since", "Oldest of them", calls[-1][1], "text", calls[-1][0])
    if figs:
        s.tables.append(_figure_table(figs, direction, day))
    else:
        s.gaps.append(Gap("filings.guidance", "Numeric guidance", "no unambiguous numeric guidance found in the calls read"))
    if trails:
        s.tables.append(_trail_table(trails, day))
    known = items(figs, trails)
    n = Counter(x.result for x in known)
    status = Counter(t.status for t in trails)
    s.add("promises_made", "Distinct dated promises and numeric targets found", len(figs) + len(trails), "n", day)
    s.add("promises_resolved", "Promises whose result is known", len(known), "n", day)
    s.add("promises_kept", "Kept", n[KEPT], "n", day)
    s.add("promises_missed", "Figures missed", n[MISSED], "n", day)
    s.add("promises_delayed", "Delayed, or done after the date given", n[DELAYED], "n", day)
    s.add("promises_silent", "Past their date with no later mention", status[P.SILENT], "n", day)
    s.add("promises_open", "Mentioned later without saying whether it was done", status[P.MENTIONED], "n", day)
    if status[P.SILENT]:
        s.say("{filings.promises_silent} dated promises passed their date without a later mention in the filings read, which is not the same as broken.")
    _judge(s, known, n, day)
    _trend(s, known, calls, day)
    _miss_size(s, figs, day)
    if len({x.topic for x in known}) and len(known) >= MIN_RESOLVED:
        s.tables.append(_topic_table(known, day))


def _judge(s: Section, known: list[Item], n: Counter[str], day: date) -> None:
    label = "Record of keeping promises"
    if len(known) < MIN_RESOLVED:
        s.gaps.append(Gap("filings.promise_record", label, "too few promises with a known result to judge"))
        s.check(CHECK, label, "unknown", weight=3)
        if known:
            s.say("Promises with a known result: {filings.promises_kept} kept, {filings.promises_missed} missed and {filings.promises_delayed} delayed, too few to judge management by.")
        return
    share = n[KEPT] / len(known)
    s.add("promises_share", "Share of them kept", 100 * share, "%", day, note="companies report what they finished more readily than what they did not")
    status = "good" if share >= GOOD else "bad" if share <= BAD else "neutral"
    text = "Of {filings.promises_resolved} promises whose result is known, {filings.promises_kept} were kept, {filings.promises_missed} missed and {filings.promises_delayed} delayed."
    s.check(CHECK, label, status, text, 3)


def _trend(s: Section, known: list[Item], calls: list[tuple[date, str]], day: date) -> None:
    """Promises that fell due during the last four calls against those due before."""
    if len(calls) <= RECENT:
        return
    since = calls[RECENT][0]
    sides = [[x for x in known if (x.due > since) == late] for late in (True, False)]
    if min(map(len, sides)) < MIN_SIDE:
        return
    now, before = (100 * sum(x.result == KEPT for x in side) / len(side) for side in sides)
    s.add("promises_share_recent", "Share kept, due during the last four calls", now, "%", day)
    s.add("promises_share_before", "Share kept, due before that", before, "%", since)
    s.say("Of promises due during the last four calls {filings.promises_share_recent} were kept, against {filings.promises_share_before} of the earlier ones.")


def _miss_size(s: Section, figs: list[Figure], day: date) -> None:
    """The middle one of the missed percentage targets, and how far it fell short."""
    missed = []
    for f in figs:
        g, o = f.first, f.outcome
        if o and o.outcome == G.MISSED and g.unit == "%" and g.metric not in _UNSCORED:
            goal = g.low if g.low is not None else g.high
            missed.append((abs(o.actual - goal), goal, o.actual, g))
    if not missed:
        return
    missed.sort(key=lambda m: m[0])
    size = median(m[0] for m in missed)
    _, goal, actual, g = missed[(len(missed) - 1) // 2]
    s.add("miss_size", "Typical gap of a missed percentage target", size, "pp+", day)
    s.add("miss_metric", "Example of a miss", f"{g.metric.replace('_', ' ')} in {g.period}", "text", day)
    s.add("miss_goal", "Promised", goal, "%", day)
    s.add("miss_actual", "Reported", actual, "%", day)
    s.say("A typical miss: {filings.miss_metric} was promised at {filings.miss_goal} and came in at {filings.miss_actual}.")


def _topic_table(known: list[Item], day: date) -> Table:
    by: dict[str, Counter[str]] = defaultdict(Counter)
    for x in known:
        by[x.topic][x.result] += 1
    rows = [[k, c[KEPT], c[MISSED], c[DELAYED]] for k, c in sorted(by.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))]
    return Table("promise_topics", "Promises with a known result, by subject", ["Subject", "Kept", "Missed", "Delayed"], rows, ["", "n", "n", "n"], day, "company filings")


def _figure_table(figs: list[Figure], direction: dict[tuple, str], day: date) -> Table:
    rows = []
    for f in sorted(figs, key=lambda f: (f.latest.metric, f.latest.unit, f.latest.period)):
        g, o, q = f.latest, f.outcome, f.first.quote
        first = f"{_span(f.first)} ({f.period})"
        rows.append(
            [g.metric.replace("_", " "), g.low, g.high, g.unit, g.period, f.latest_period, direction.get(g.key, "not repeated"), first,
             "; ".join(f.steps), o.outcome if o else "not checked", o.actual if o else None, o.reason if o else "",
             q.text if q else "", q.cite() if q else ""]
        )  # fmt: skip
    return Table(
        "guidance",
        "Management guidance and delivery",
        ["Metric", "Low", "High", "Unit", "Target", "Said on call", "Direction", "First said", "Changes", "Outcome", "Actual", "Why not", "First said in these words", "Where"],
        rows,
        ["", "ratio", "ratio", "", "", "", "", "", "", "", "ratio", "", "", ""],
        day,
        "earnings call transcripts",
        "the outcome compares what was first said with what was reported; capital spending and tax rates are shown and not counted",
    )  # fmt: skip


_ORDER = (P.DELAYED, P.LATE, P.DELIVERED, P.UNTIMED, P.NOT_DUE, P.SILENT, P.MENTIONED, P.NO_CALL, P.UNCLEAR)


def about(p: P.Promise) -> str:
    """The words that single the thing out."""
    return ", ".join((*p.thing.names, *p.thing.parts, *p.thing.amounts, *p.thing.nouns)) or p.topic


def cite(src: P.Source, page: int, speaker: str = "") -> str:
    if src.doc_type == "announcement":
        return f"exchange announcement, {src.period}"
    return ", ".join(x for x in (speaker, Quote("", "", src.doc_type, src.period, page).cite()) if x)


def _trail_table(trails: list[P.Trail], day: date) -> Table:
    rows = []
    for t in sorted(trails, key=lambda t: (_ORDER.index(t.status), -t.source.said.toordinal()))[:SHOWN]:
        p = t.promise
        moves = "; ".join(dict.fromkeys(f"{r.due} ({src.period})" for src, r in t.revised))
        rows.append([p.topic, about(p), p.due, t.source.period, moves, t.status, p.text, cite(t.source, p.page, p.speaker),
                     t.proof[1].text if t.proof else "", cite(t.proof[0], t.proof[1].page, t.proof[1].speaker) if t.proof else ""])  # fmt: skip
    return Table(
        "promises",
        "Dated promises and what later filings say",
        ["Subject", "About", "Promised for", "First said", "Said again", "Result", "Promise", "Where", "Evidence", "Evidence in"],
        rows,
        [""] * 10,
        day,
        "earnings calls, presentations and exchange announcements",
        "a result is given only on a later statement about the same thing",
    )


def proofs(trails: list[P.Trail], limit: int = 2) -> list[Quote]:
    """The newest quotes that settle a promise, for the section's list of quotes."""
    out = []
    done = [t for t in trails if t.proof and t.proof[0].ref is not None]
    for t in sorted(done, key=lambda t: t.proof[0].said, reverse=True)[:limit]:
        src, e = t.proof
        out.append(Quote(f"promise_{t.status.partition(',')[0].replace(' ', '_')}", e.text, src.doc_type, src.period, e.page, src.said, src.ref.path, src.ref.sha, e.speaker))
    return out
