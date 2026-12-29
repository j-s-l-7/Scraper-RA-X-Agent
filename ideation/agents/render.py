"""Markdown for sections and dossiers. The only place where facts become text."""

from __future__ import annotations

from collections.abc import Iterable

from ideation.agents.facts import Dossier, Quote, Section, Table

MARK = {"good": "+", "bad": "-", "neutral": "=", "unknown": "?"}
MAX_QUOTES = 20


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ").strip()


def table_md(t: Table) -> str:
    """Text columns to the left, numbers to the right; a column without any value is left out."""
    units = t.units or [""] * len(t.columns)
    cells = [[cell(c) if c != "n/a" else "" for c in r] for r in t.cells()]
    keep = [i for i in range(len(t.columns)) if i == 0 or any(r[i] for r in cells)]
    side = [":---" if units[i] in ("", "text", "date") else "---:" for i in keep]
    rows = [[r[i] for i in keep] for r in cells]
    head = "| " + " | ".join(cell(t.columns[i]) for i in keep) + " |"
    out = [f"**{t.title}**", "", head, "|" + "|".join(side) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    foot = [x for x in (t.source, f"as of {t.as_of.day} {t.as_of:%b %Y}" if t.as_of else "", t.note) if x]
    if foot:
        out += ["", f"_{'; '.join(foot)}_"]
    return "\n".join(out)


def quote_md(q: Quote) -> str:
    who = f"{q.speaker}, " if q.speaker else ""
    topic = f"**{q.topic.replace('_', ' ').capitalize()}.** " if q.topic else ""
    return f'> {topic}"{cell(q.text)}" ({who}{q.cite()})'


def section_md(s: Section, main: Dossier, others: Iterable[Dossier] = (), *, level: int = 2) -> str:
    others = list(others)
    out = [f"{'#' * level} {s.title}"]
    if s.lines:
        out.append("\n".join(f"- {main.render(x, others)}" for x in s.lines))
    marks = [
        f"- ({MARK[c.status]}) {c.label}" + (f": {main.render(c.text, others)}" if c.text else "") for c in s.checks
    ]
    if marks:
        out.append("\n".join(marks))
    out += [table_md(t) for t in s.tables if t.rows]
    out += [quote_md(q) for q in s.quotes[:MAX_QUOTES]]
    if s.gaps:
        out.append("Not available: " + "; ".join(f"{g.label} ({g.reason})" for g in s.gaps) + ".")
    return "\n\n".join(out)


def dossier_md(d: Dossier, others: Iterable[Dossier] = (), *, level: int = 1) -> str:
    others = list(others)
    head = f"{'#' * level} {d.name} ({d.symbol})\n\nPrices to {d.as_of.day} {d.as_of:%b %Y}."
    return "\n\n".join([head, *(section_md(s, d, others, level=level + 1) for s in d.sections.values())]) + "\n"
