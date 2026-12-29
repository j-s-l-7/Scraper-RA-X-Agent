# ruff: noqa: E501
"""A dossier as finished text for a screen: values are formatted and sentences filled in here, never in the viewer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ideation.agents.facts import TEXT_UNITS, Dossier, Section, Table, jsonable


def table_view(t: Table) -> dict[str, Any]:
    units, cells = t.units or [""] * len(t.columns), [["" if x == "n/a" else x for x in r] for r in t.cells()]
    keep = [i for i in range(len(t.columns)) if i == 0 or any(r[i] for r in cells)]
    return {
        "name": t.name,
        "title": t.title,
        "columns": [{"label": t.columns[i], "number": units[i] not in TEXT_UNITS} for i in keep],
        "rows": [[r[i] for i in keep] for r in cells],
        "as_of": jsonable(t.as_of),
        "source": t.source,
        "note": t.note,
    }


def section_view(s: Section, d: Dossier, others: Iterable[Dossier] = ()) -> dict[str, Any]:
    others = list(others)
    return {
        "name": s.name,
        "title": s.title,
        "lines": [d.render(x, others) for x in s.lines],
        "checks": [{"status": c.status, "label": c.label, "text": d.render(c.text, others), "weight": c.weight} for c in s.checks],
        "facts": [{"key": f.key, "label": f.label, "value": f.text(), "as_of": jsonable(f.as_of), "source": f.source, "note": f.note} for f in s.facts],
        "tables": [table_view(t) for t in s.tables if t.rows],
        "quotes": [{"topic": q.topic.replace("_", " "), "text": q.text, "speaker": q.speaker, "cite": q.cite(), "date": jsonable(q.doc_date)} for q in s.quotes],
        "gaps": [{"label": g.label, "reason": g.reason} for g in s.gaps],
    }


def view(d: Dossier, others: Iterable[Dossier] = ()) -> dict[str, Any]:
    others = list(others)
    return {
        "company_id": d.company_id,
        "symbol": d.symbol,
        "name": d.name,
        "as_of": jsonable(d.as_of),
        "meta": jsonable(d.meta),
        "sections": [section_view(s, d, others) for s in d.sections.values()],
    }
