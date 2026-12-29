"""Connects a company's filings to its dossier: what management said, promised and wrote, and what rivals say."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import pandas as pd

from ideation.agents.context import Company
from ideation.agents.facts import Quote, Section
from ideation.agents.relative import nearest
from ideation.claims.record import CHECK
from ideation.claims.section import build_filings, peer_talk
from ideation.text.reader import read_numbered_pages

RIVALS = 3
OWN_QUOTES = 8
WORDS = {
    ("tone_worse", "bad"): "Management sounds more cautious than on the previous call",
    ("tone_worse", "good"): "Management sounds more confident than on the previous call",
    ("tone_worse", "neutral"): "Tone is close to the previous call",
    ("guidance_cut", "bad"): "Guidance was cut",
    ("guidance_cut", "good"): "Guidance was raised",
    ("guidance_cut", "neutral"): "Guidance is unchanged",
    (CHECK, "bad"): "Often misses or delays what it promises",
    (CHECK, "neutral"): "Keeps some of what it promises",
    (CHECK, "good"): "Usually delivers what it promises",
    ("deflections_high", "bad"): "Many questions were put off",
    ("deflections_high", "neutral"): "Few questions were put off",
    ("auditor_modified", "bad"): "The auditor qualified the accounts",
    ("auditor_modified", "good"): "Clean audit opinion",
    ("going_concern", "bad"): "The auditor doubts the company can continue",
    ("going_concern", "good"): "No going-concern warning",
    ("auditor_emphasis", "neutral"): "The auditor drew attention to a matter",
    ("auditor_emphasis", "good"): "No matter singled out by the auditor",
    ("auditor_resigned", "bad"): "The auditor resigned",
    ("auditor_resigned", "neutral"): "No auditor resignation reported",
}
"""What each judgement means in words; a judgement that could not be made is left out (its gap says why)."""
TOPICS = ["demand", "margins", "competition"]


def actuals(c: Company) -> dict[str, pd.DataFrame]:
    """Reported figures that guidance is compared with, by period end."""
    names = ("rev", "ebitda", "np", "eps", "capex", "debt", "oi", "deposits", "gnpa", "tax_pct")
    out = {}
    for key, f in (("a", c.years), ("q", c.quarters)):
        x = pd.DataFrame(
            {k: f[k] if k in f else float("nan") for k in names},
            index=f.index,
        )
        x["opm"] = 100 * x["ebitda"] / x["rev"].where(x["rev"] > 0)
        x["capex"] = x["capex"].abs()
        out[key] = x
    return out


def labels(row: pd.Series) -> dict[str, Any]:
    return {k: row[k] for k in ("industry", "sub_industry", "industry_group")}


def tidy(s: Section) -> Section:
    """Plain labels, no empty judgements, and the best quote of each topic (never the standard audit wording)."""
    out = []
    for k in s.checks:
        label = WORDS.get((k.key.partition(".")[2], k.status))
        if label:
            out.append(replace(k, label=label))
    s.checks = out
    clean = s.get("auditor_opinion") == "unmodified"
    best: dict[str, Quote] = {}
    for q in s.quotes:
        if not (clean and q.topic == "auditor_opinion"):
            best.setdefault(q.topic, q)
    s.quotes = list(best.values())[:OWN_QUOTES]
    return s


def provider(settings: Any, llm: Any = None) -> Callable[[Company], Section]:
    """Reads files from the local document store; results are cached by file hash."""
    read = partial(read_numbered_pages, settings.documents_root)
    cache = settings.data_dir / "agents"
    text = settings.data_dir / "text"

    def table(name: str) -> pd.DataFrame | None:
        path = text / name
        return pd.read_parquet(path) if path.is_file() else None

    calls, reports = table("doc_features_LEX_V1.parquet"), table("annual_features_LEX_AR_V1.parquet")

    def build(c: Company) -> Section:
        s = tidy(
            build_filings(
                c.rows("documents"), read, c.ctx.today, actuals(c), calls, reports, llm, cache, labels(c.row),
                announcements=c.rows("announcements"),
            )
        )
        s.quotes += rivals(c, read, cache)
        return s

    return build


def rivals(c: Company, read: Any, cache: Any) -> list[Quote]:
    """What the closest competitors said on their latest calls."""
    t = c.ctx.base.table
    out = []
    for i in nearest(c, RIVALS):
        docs = c.ctx.rows("documents", i)
        if len(docs):
            said = peer_talk(docs, read, c.ctx.today, TOPICS, cache, labels(t.loc[i]))
            out += [
                replace(q, topic=f"competitor {q.topic}", speaker=f"{t.at[i, 'symbol']}, {q.speaker or 'management'}")
                for q in said
            ]
    return out
