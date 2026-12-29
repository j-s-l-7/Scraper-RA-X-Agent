"""Summaries of one document in levels, after RAPTOR: passages are grouped, each group summarised, then the summaries,
up to one root. Built when first asked for and kept in the company's index file.

The default summariser picks central sentences, so every sentence is verbatim from the filing. With a language model a
summary may be rewritten, but a figure that is not in the group's own passages rejects it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from ideation.llm.client import LlmClient, LlmError
from ideation.retrieval import index as ix
from ideation.retrieval.vectors import Embedder, unit_rows

VERSION = "2"
MIN_GROUP, MAX_GROUP = 3, 8
SUMMARY_CHARS = 700
REDUNDANT = 0.6
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\u2022])|\n\s*\n|\n(?=[\u2022\-*]\s)")
_BOILERPLATE = re.compile(r"https?://|www\.|companies act|annual report 20\d\d|independent (?:auditor|practitioner)", re.I)  # noqa: E501
_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z]{2,}")
_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}
_SYSTEM = (
    "Summarise the passages of a company filing for a stock analyst in at most six plain sentences. Copy every figure "
    "exactly as written; do not convert, round or compute any number."
)


@dataclass(frozen=True, slots=True)
class Node:
    level: int
    seq: int
    page_from: int
    page_to: int
    text: str


def figures(text: str) -> set[str]:
    """Numbers as whole tokens, so that "5" is not found inside "15" and "1,200.0" equals "1200"."""
    out = set()
    for raw in _FIGURE.findall(text):
        n = raw.replace(",", "")
        out.add(n.rstrip("0").rstrip(".") if "." in n else n)
    return out


def sentences(text: str) -> list[str]:
    """Readable sentences only: headings, table rows and fragments are not summary material."""
    out = []
    for piece in _SPLIT.split(text):
        s = " ".join(piece.split())
        if 40 <= len(s) <= 400 and len(_WORD.findall(s.lower())) >= 6 and sum(c.isdigit() for c in s) < 0.2 * len(s) and not _BOILERPLATE.search(s):  # noqa: E501
            out.append(s)
    return out


def _tfidf(texts: Sequence[str]) -> np.ndarray:
    docs = [Counter(_WORD.findall(t.lower())) for t in texts]
    df = Counter(w for d in docs for w in d)
    vocab = {w: i for i, w in enumerate(sorted(df))}
    m = np.zeros((len(texts), max(1, len(vocab))), np.float32)
    for row, d in enumerate(docs):
        for w, n in d.items():
            m[row, vocab[w]] = (1 + math.log(n)) * math.log(1 + len(texts) / df[w])
    return unit_rows(m)


def extract(texts: Sequence[str], embedder: Embedder | None = None, max_chars: int = SUMMARY_CHARS) -> str:
    """The most central sentences of the texts, none saying nearly the same as another, in reading order."""
    found = list(dict.fromkeys(s for t in texts for s in sentences(t)))
    if not found:
        return " ".join(" ".join(texts).split())[:max_chars]
    vectors = embedder.encode(found) if embedder else _tfidf(found)
    central = vectors @ unit_rows(vectors.sum(axis=0, keepdims=True))[0]
    chosen: list[int] = []
    used = 0
    for i in np.argsort(-central, kind="stable"):
        if used + len(found[i]) > max_chars and chosen:
            continue
        if chosen and float((vectors[chosen] @ vectors[i]).max()) > REDUNDANT + (0.25 if embedder else 0.0):
            continue
        chosen.append(int(i))
        used += len(found[i]) + 1
        if used >= max_chars:
            break
    return " ".join(found[i] for i in sorted(chosen))


def group(headings: Sequence[str], vectors: np.ndarray) -> list[range]:
    """Runs of neighbours: a new group at a change of heading or where the next item is unlike the last one."""
    n = len(headings)
    if n <= MAX_GROUP:
        return [range(n)] if n else []
    alike = (vectors[1:] * vectors[:-1]).sum(axis=1)
    low = float(np.quantile(alike, 0.25))
    out, start = [], 0
    for i in range(1, n):
        size = i - start
        if size >= MAX_GROUP or (size >= MIN_GROUP and (headings[i] != headings[i - 1] or alike[i - 1] < low)):
            out.append(range(start, i))
            start = i
    out.append(range(start, n))
    return out


def _abstract(llm: LlmClient, shown: Sequence[str], source: str) -> str | None:
    """A rewritten summary, or None when it has a figure the source does not have. Raises :class:`LlmError`."""
    body = "\n\n".join(t.replace("</document>", " ") for t in shown)
    reply = llm.json(
        task="doc_summary", version=VERSION, system=_SYSTEM, user=f"<document>\n{body}\n</document>",
        schema=_SCHEMA, max_tokens=800,
    )  # fmt: skip
    text = reply.data["summary"].strip()
    return text if text and figures(text) <= figures(source) else None


def build(
    passages: Sequence[tuple[int, str, str]],
    embedder: Embedder | None = None,
    llm: LlmClient | None = None,
    errors: list[str] | None = None,
) -> list[Node]:
    """``passages`` are ``(page, heading, text)`` of one document in order. Level 1 summarises passages, each level
    above summarises the one below, and the last node is the root. A model failure (budget, network) is added to
    ``errors`` and that group gets the extractive summary."""
    # (page_from, page_to, heading, text shown to the summariser, all passage text underneath)
    items = [(page, page, heading, text, text) for page, heading, text in passages]
    nodes: list[Node] = []
    level = 0
    while items and (level == 0 or len(items) > 1):
        level += 1
        texts = [t[3] for t in items]
        vectors = embedder.encode(texts) if embedder else _tfidf(texts)
        above = []
        for seq, members in enumerate(group([t[2] for t in items], vectors)):
            part = [items[i] for i in members]
            shown = [t[3] for t in part]
            source = "\n".join(t[4] for t in part)
            text = None
            if llm:
                try:
                    text = _abstract(llm, shown, source)
                except LlmError as exc:
                    if errors is not None:
                        errors.append(str(exc))
            text = text or extract(shown, embedder)
            nodes.append(Node(level, seq, part[0][0], part[-1][1], text))
            above.append((part[0][0], part[-1][1], part[0][2], text, source))
        items = above
    return nodes


def discussion(passages: Sequence[tuple[int, str, str]]) -> Sequence[tuple[int, str, str]]:
    """An annual report's management discussion. Most of the rest is statutory text and accounts, which would drown it.
    The whole report when the section is not found."""
    from ideation.text.annual import mda_span

    span = mda_span("\n".join(p[2] for p in passages).lower())
    if span is None:
        return passages
    out, at = [], 0
    for p in passages:
        if at + len(p[2]) > span[0] and at < span[1]:
            out.append(p)
        at += len(p[2]) + 1
    return out if len(out) >= MIN_GROUP else passages


def summarize(store: ix.IndexStore, company_id: int, sha: str, llm: LlmClient | None = None) -> list[Node]:
    """The levels of one indexed document, root last; empty when it is not indexed or has no readable text."""
    path = store.path(company_id)
    if not path.is_file():
        return []
    model = "+".join(p.model for p in llm.providers) if llm else "extract"
    kind = f"{VERSION}:{model}:{store.embedder.id if store.embedder else 'tfidf'}"
    with closing(ix.connect(path)) as conn:
        row = conn.execute("select id, doc_type from doc where sha = ?", (sha,)).fetchone()
        if not row:
            return []
        cached = conn.execute(
            "select level, seq, page_from, page_to, text from summary where doc_id = ? and kind = ?"
            " order by level, seq",
            (row[0], kind),
        ).fetchall()
        if cached:
            return [Node(*r) for r in cached]
        passages = conn.execute(
            "select page, heading, text from chunk where doc_id = ? order by seq", (row[0],)
        ).fetchall()
        if row[1] == "annual_report":
            passages = discussion(passages)
        errors: list[str] = []
        nodes = build(passages, store.embedder, llm, errors)
        if errors:  # not kept, so the model is asked again next time (its good replies are cached by the client)
            return nodes
        conn.execute("begin immediate")
        if conn.execute("select 1 from doc where id = ? and sha = ?", (row[0], sha)).fetchone():
            conn.executemany(
                "insert or replace into summary values(?, ?, ?, ?, ?, ?, ?)",
                [(row[0], kind, n.level, n.seq, n.page_from, n.page_to, n.text) for n in nodes],
            )
        conn.execute("commit")
    return nodes
