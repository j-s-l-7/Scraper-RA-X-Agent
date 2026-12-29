"""Search one company's index: keywords (BM25), vectors (cosine), or both joined by reciprocal rank fusion.

The keyword list is a strict pass (every term) topped up by a relaxed one (any term). A query is data: each term is
quoted, so FTS operators in it are ordinary words. Newer documents get a small push, and the best passage holding all
the terms is always among the results.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ideation.agents.facts import Quote
from ideation.retrieval import index as ix
from ideation.retrieval.vectors import MODEL_NAME, Embedder, load_embedder

MODES = ("hybrid", "keywords", "vectors")
DEFAULT_MODE = "hybrid"
POOL = 60
RRF_K = 60
RECENCY = 0.05
"""The newest document's score is 5% above the oldest's: enough to order near-ties, not to bury a better match."""
PER_DOC = 3
MAX_TERMS = 24

_STOPWORDS = frozenset(
    """
a about all an and any are as at be been being by can company could did do does for from had has have how i if in into
is it its many may me might much of on or our over said say says should so such tell than that the their them then
there these they this those to us was we were what when where which who whom why will with would you your
""".split()  # noqa: SIM905
)
_QUERY = re.compile(r'"([^"]*)"|([^\W_]+)')

_LOCK = threading.Lock()
_MATRICES: dict[Path, tuple[str, np.ndarray, np.ndarray, np.ndarray]] = {}
_MAX_MATRICES = 4


@dataclass(frozen=True, slots=True)
class Hit:
    text: str
    doc_type: str
    period: str
    page: int
    doc_date: date | None
    path: str
    sha: str
    heading: str
    score: float
    matched_by: tuple[str, ...]
    """``keywords`` (all terms), ``some keywords`` and/or ``vectors``."""

    def quote(self, topic: str) -> Quote:
        return Quote(topic, self.text, self.doc_type, self.period, self.page, self.doc_date, self.path, self.sha)


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    hits: list[Hit]
    mode: str
    note: str = ""


def terms_of(query: str) -> list[str]:
    """Words and quoted phrases, without filler words (unless nothing else is left)."""
    items = []
    for phrase, word in _QUERY.findall(query.lower()):
        text = " ".join(re.findall(r"[^\W_]+", phrase)) if phrase else word
        if text:
            items.append(text)
    items = list(dict.fromkeys(items))
    keep = [t for t in items if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]
    return (keep or items)[:MAX_TERMS]


def match_expression(terms: Sequence[str], joiner: str) -> str:
    return f" {joiner} ".join('"' + t.replace('"', '""') + '"' for t in terms)


def _where(doc_types: Iterable[str] | None, since: date | None, shas: Sequence[str] | None) -> tuple[str, list[Any]]:
    """Filter on ``doc``, applied before either list is cut to the pool. A document without a date fails ``since``."""
    parts, args = ["1=1"], []
    for column, values in (("doc_type", doc_types), ("sha", shas)):
        if values is not None:
            values = list(values)
            parts.append(f"doc.{column} in ({','.join('?' * len(values))})")
            args.extend(values)
    if since is not None:
        parts.append("doc.sort_date >= ?")
        args.append(since.isoformat())
    return " and ".join(parts), args


def keyword_ranking(conn, query: str, where: str, args: list, pool: int = POOL) -> tuple[list[int], int]:
    """Chunk ids, best first, and how many of the leading ones hold every term."""
    terms = terms_of(query)
    if not terms:
        return [], 0
    sql = (
        "select chunk.id from chunk_fts join chunk on chunk.id = chunk_fts.rowid join doc on doc.id = chunk.doc_id"
        f" where chunk_fts match ? and {where} order by bm25(chunk_fts, 2.0, 1.0), doc.sort_date desc, chunk.id limit ?"
    )
    strict = [r[0] for r in conn.execute(sql, (match_expression(terms, "AND"), *args, pool))]
    ids = list(strict)
    if len(terms) > 1 and len(ids) < pool:
        seen = set(ids)
        ids += [r[0] for r in conn.execute(sql, (match_expression(terms, "OR"), *args, pool)) if r[0] not in seen]
    return ids[:pool], len(strict)


class Library(ix.IndexStore):
    """The per-company indexes plus search over them."""

    def __init__(self, root: Path, embedder: Embedder | None = None, note: str = "") -> None:
        super().__init__(root, embedder)
        self.note = note
        """Why there is no embedder."""

    @classmethod
    def from_settings(cls, settings: Any) -> Library:
        embedder, note = load_embedder(settings.data_dir / "models" / MODEL_NAME)
        return cls(settings.data_dir / "agents" / "index", embedder, note)

    def _matrix(self, conn, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(chunk ids, their doc ids, unit vectors)``, kept in memory until the index changes."""
        stamp = f"{ix.meta(conn, 'generation')}|{ix.meta(conn, 'embedder')}|{path.stat().st_ino}"
        with _LOCK:
            hit = _MATRICES.get(path)
            if hit and hit[0] == stamp:
                return hit[1:]
        rows = conn.execute(
            "select vec.chunk_id, chunk.doc_id, vec.v from vec join chunk on chunk.id = vec.chunk_id"
            " order by vec.chunk_id"
        ).fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        docs = np.array([r[1] for r in rows], dtype=np.int64)
        data = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float16)
        matrix = data.reshape(len(rows), -1).astype(np.float32) if rows else np.zeros((0, 0), np.float32)
        with _LOCK:
            if len(_MATRICES) >= _MAX_MATRICES:
                _MATRICES.pop(next(iter(_MATRICES)))
            _MATRICES[path] = (stamp, ids, docs, matrix)
        return ids, docs, matrix

    def _vector_ranking(self, conn, path: Path, query: str, where: str, args: list) -> list[int]:
        ids, docs, matrix = self._matrix(conn, path)
        if not ids.size or not query.strip():
            return []
        allowed = np.fromiter((r[0] for r in conn.execute(f"select id from doc where {where}", args)), np.int64)
        rows = np.flatnonzero(np.isin(docs, allowed))
        if not rows.size:
            return []
        scores = matrix[rows] @ self.embedder.encode([query])[0]
        top = np.argsort(-scores, kind="stable")[:POOL]
        return [int(i) for i in ids[rows[top]]]

    def search(
        self,
        company_id: int,
        query: str,
        k: int = 8,
        doc_types: Iterable[str] | None = None,
        since: date | None = None,
        *,
        mode: str | None = None,
        per_doc: int | None = PER_DOC,
        shas: Sequence[str] | None = None,
        recency: float = RECENCY,
    ) -> SearchResult:
        """The ``k`` best passages. ``per_doc=None`` lifts the limit per document; ``shas`` keeps to those files."""
        mode = mode or DEFAULT_MODE
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        note = ""
        if self.embedder is None and mode != "keywords":
            mode, note = "keywords", self.note or "no embedding model"
        path = self.path(company_id)
        if not path.is_file():
            return SearchResult(query, [], mode, "this company is not indexed yet")
        where, args = _where(doc_types, since, shas)
        with closing(sqlite3.connect(path, timeout=60, isolation_level=None)) as conn:
            conn.execute("begin")  # one view of the index, even if a build commits while we read
            lists: dict[str, list[int]] = {}
            n_strict = 0
            if mode != "vectors":
                lists["keywords"], n_strict = keyword_ranking(conn, query, where, args)
            if mode != "keywords":
                if ix.meta(conn, "embedder") != self.embedder.id:
                    mode, note = "keywords", "the index has no vectors from this model yet: run ensure again"
                    if "keywords" not in lists:
                        lists["keywords"], n_strict = keyword_ranking(conn, query, where, args)
                else:
                    lists["vectors"] = self._vector_ranking(conn, path, query, where, args)
            hits = self._fuse(conn, lists, n_strict, where, args, k, per_doc, recency)
        return SearchResult(query, hits, mode, note)

    def _fuse(self, conn, lists, n_strict, where, args, k, per_doc, recency) -> list[Hit]:
        scores: dict[int, float] = {}
        matched: dict[int, list[str]] = {}
        for name, ids in lists.items():
            for rank, chunk_id in enumerate(ids):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                label = "some keywords" if name == "keywords" and rank >= n_strict else name
                matched.setdefault(chunk_id, []).append(label)
        if not scores:
            return []
        low, high = conn.execute(f"select min(sort_date), max(sort_date) from doc where {where}", args).fetchone()
        span = (date.fromisoformat(high) - date.fromisoformat(low)).days if low and high else 0
        rows = conn.execute(
            "select chunk.id, chunk.text, doc.doc_type, doc.period, chunk.page, doc.doc_date, doc.path, doc.sha,"
            " chunk.heading, doc.sort_date, chunk.doc_id from chunk join doc on doc.id = chunk.doc_id"
            f" where chunk.id in ({','.join('?' * len(scores))})",
            list(scores),
        ).fetchall()
        for r in rows:
            age = (date.fromisoformat(r[9]) - date.fromisoformat(low)).days / span if span and r[9] else 0.0
            scores[r[0]] *= 1.0 + recency * age
        rows.sort(key=lambda r: (-scores[r[0]], r[0]))
        chosen, per, texts = [], {}, set()
        for r in rows:
            same = " ".join(r[1].split())  # filings repeat paragraphs from year to year
            if len(chosen) >= k or same in texts or (per_doc and per.get(r[10], 0) >= per_doc):
                continue
            chosen.append(r)
            texts.add(same)
            per[r[10]] = per.get(r[10], 0) + 1
        best = lists.get("keywords", [None])[0] if n_strict else None
        if best is not None and chosen and all(r[0] != best for r in chosen):
            chosen[-1] = next(r for r in rows if r[0] == best)
        return [
            Hit(
                r[1], r[2], r[3], r[4], date.fromisoformat(r[5]) if r[5] else None, r[6], r[7], r[8],
                round(scores[r[0]], 6), tuple(matched[r[0]]),
            )
            for r in chosen
        ]  # fmt: skip
