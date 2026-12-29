"""One SQLite file per company (FTS5 and float16 vectors), built the first time the company is asked about.

A build is one transaction: readers keep the old index until it commits, and a crash leaves it as it was. A document
is identified by its ``pdf_sha256``, so the same file is indexed once and a changed file replaces the old one.
Passages are read and embedded before the write lock is taken.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ideation.retrieval import chunk as chunker
from ideation.retrieval.vectors import Embedder
from ideation.text.reader import read_numbered_pages

SCHEMA_VERSION = "1"
INDEX_VERSION = f"{SCHEMA_VERSION}.{chunker.VERSION}"
EMBED_BATCH = 4000

Reader = Callable[[str], list[tuple[int, str]]]
"""``text_path`` to ``[(page number in the PDF, text)]``."""

_SCHEMA = (
    "create table if not exists meta(key text primary key, value text not null)",
    "create table if not exists doc(id integer primary key, sha text not null unique, doc_type text not null,"
    " period text not null, fiscal_year int, doc_date text, sort_date text, path text not null, chars int)",
    "create table if not exists chunk(id integer primary key, doc_id int not null, seq int not null,"
    " page int not null, heading text not null, text text not null)",
    "create index if not exists chunk_doc on chunk(doc_id, seq)",
    "create virtual table if not exists chunk_fts using fts5(heading, text, content='chunk', content_rowid='id',"
    " tokenize='porter unicode61')",
    "create table if not exists vec(chunk_id integer primary key, v blob not null)",
    "create table if not exists summary(doc_id int not null, kind text not null, level int not null,"
    " seq int not null, page_from int not null, page_to int not null, text text not null,"
    " primary key (doc_id, kind, level, seq))",
)

_LOCKS: dict[Path, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def reader_for(documents_root: Path) -> Reader:
    return lambda text_path: read_numbered_pages(documents_root, text_path)


def doc_sha(doc: Mapping[str, Any]) -> str:
    """The file's hash; a catalog row without one is keyed by its address and length."""
    if doc.get("pdf_sha256"):
        return str(doc["pdf_sha256"])
    ident = f"{doc.get('doc_type')}|{doc.get('url')}|{doc.get('text_path')}|{doc.get('char_count')}"
    return "x" + hashlib.sha256(ident.encode()).hexdigest()


def sort_date(doc: Mapping[str, Any]) -> date | None:
    """The document's date for ordering. Annual reports carry none: their fiscal year ends on 31 March."""
    if doc.get("doc_date"):
        return doc["doc_date"]
    year = doc.get("fiscal_year")
    return date(int(year), 3, 31) if year else None


def pick(docs: Sequence[Mapping[str, Any]], doc_types: Iterable[str] | None, newest: int | None) -> list[Mapping]:
    """One row per file hash, of the wanted types, and the newest ``newest`` of each type."""
    types = set(doc_types) if doc_types else None
    ordered = sorted(docs, key=lambda d: (sort_date(d) or date.min, str(d.get("period_label"))), reverse=True)
    seen, per_type, out = set(), {}, []
    for d in ordered:
        sha = doc_sha(d)
        if sha in seen or (types and d["doc_type"] not in types):
            continue
        seen.add(sha)
        per_type[d["doc_type"]] = per_type.get(d["doc_type"], 0) + 1
        if newest is None or per_type[d["doc_type"]] <= newest:
            out.append(d)
    return out


@dataclass(frozen=True)
class IndexReport:
    path: Path
    added: int = 0
    removed: int = 0
    unreadable: int = 0
    documents: int = 0
    chunks: int = 0
    vectors: int = 0


def connect(path: Path) -> sqlite3.Connection:
    """Autocommit connection; writers say ``begin immediate`` themselves."""
    conn = sqlite3.connect(path, timeout=120, isolation_level=None)
    conn.execute("pragma journal_mode=wal")
    conn.execute("pragma synchronous=normal")
    return conn


def meta(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("select value from meta where key = ?", (key,)).fetchone()
    return row[0] if row else ""


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("insert into meta values(?, ?) on conflict(key) do update set value = excluded.value", (key, value))


def delete_doc(conn: sqlite3.Connection, doc_id: int) -> None:
    conn.execute(
        "insert into chunk_fts(chunk_fts, rowid, heading, text)"
        " select 'delete', id, heading, text from chunk where doc_id = ?",
        (doc_id,),
    )
    conn.execute("delete from vec where chunk_id in (select id from chunk where doc_id = ?)", (doc_id,))
    conn.execute("delete from chunk where doc_id = ?", (doc_id,))
    conn.execute("delete from summary where doc_id = ?", (doc_id,))
    conn.execute("delete from doc where id = ?", (doc_id,))


def embed_blobs(embedder: Embedder, texts: Sequence[str]) -> list[bytes]:
    out: list[bytes] = []
    for i in range(0, len(texts), EMBED_BATCH):
        out.extend(row.tobytes() for row in embedder.encode(texts[i : i + EMBED_BATCH]).astype(np.float16))
    return out


def passage(heading: str, text: str) -> str:
    """What is embedded for a passage."""
    return f"{heading}\n{text}" if heading else text


class IndexStore:
    """The folder of per-company index files."""

    def __init__(self, root: Path, embedder: Embedder | None = None) -> None:
        self.root = Path(root)
        self.embedder = embedder

    def path(self, company_id: int) -> Path:
        return self.root / f"{int(company_id)}.sqlite"

    def ensure(
        self,
        company_id: int,
        docs: Sequence[Mapping[str, Any]],
        read: Reader,
        doc_types: Iterable[str] | None = None,
        newest: int | None = None,
    ) -> IndexReport:
        """Bring the company's index up to date with its catalog rows ``docs`` (all of them: a document that is not in
        ``docs`` is removed). ``doc_types`` and ``newest`` (per type) only limit what is added."""
        path = self.path(company_id)
        with _LOCKS_GUARD:
            lock = _LOCKS.setdefault(path.resolve(), threading.Lock())
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(connect(path)) as conn:
                return self._update(conn, path, docs, read, pick(docs, doc_types, newest))

    def _update(self, conn, path, docs, read, wanted) -> IndexReport:
        conn.execute("begin immediate")
        for statement in _SCHEMA:
            conn.execute(statement)
        conn.execute("commit")
        indexed = {r[0] for r in conn.execute("select sha from doc")}
        stale = meta(conn, "version") not in ("", INDEX_VERSION)
        catalog = {doc_sha(d): d for d in docs}
        todo = [d for d in wanted if stale or doc_sha(d) not in indexed]
        if stale:  # keep what was indexed before, not only what this call asks for
            asked = {doc_sha(d) for d in todo}
            todo += [catalog[s] for s in indexed if s in catalog and s not in asked]
        built, unreadable = [], 0
        for d in todo:
            try:
                chunks = chunker.chunk_pages(read(d["text_path"]))
            except (OSError, ValueError, EOFError):
                unreadable += 1  # not recorded, so the next call tries again
                continue
            vectors = None
            if self.embedder is not None:
                vectors = embed_blobs(self.embedder, [passage(c.heading, c.text) for c in chunks])
            built.append((d, chunks, vectors))

        conn.execute("begin immediate")
        try:
            if meta(conn, "version") not in ("", INDEX_VERSION):
                for (doc_id,) in conn.execute("select id from doc").fetchall():
                    delete_doc(conn, doc_id)
            removed = added = 0
            for doc_id, sha in conn.execute("select id, sha from doc").fetchall():
                if sha not in catalog:
                    delete_doc(conn, doc_id)
                    removed += 1
                else:
                    self._refresh(conn, doc_id, catalog[sha])
            for d, chunks, vectors in built:
                if conn.execute("select 1 from doc where sha = ?", (doc_sha(d),)).fetchone():
                    continue  # another process added it while we were reading
                self._insert(conn, d, chunks, vectors)
                added += 1
            filled = self._backfill(conn)
            set_meta(conn, "version", INDEX_VERSION)
            if added or removed or filled:
                set_meta(conn, "generation", str(int(meta(conn, "generation") or 0) + 1))
            counts = [conn.execute(f"select count(*) from {t}").fetchone()[0] for t in ("doc", "chunk", "vec")]
            conn.execute("commit")
        except BaseException:
            conn.execute("rollback")
            raise
        return IndexReport(path, added, removed, unreadable, *counts)

    def _refresh(self, conn, doc_id: int, d: Mapping[str, Any]) -> None:
        """Labels can change while the file does not."""
        day, order = d.get("doc_date"), sort_date(d)
        conn.execute(
            "update doc set doc_type = ?, period = ?, fiscal_year = ?, doc_date = ?, sort_date = ?, path = ?"
            " where id = ?",
            (
                d["doc_type"],
                str(d.get("period_label") or ""),
                d.get("fiscal_year"),
                day.isoformat() if day else None,
                order.isoformat() if order else None,
                d["text_path"],
                doc_id,
            ),
        )

    def _insert(self, conn, d: Mapping[str, Any], chunks: list, vectors: list[bytes] | None) -> None:
        doc_id = conn.execute(
            "insert into doc(sha, doc_type, period, path, chars) values(?, ?, '', ?, ?)",
            (doc_sha(d), d["doc_type"], d["text_path"], d.get("char_count")),
        ).lastrowid
        self._refresh(conn, doc_id, d)
        for seq, c in enumerate(chunks):
            chunk_id = conn.execute(
                "insert into chunk(doc_id, seq, page, heading, text) values(?, ?, ?, ?, ?)",
                (doc_id, seq, c.page_from, c.heading, c.text),
            ).lastrowid
            conn.execute("insert into chunk_fts(rowid, heading, text) values(?, ?, ?)", (chunk_id, c.heading, c.text))
            if vectors is not None:
                conn.execute("insert into vec values(?, ?)", (chunk_id, vectors[seq]))

    def _backfill(self, conn) -> int:
        """Vectors for passages indexed without a model, or all of them again when the model changed."""
        if self.embedder is None:
            return 0
        if meta(conn, "embedder") != self.embedder.id:
            if meta(conn, "embedder"):
                conn.execute("delete from vec")
            set_meta(conn, "embedder", self.embedder.id)
        rows = conn.execute(
            "select id, heading, text from chunk where id not in (select chunk_id from vec) order by id"
        ).fetchall()
        blobs = embed_blobs(self.embedder, [passage(h, t) for _, h, t in rows])
        conn.executemany("insert into vec values(?, ?)", [(r[0], b) for r, b in zip(rows, blobs, strict=True)])
        return len(rows)
