"""Chunking and the per-company index, on an invented company."""

from __future__ import annotations

import sqlite3
import threading
from datetime import date

import numpy as np
import pytest

from ideation.retrieval import chunk as C
from ideation.retrieval import index as ix
from ideation.retrieval.search import Library

FILLER = "The Zorvex works ran two shifts and dispatched widgets to dealers across the northern region. "


class FakeEmbedder:
    """Three directions: about money owed, about people leaving, about everything else."""

    id = "fake-1"
    groups = (("borrow", "loan", "debt", "owed"), ("attrition", "resign", "leaving", "quit"))

    def __init__(self) -> None:
        self.texts = 0

    def encode(self, texts):
        self.texts += len(texts)
        out = np.zeros((len(texts), 3), np.float32)
        for row, text in enumerate(texts):
            for axis, words in enumerate(self.groups):
                out[row, axis] = sum(w in text.lower() for w in words)
            out[row, 2] = 0.1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def doc(sha, doc_type="concall_transcript", day=date(2025, 5, 1), period="May 2025", year=2025):
    return {"pdf_sha256": sha, "doc_type": doc_type, "period_label": period, "fiscal_year": year, "doc_date": day,
            "url": f"u/{sha}", "text_path": sha, "page_count": 2, "char_count": 100}  # fmt: skip


def reader(store):
    return lambda path: store[path]


def rows(library, company_id, sql):
    with sqlite3.connect(library.path(company_id)) as conn:
        return conn.execute(sql).fetchall()


def test_chunks_keep_the_page_they_came_from_and_skip_noise() -> None:
    long_page = "Order Book Update\n" + FILLER * 60
    noise = "%$#@ ^&*( )_+{} |<>? ~`!@ #$%^ &*() _+-= []{} ;':\" ,./< >?\\| " * 5
    pages = [(1, ""), (3, long_page), (4, noise), (9, "Short closing remark about the Zorvex order pipeline.")]
    chunks = C.chunk_pages(pages)
    assert {c.page_from for c in chunks} == {3, 9}
    assert all(c.page_from == c.page_to for c in chunks)
    assert all(c.text in dict(pages)[c.page_from] for c in chunks)
    assert all(len(c.text) <= C.TARGET * 5 // 4 for c in chunks)
    assert chunks[0].heading == chunks[1].heading == "Order Book Update"
    assert all(c.text.endswith(".") for c in chunks)


def test_a_number_table_is_not_garbled() -> None:
    table = "Revenue 4,567.8 3,210.4 2,987.1\nProfit 456.7 321.0 298.7\n" * 5
    assert not C.is_garbled(table)
    assert C.is_garbled("R e v e n u e g r e w " * 30)


def test_a_document_is_indexed_once(tmp_path) -> None:
    pages = {"a": [(1, FILLER * 3)]}
    library = Library(tmp_path)
    twice = [doc("a"), doc("a", period="Jun 2025")]
    first = library.ensure(1, twice, reader(pages))
    assert (first.added, first.documents) == (1, 1)

    def never(path):
        raise AssertionError("an indexed document was read again")

    again = library.ensure(1, twice, never)
    assert (again.added, again.removed, again.chunks) == (0, 0, first.chunks)


def test_a_changed_document_replaces_the_old_one_and_a_gone_one_is_removed(tmp_path) -> None:
    pages = {"old": [(1, "The Zorvex dividend was suspended. " * 3)], "new": [(1, "The Zorvex buyback opens. " * 3)]}
    library = Library(tmp_path)
    library.ensure(1, [doc("old")], reader(pages))
    report = library.ensure(1, [doc("new")], reader(pages))
    assert (report.added, report.removed, report.documents) == (1, 1, 1)
    assert not library.search(1, "dividend suspended").hits
    assert library.search(1, "buyback").hits[0].sha == "new"


def test_filters_limit_what_is_added_never_what_is_kept(tmp_path) -> None:
    pages = {k: [(1, f"{FILLER} Note {k}.")] for k in ("ar", "c1", "c2")}
    docs = [doc("ar", "annual_report", None), doc("c1", day=date(2024, 5, 1)), doc("c2", day=date(2025, 5, 1))]
    library = Library(tmp_path)
    library.ensure(1, docs, reader(pages), doc_types=["annual_report"])
    report = library.ensure(1, docs, reader(pages), doc_types=["concall_transcript"], newest=1)
    assert report.removed == 0
    assert sorted(r[0] for r in rows(library, 1, "select sha from doc")) == ["ar", "c2"]


def test_an_annual_report_is_dated_by_its_fiscal_year(tmp_path) -> None:
    pages = {"ar": [(1, FILLER)]}
    library = Library(tmp_path)
    library.ensure(1, [doc("ar", "annual_report", None, year=2024)], reader(pages))
    assert library.search(1, "widgets", since=date(2024, 3, 31)).hits[0].doc_date is None
    assert not library.search(1, "widgets", since=date(2024, 4, 1)).hits


def test_an_unreadable_document_is_retried(tmp_path) -> None:
    library = Library(tmp_path)

    def missing(path):
        raise FileNotFoundError(path)

    assert library.ensure(1, [doc("a")], missing).unreadable == 1
    assert library.ensure(1, [doc("a")], reader({"a": [(1, FILLER)]})).added == 1


def test_two_threads_build_one_valid_index(tmp_path) -> None:
    pages = {f"d{i}": [(1, f"{FILLER} Item {i}. " * 5)] for i in range(12)}
    docs = [doc(k) for k in pages]
    library = Library(tmp_path, FakeEmbedder())
    reports, errors = [], []

    def build():
        try:
            reports.append(Library(tmp_path, FakeEmbedder()).ensure(1, docs, reader(pages)))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=build) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(r.added for r in reports) == [0, 12]
    assert rows(library, 1, "select count(*), count(distinct sha) from doc") == [(12, 12)]
    assert rows(library, 1, "select count(*) from chunk")[0] == rows(library, 1, "select count(*) from vec")[0]
    assert rows(library, 1, "pragma integrity_check") == [("ok",)]
    rows(library, 1, "insert into chunk_fts(chunk_fts, rank) values('integrity-check', 1)")


def test_a_crash_mid_build_leaves_the_old_index(tmp_path, monkeypatch) -> None:
    pages = {"old": [(1, "The Zorvex dividend was suspended. " * 3)], "new": [(1, "The Zorvex buyback opens. " * 3)]}
    library = Library(tmp_path)
    library.ensure(1, [doc("old")], reader(pages))

    def crash(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(Library, "_insert", crash)
    with pytest.raises(KeyboardInterrupt):
        library.ensure(1, [doc("new")], reader(pages))  # "old" is already deleted inside the transaction
    assert library.search(1, "dividend").hits[0].sha == "old"


def test_a_new_chunker_version_rebuilds(tmp_path, monkeypatch) -> None:
    pages = {"a": [(1, FILLER)], "b": [(1, FILLER + " More.")]}
    docs = [doc("a"), doc("b")]
    library = Library(tmp_path)
    library.ensure(1, docs, reader(pages))
    monkeypatch.setattr(ix, "INDEX_VERSION", "next")
    report = library.ensure(1, docs, reader(pages), newest=1)
    assert (report.added, report.documents) == (2, 2)  # both again, although only one was asked for


def test_vectors_are_filled_in_when_a_model_arrives(tmp_path) -> None:
    pages = {"a": [(1, FILLER)]}
    assert Library(tmp_path).ensure(1, [doc("a")], reader(pages)).vectors == 0
    embedder = FakeEmbedder()
    report = Library(tmp_path, embedder).ensure(1, [doc("a")], reader(pages))
    assert report.vectors == report.chunks > 0
    seen = embedder.texts
    Library(tmp_path, embedder).ensure(1, [doc("a")], reader(pages))
    assert embedder.texts == seen
