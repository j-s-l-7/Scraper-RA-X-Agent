"""Search, digest and summaries on an invented company."""

from __future__ import annotations

from datetime import date

import pytest

from ideation.llm.client import LlmClient, LlmError, RawReply
from ideation.retrieval import raptor
from ideation.retrieval.digest import digest
from ideation.retrieval.search import Library, terms_of
from ideation.retrieval.vectors import load_embedder
from tests.unit.test_retrieval_index import FILLER, FakeEmbedder, doc, reader

PAGES = {
    "old": [(1, FILLER * 4), (4, "Zorvex raw material cost rose because quibbium prices doubled in the quarter.")],
    "new": [
        (2, "Management said demand for widgets stayed firm and dealers placed repeat orders."),
        (7, "The quarter saw borrowings of Rs 450 crore repaid and the remaining debt is small."),
    ],
}
DOCS = [
    doc("old", day=date(2020, 5, 1), period="May 2020", year=2020),
    doc("new", day=date(2025, 5, 1), period="May 2025"),
]


@pytest.fixture
def library(tmp_path) -> Library:
    lib = Library(tmp_path, FakeEmbedder())
    lib.ensure(1, DOCS, reader(PAGES))
    return lib


def test_page_numbers_point_to_pages_that_hold_the_text(library) -> None:
    hits = library.search(1, "quibbium demand borrowings widgets", k=10).hits
    assert {h.page for h in hits} >= {2, 4, 7}
    for h in hits:
        assert h.text in dict(PAGES[h.sha])[h.page]
    quote = hits[0].quote("demand")
    assert (quote.page, quote.sha, quote.period) == (hits[0].page, hits[0].sha, hits[0].period)


@pytest.mark.parametrize(
    "query",
    ['quibbium" OR "widgets', "NEAR(quibbium widgets)", "quibbium NOT raw", "text : quibbium*", '"', "((", "- ^ :"],
)
def test_operators_in_a_query_are_words(library, query) -> None:
    library.search(1, query, mode="keywords")


def test_operators_do_not_widen_or_narrow_a_search(library) -> None:
    plain = library.search(1, "quibbium prices", mode="keywords").hits
    negated = library.search(1, "quibbium NOT prices", mode="keywords").hits
    assert plain[0].page == negated[0].page == 4
    assert terms_of('the "raw material" cost OR NOT') == ["raw material", "cost", "not"]


def test_an_old_exact_match_is_not_buried_by_newer_weak_ones(tmp_path) -> None:
    pages = {f"n{i}": [(1, f"Zorvex prices were steady in region {i}.")] for i in range(20)}
    pages["old"] = [(1, "Zorvex quibbium prices doubled during the winter.")]
    docs = [doc(f"n{i}", day=date(2025, 1, i + 1)) for i in range(20)] + [doc("old", day=date(2015, 1, 1))]
    lib = Library(tmp_path)
    lib.ensure(1, docs, reader(pages))
    hits = lib.search(1, "quibbium prices", k=3, recency=5.0).hits
    assert "old" in [h.sha for h in hits]
    assert hits[0].sha != "old"  # the absurd weight really does favour the newer ones


def test_at_most_three_hits_per_document_unless_asked(tmp_path) -> None:
    pages = {"a": [(n, f"Zorvex capex item {n} was approved by the board.") for n in range(1, 7)]}
    lib = Library(tmp_path)
    lib.ensure(1, [doc("a")], reader(pages))
    assert len(lib.search(1, "capex").hits) == 3
    assert len(lib.search(1, "capex", per_doc=None).hits) == 6


def test_vectors_find_a_paraphrase_and_filters_apply_to_them(library) -> None:
    hit = library.search(1, "how much is owed to lenders", k=1).hits[0]
    assert (hit.page, hit.matched_by[-1]) == (7, "vectors")
    assert all(h.sha == "old" for h in library.search(1, "owed", doc_types=None, shas=["old"]).hits)
    assert not library.search(1, "owed", doc_types=["annual_report"]).hits
    assert all(h.sha == "new" for h in library.search(1, "quibbium", since=date(2021, 1, 1)).hits)


def test_without_a_model_search_says_keywords_only(tmp_path) -> None:
    embedder, why = load_embedder(tmp_path / "no-such-model")
    assert embedder is None
    assert why
    lib = Library(tmp_path, embedder, why)
    lib.ensure(1, DOCS, reader(PAGES))
    result = lib.search(1, "quibbium")
    assert (result.mode, result.note) == ("keywords", why)
    assert result.hits[0].page == 4
    assert lib.search(2, "quibbium").note == "this company is not indexed yet"


def test_digest_gives_one_passage_per_document_oldest_first(library) -> None:
    hits = digest(library, 1, "raw material cost and demand", DOCS[::-1])
    assert [h.sha for h in hits] == ["old", "new"]


class Provider:
    name, model = "fake", "fake-model"

    def __init__(self, summary: str) -> None:
        self.summary = summary

    def complete(self, system, user, schema, max_tokens, effort):
        return RawReply(f'{{"summary": "{self.summary}"}}', 10, 10)


PASSAGES = [
    (3, "Debt", "The company repaid borrowings of Rs 1,450 crore during the year from internal accruals."),
    (4, "Debt", "Management expects the remaining loans to be retired within 15 months from now."),
]


@pytest.mark.parametrize(
    ("written", "accepted"),
    [
        ("Borrowings of Rs 1450 crore were repaid.", True),
        ("Borrowings of Rs 1,540 crore were repaid.", False),
        ("Loans retire within 5 months.", False),  # "5" is only part of "15" in the source
    ],
)
def test_a_summary_with_an_invented_figure_is_rejected(tmp_path, written, accepted) -> None:
    llm = LlmClient([Provider(written)], tmp_path)
    root = raptor.build(PASSAGES, llm=llm)[-1]
    assert (root.text == written) is accepted
    if not accepted:
        assert root.text in [s for _, _, s in PASSAGES] or "1,450" in root.text
    assert (root.page_from, root.page_to) == (3, 4)


def test_extractive_summaries_are_verbatim_levels_up_to_one_root() -> None:
    passages = [
        (n, f"Part {n // 9}", f"The Zorvex unit number {n} reported steady demand from dealers in its own region.")
        for n in range(1, 41)
    ]
    nodes = raptor.build(passages)
    levels = [n.level for n in nodes]
    assert levels.count(levels[-1]) == 1
    assert levels[-1] >= 2
    source = " ".join(p[2] for p in passages)
    assert all(s in source for s in raptor.sentences(nodes[-1].text))
    assert (nodes[-1].page_from, nodes[-1].page_to) == (1, 40)
    assert nodes == raptor.build(passages)


def test_summaries_are_cached_and_dropped_with_their_document(library) -> None:
    nodes = raptor.summarize(library, 1, "new")
    assert nodes
    assert raptor.summarize(library, 1, "new") == nodes
    library.ensure(1, DOCS[:1], reader(PAGES))
    assert raptor.summarize(library, 1, "new") == []


def test_a_model_failure_is_not_cached_as_the_models_summary(library, tmp_path) -> None:
    class Flaky(Provider):
        calls = 0

        def complete(self, *args):
            self.calls += 1
            if self.calls == 1:
                raise LlmError("down")
            return super().complete(*args)

    llm = LlmClient([Flaky("Demand stayed firm.")], tmp_path / "llm")
    assert raptor.summarize(library, 1, "new", llm)[-1].text != "Demand stayed firm."
    assert raptor.summarize(library, 1, "new", llm)[-1].text == "Demand stayed firm."
