"""One real company: the catalog, its files, an index in a temporary folder, and pages that hold what is quoted."""

from __future__ import annotations

from ideation.config import get_settings
from ideation.retrieval.cli import load_catalog
from ideation.retrieval.index import pick, reader_for
from ideation.retrieval.search import Library

SYMBOL = "TCS"


def test_hits_quote_the_page_they_name(tmp_path) -> None:
    settings = get_settings()
    company_id, docs = load_catalog(settings, SYMBOL)
    read = reader_for(settings.documents_root)
    library = Library(tmp_path)
    report = library.ensure(company_id, docs, read, doc_types=["concall_transcript"], newest=2)
    assert report.documents == 2
    hits = library.search(company_id, "attrition", k=4).hits
    assert hits
    by_path = {d["text_path"]: d for d in pick(docs, ["concall_transcript"], 2)}
    for hit in hits:
        assert hit.path in by_path
        assert hit.text in dict(read(hit.path))[hit.page]
