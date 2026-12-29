"""One question across several documents: the best passage of each, oldest first."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from ideation.retrieval.index import doc_sha, sort_date
from ideation.retrieval.search import Hit, Library


def digest(library: Library, company_id: int, question: str, docs: Sequence[Mapping[str, Any]]) -> list[Hit]:
    """``docs`` are catalog rows of documents already indexed (``ensure`` first, with the company's whole catalog).
    A document not in the index is left out. In keyword mode so is one with none of the words; with vectors every
    indexed document returns its nearest passage, even if it says nothing on the question: check ``matched_by``."""
    out = []
    for d in sorted(docs, key=lambda d: (sort_date(d) or date.min, str(d.get("period_label")))):
        out.extend(library.search(company_id, question, k=1, shas=[doc_sha(d)]).hits)
    return out
