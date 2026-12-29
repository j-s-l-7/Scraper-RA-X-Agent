"""The filings section on real catalog rows: every quote is on its cited page and the run stays within budget."""

from __future__ import annotations

import time
from datetime import date
from functools import partial

from ideation.claims import section
from ideation.claims.pages import find_quote
from ideation.lake import queries as Q
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.text.reader import read_numbered_pages

AS_OF = date(2026, 12, 29)
SAMPLE = 25
PICK = 5


def test_quotes_are_on_their_pages_and_each_company_is_quick(settings):
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        ids = [row[0] for row in ses.fetch(Q.AGENT_DIRECTORY)][::100][:SAMPLE]
        docs = ses.copy_arrow(Q.AGENT_DOCUMENTS, {"ids": ids}).to_pandas()
    read = partial(read_numbered_pages, settings.documents_root)
    done = 0
    for _, mine in docs[docs.doc_type == "concall_transcript"].groupby("company_id"):
        rows = docs[docs.company_id == mine.company_id.iloc[0]]
        start = time.perf_counter()
        got = section.build_filings(rows, read, AS_OF)
        assert time.perf_counter() - start < 10  # 3 s on an idle machine; this one is shared
        for q in got.quotes:
            assert find_quote(read(q.path), q.text) == q.page
        done += bool(got.quotes)
        if done >= PICK:
            break
    assert done
