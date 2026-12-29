"""The report on the stored ten-lakh book: it renders whole, with no hole printed as a number."""

from __future__ import annotations

import re
import time

import pytest

from ideation.agents import base as agent_base
from ideation.agents.facts import Dossier
from ideation.agents.render import section_md
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.portfolio.config import load_costs, load_profiles
from ideation.risk.cli import load_bench, stored_book
from ideation.risk.section import limits, risk_section

pytestmark = pytest.mark.lake


def test_stored_book_renders(settings) -> None:
    cfg = load_profiles()
    try:
        base = agent_base.load(settings)
        with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
            book = stored_book(ses, 1_000_000, cfg["default_profile"])
            bench = load_bench(ses)
    except (FileNotFoundError, LookupError) as exc:
        pytest.skip(str(exc))
    start = time.perf_counter()
    s = risk_section(book, base, bench, limits(cfg), load_costs())
    assert time.perf_counter() - start < 10
    doc = Dossier(0, "BOOK", book.name, base.as_of)
    doc.put(s)
    text = section_md(s, doc)
    assert not re.search(r"\bnan\b|\bn/a\b", text)
    # table_md blanks "n/a", so look at the cells as well
    assert not [(t.name, row) for t in s.tables for row in t.cells() if "n/a" in row or "nan" in row]
    assert {"summary", "limits", "losses", "drawdown", "windows", "crises", "liquidity"} <= {t.name for t in s.tables}
    assert s.get("names") == len(book.weights)
