"""The real market section: every section present, renders cleanly, facts sourced, and the table's growth reproduced."""

import re

import numpy as np
import pytest

from ideation.agents import base as research
from ideation.agents.render import dossier_md
from ideation.config import get_settings
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.market import build as B
from ideation.market.data import load_market


@pytest.fixture(scope="module")
def built():
    settings = get_settings()
    base = research.load(settings)
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        data = load_market(ses, settings, base)
    return base, B.build_market(base, data)


def test_every_section_renders_with_sourced_facts(built):
    _, d = built
    assert list(d.sections) == ["summary", "indices", "regime", "breadth", "flows", "rates", "sectors", "results",
                                "tone", "valuation", "calendar"]  # fmt: skip
    md = dossier_md(d)
    assert not re.search(r"\bnan\b|\bn/a\b|\bNaN\b|\bNone\b|\bNaT\b", md)
    assert all(f.source and f.as_of and f.as_of <= d.as_of for f in d.facts() if f.key not in ("calendar.until", "tone.built"))  # noqa: E501
    assert d.get("breadth.n") > 1000
    assert d.get("indices.n50_close") > 0


def test_quarter_figures_match_the_base_table(built):
    """The results section recomputes growth from statements; it must agree with the table's own latest quarter."""
    base, _ = built
    end = B.latest_quarter(base.table)
    ids = base.table.index[B.quarter_ends(base.table) == end]
    mine = B.quarter_metrics(B.quarterly(base.facts), ids, base.table["lender"], B.ym_of(end))
    for column, theirs in (("rev_g", "rev_yoy"), ("np_g", "np_yoy")):
        both = mine[column].notna() & base.table.loc[ids, theirs].notna()
        assert both.sum() > 1000
        assert np.allclose(mine.loc[both, column], base.table.loc[ids, theirs][both])
