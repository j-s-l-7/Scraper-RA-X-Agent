"""The new sections on real companies, with a few numbers recomputed by SQL that shares no code with them."""

from __future__ import annotations

from datetime import timedelta

import pytest

from ideation.agents import base as agent_base
from ideation.agents.context import load_context
from ideation.agents.dossier import build_dossier
from ideation.agents.render import section_md
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.lake.queries import NamedQuery

pytestmark = pytest.mark.lake
SYMBOLS = ("RELIANCE", "HAVELLS", "CRIZAC")
NEW = ("expectations", "insiders", "derivatives")

CONSENSUS = NamedQuery("t_consensus", """
    select e.value::float8 as v from equity.analyst_estimate e where e.company_id = %(id)s and e.estimate_type = 'eps'
      and e.period = '+1y' and e.field = 'avg' and e.as_of <= %(day)s order by e.as_of desc limit 1""",
    sources=("equity.analyst_estimate",))  # fmt: skip
FUTURES_OI = NamedQuery("t_oi", """
    select date, sum(oi)::float8 as oi from equity.fo_bhav where symbol = %(symbol)s and instrument = 'STF'
      and date <= %(day)s group by date order by date desc limit 1""", sources=("equity.fo_bhav",))  # fmt: skip


def test_new_sections_against_direct_sql(settings) -> None:
    try:
        base = agent_base.load(settings)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    ids = {str(s): int(i) for i, s in base.table["symbol"].items()}
    today = base.as_of + timedelta(days=2)
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        ctx = load_context(ses, settings, base, [ids[s] for s in SYMBOLS], today)
        for symbol in SYMBOLS:
            d = build_dossier(ctx, ids[symbol])
            for name in NEW:
                text = section_md(d.sections[name], d)
                assert "{" not in text and " nan" not in text
                assert all(g.reason for g in d.sections[name].gaps)
            if (v := d.get("expectations.eps_fy1")) is not None:
                want = ses.copy_arrow(CONSENSUS, {"id": d.company_id, "day": today}).to_pandas()
                assert v == pytest.approx(want["v"].iloc[0])
            if (v := d.get("derivatives.oi")) is not None:
                want = ses.copy_arrow(FUTURES_OI, {"symbol": symbol, "day": d.as_of}).to_pandas()
                assert v == pytest.approx(want["oi"].iloc[0])
            bought = d.get("insiders.bought")
            assert bought is None or bought < 1000  # HAVELLS: a Rs 28,000 cr transfer is not buying
