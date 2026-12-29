"""Whole dossiers on real companies, with their numbers recomputed by SQL that shares no code with the dossier."""

from __future__ import annotations

import re
from datetime import timedelta

import pytest

from ideation.agents import base as agent_base
from ideation.agents.context import load_context
from ideation.agents.dossier import build_dossier
from ideation.agents.facts import Dossier
from ideation.agents.render import dossier_md
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.lake.queries import NamedQuery

pytestmark = pytest.mark.lake
SYMBOLS = ("RELIANCE", "TCS", "HDFCBANK", "TALBROAUTO", "MOIL")

LINES = NamedQuery("t_lines", """
    select f.period_end, f.value::float8 as v from equity.financial_fact f join equity.metric m using (metric_id)
    where f.company_id = %(id)s and f.basis = %(basis)s and f.period_type = %(kind)s and m.section = %(section)s
      and m.name = %(name)s order by f.period_end desc limit 8""", sources=("equity.financial_fact",))  # fmt: skip
CLOSES = NamedQuery("t_closes", """
    select date, close::float8 as c, turnover_lacs::float8 / 100 as cr from equity.nse_bhav_full
    where symbol = %(symbol)s and series = 'EQ' and date <= %(day)s order by date desc limit 25""",
    sources=("equity.nse_bhav_full",))  # fmt: skip
MEDIAN = NamedQuery("t_median", """
    select percentile_cont(0.5) within group (order by pe)::float8 as m from equity.valuation_history
    where company_id = %(id)s and basis = %(basis)s and obs_date >= %(since)s and pe is not null""",
    sources=("equity.valuation_history",))  # fmt: skip
PROMOTER = NamedQuery("t_promoter", """
    select value::float8 as v from equity.shareholding where company_id = %(id)s and category ilike 'promoter%%'
      and frequency ilike 'q%%' and period_end <= %(day)s order by period_end desc limit 1""",
    sources=("equity.shareholding",))  # fmt: skip


@pytest.fixture(scope="module")
def built(settings) -> dict[str, Dossier]:
    try:
        base = agent_base.load(settings)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    ids = {str(s): int(i) for i, s in base.table["symbol"].items()}
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        ctx = load_context(ses, settings, base, [ids[s] for s in SYMBOLS], base.as_of + timedelta(days=5))
        out = {s: build_dossier(ctx, ids[s]) for s in SYMBOLS}
        for s, d in out.items():
            basis = {"consolidated": "C", "standalone": "S"}[d.get("data.basis")]

            def q(query: NamedQuery, **p):
                return ses.copy_arrow(query, p).to_pandas()

            def line(name: str, kind: str, section: str):
                return q(LINES, id=d.company_id, basis=basis, kind=kind, section=section, name=name)["v"].tolist()  # noqa: B023

            d.meta["sales"] = line("Sales", "Q", "quarters") or line("Revenue", "Q", "quarters")
            d.meta["sales_y"] = line("Sales", "A", "profit-loss") or line("Revenue", "A", "profit-loss")
            d.meta["closes"] = q(CLOSES, symbol=s, day=d.as_of)
            since = d.as_of - timedelta(days=5 * 365)
            d.meta["pe_median"] = q(MEDIAN, id=d.company_id, basis=basis, since=since)["m"].iloc[0]
            d.meta["promoter"] = q(PROMOTER, id=d.company_id, day=d.as_of)["v"].tolist()
    return out


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_numbers_equal_direct_sql(built, symbol: str) -> None:
    d = built[symbol]
    sales, years, px = d.meta["sales"], d.meta["sales_y"], d.meta["closes"]
    assert d.get("gr.rev_yoy") == pytest.approx(100 * (sales[0] / sales[4] - 1), abs=0.01)
    assert d.get("gr.rev_cagr5") == pytest.approx(100 * ((years[0] / years[5]) ** 0.2 - 1), abs=0.01)
    assert d.get("thesis.rev_bar") == pytest.approx(sales[3])
    assert d.get("snap.price") == pytest.approx(px["c"].iloc[0])
    assert d.get("liq.adv20") == pytest.approx(px["cr"].iloc[:20].mean(), rel=0.01)
    assert 10 <= d.get("thesis.stop_pct") <= 20
    assert d.get("thesis.stop") == pytest.approx((1 - d.get("thesis.stop_pct") / 100) * px["c"].iloc[0])
    assert d.get("val.pe_median") == pytest.approx(d.meta["pe_median"], rel=0.005)
    if d.get("own.prom") is not None:
        assert d.get("own.prom") == pytest.approx(d.meta["promoter"][0], abs=0.01)


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_dossier_renders_without_holes(built, symbol: str) -> None:
    d = built[symbol]
    text = dossier_md(d)
    assert not re.search(r"\bnan\b|\bNone\b|\{|\}|n/a", text.partition("## Announcements")[0])
    assert d.get("thesis.verdict") in {"favourable", "mixed", "cautious"}
    assert ("bank" in d.sections) == (symbol == "HDFCBANK")
    assert d.gaps() == [g for g in d.gaps() if g.reason]


def test_business_mode_leaves_prices_out_of_the_verdict(built, settings) -> None:
    from ideation.agents.dossier import PRICES, shown

    base = agent_base.load(settings)
    i = built["TCS"].company_id
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        d = build_dossier(load_context(ses, settings, base, [i], base.as_of), i, mode="business")
    assert not {s.name for s in shown(d)} & set(PRICES)
    assert not any("{val." in x or "{tech." in x or "{model." in x for x in d.sections["thesis"].lines)
