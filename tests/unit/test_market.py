"""The market section on small invented frames: the arithmetic by hand, the stale flags and every summary rule."""

import re
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ideation.agents.facts import PLACEHOLDER, Dossier, Fact, Section
from ideation.agents.render import dossier_md
from ideation.market import build as B
from ideation.market import data as D

AS_OF = date(2026, 12, 24)
SESSIONS = np.array(
    [d.date() for d in pd.bdate_range(end=AS_OF, periods=300)], dtype="datetime64[D]"
)  # business days: enough for every window
N = 40
GROUPS = ("Capital Goods", "Healthcare")
QUARTERS = [date(2025, 6, 30), date(2025, 9, 30), date(2026, 6, 30), date(2026, 9, 30)]


def day(i: int) -> date:
    return SESSIONS[i].item()


def panel(px: np.ndarray, mcap=None) -> B.Panel:
    n = px.shape[1]
    sessions = SESSIONS[-len(px) :]
    filled = pd.DataFrame(px).ffill(limit=5).to_numpy()
    buckets = B.size_buckets(pd.Series(np.arange(n, 0, -1) if mcap is None else mcap)).to_numpy()
    return B.Panel(sessions, np.arange(n), px, filled, buckets)


# ── arithmetic ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_breadth_counts_only_companies_that_traded_enough():
    """Ten rising, two falling, and one rising that missed a third of the last 200 days."""
    t = np.arange(260, dtype=float)
    px = np.column_stack([*[100 + t] * 10, *[500 - t] * 2, 100 + t])
    px[-200:-130, 12] = np.nan  # 70 of 200 sessions missing
    b = B.breadth_measures(panel(px), np.full(260, 1000.0))
    stats = B.breadth_stats(b, np.ones(13, dtype=bool))
    assert stats["n"] == 12
    assert stats["above_200"] == pytest.approx(10 / 12 * 100)
    assert stats["above_50"] == pytest.approx(11 / 13 * 100)  # it traded through the last 50 sessions
    assert (stats["highs_20"], stats["lows_20"]) == (10, 2)
    assert stats["ad_20"] == pytest.approx(11 / 2)  # 11 companies up every day, 2 down every day


def test_median_and_share_need_eight_companies():
    assert np.isnan(B.median(np.arange(7.0)))
    assert B.median(np.arange(8.0)) == 3.5
    assert np.isnan(B.share(np.array([1.0] * 7 + [np.nan])))
    assert B.share(np.array([1.0] * 4 + [0.0] * 4 + [np.nan])) == 50.0


def test_return_against_the_index_and_share_beating():
    t = np.arange(260)
    px = np.column_stack([100.0 * 1.001**t] * 6 + [np.full(260, 100.0)] * 4)
    b = B.breadth_measures(panel(px), np.full(260, 1000.0))  # a flat index
    stats = B.breadth_stats(b, np.ones(10, dtype=bool))
    assert stats["rel_1m"] == pytest.approx((1.001**21 - 1) * 100)
    assert stats["beat_1m"] == 60.0


def test_size_buckets_by_market_value_rank():
    out = B.size_buckets(pd.Series(np.arange(600, 0, -1.0)))
    assert out.value_counts().to_dict() == {"rest": 100, "small": 250, "mid": 150, "large": 100}
    assert (out.iloc[99], out.iloc[100], out.iloc[250], out.iloc[500]) == ("large", "mid", "small", "rest")
    assert B.size_buckets(pd.Series([np.nan, 5.0])).tolist() == ["", "large"]


def daily_frame(days, total=10.0):
    rows = []
    for d in days:
        rows += [(d, "Sub-total", total), (d, "Stock Exchange", total - 4), (d, "Primary market & others", 4.0)]
    return pd.DataFrame(rows, columns=["date", "route", "net_cr"])


def test_daily_flows_use_the_price_sessions_and_never_add_the_subtotal_twice():
    days = [day(-i) for i in (1, 2, 4)] + [day(-30)]  # three of the last five sessions, one older
    sums, have = B.daily_flows(daily_frame(days), SESSIONS, 5)
    assert have == 3
    assert sums == {"total": 30.0, "exchange": 18.0, "primary": 12.0}
    sums, have = B.daily_flows(daily_frame(days), SESSIONS, 20)
    assert (sums, have) == ({}, 3)  # under half of the sessions reported: no sum


def sector_frame(reports: dict, prev: dict | None = None):
    rows = []
    for d, value in reports.items():
        rows += [(d, "Healthcare", "net_curr", value), (d, "Sovereign", "net_curr", 999.0)]
    for d, value in (prev or {}).items():
        rows.append((d, "Healthcare", "net_prev", value))
    return pd.DataFrame(rows, columns=["report_date", "sector", "measure", "inr_cr"])


def test_missing_fortnight_is_recovered_from_the_next_report():
    f = sector_frame({date(2026, 5, 31): 1.0, date(2026, 7, 15): 3.0}, {date(2026, 7, 15): 2.0})
    got = B.fortnight_totals(f)
    assert got.to_dict() == {date(2026, 5, 31): 1.0, date(2026, 6, 30): 2.0, date(2026, 7, 15): 3.0}


def test_flow_totals_over_three_months_and_the_year():
    ends = B.half_month_ends(date(2025, 12, 31), date(2026, 12, 15))
    assert len(ends) == 23 and ends[0] == date(2026, 1, 15) and ends[-1] == date(2026, 12, 15)
    reports = {d: float(i) for i, d in enumerate(ends, 1)}
    del reports[date(2026, 6, 15)]
    s = B.flows_section(panel(np.full((300, 8), 1.0)), D.MarketData(fpi_sector=sector_frame(reports)), AS_OF)
    assert s.get("m3") == sum(range(18, 24))
    assert s.get("ytd") == sum(range(1, 24)) - 11  # 15 June is the eleventh fortnight
    assert (s.get("ytd_have"), s.get("ytd_of")) == (22, 23)
    assert s.get("fortnight") == 23.0


def valuation_table(profit, mcap):
    return pd.DataFrame({"np_ttm": profit, "mcap": mcap, "pb": 2.0})


def test_aggregate_pe_counts_the_losses():
    v = B.valuation_stats(valuation_table([10.0] * 6 + [1.0] + [-20.0], [100.0] * 6 + [100.0] + [100.0]))
    assert v["agg_pe"] == pytest.approx(800 / 41)
    assert v["loss"] == pytest.approx(12.5)
    assert np.isnan(v["median_pe"])  # seven profitable companies are too few
    assert np.isnan(B.valuation_stats(valuation_table([-1.0] * 8, [10.0] * 8))["agg_pe"])


def facts_frame(rows):
    return pd.DataFrame(rows, columns=["company_id", "kind", "alias", "period_end", "value"])


def test_growth_from_a_loss_is_absent_and_one_offs_are_left_out():
    rows = []
    for cid, np_old, np_new in ((1, -5.0, 5.0), (2, 10.0, 15.0)):
        for end, rev, p, ebitda in ((QUARTERS[1], 100.0, np_old, 10.0), (QUARTERS[3], 120.0, np_new, 18.0)):
            rows += [(cid, "Q", "rev", end, rev), (cid, "Q", "np", end, p), (cid, "Q", "ebitda", end, ebitda)]
    rows += [(2, "Q", "np_pe", QUARTERS[3], 12.0)]  # reported 15, of which 3 was a one-off
    q = B.quarterly(facts_frame(rows))
    m = B.quarter_metrics(q, pd.Index([1, 2]), pd.Series({1: False, 2: True}), B.ym_of(QUARTERS[3]))
    assert np.isnan(m.loc[1, "np_g"]) and m.loc[1, "np_up"] == 1.0
    assert m.loc[2, "np_g"] == pytest.approx(20.0)
    assert m.loc[1, "rev_g"] == pytest.approx(20.0)
    assert m.loc[1, "margin_bp"] == pytest.approx(500.0)
    assert np.isnan(m.loc[2, "margin_bp"])  # a lender
    assert B.month_end(B.ym_of(QUARTERS[3]) - 3) == date(2026, 6, 30)


def test_percentile_over_three_years():
    days = pd.Series([AS_OF - timedelta(days=i) for i in range(999, -1, -1)])
    assert B.percentile(pd.Series(np.arange(1000.0)), days, AS_OF) == 100.0
    assert B.percentile(pd.Series(np.arange(999.0, -1, -1)), days, AS_OF) == pytest.approx(1 / 1000 * 100)
    assert np.isnan(B.percentile(pd.Series(np.arange(100.0)), days.iloc[-100:].reset_index(drop=True), AS_OF))


def test_latest_call_is_compared_with_the_company_previous_one():
    rows = [
        (1, date(2026, 8, 1), date(2026, 8, 3), 0.2),
        (1, date(2026, 11, 1), date(2026, 11, 3), 0.5),
        (2, date(2026, 5, 1), date(2026, 5, 3), 0.1),  # no call in the window
        (3, date(2026, 11, 1), date(2027, 1, 3), 0.9),  # not yet available
    ]
    tone = pd.DataFrame(
        [(c, "concall_transcript", d, f, f, True, t, t) for c, d, f, t in rows], columns=list(D.TONE_COLUMNS)
    )
    got = B.recent_calls(tone, AS_OF)
    assert got["company_id"].tolist() == [1]
    assert got["d_tone"].iloc[0] == pytest.approx(0.3)


def test_calendar_keeps_the_earliest_date_per_company_inside_the_window():
    table = pd.DataFrame({"symbol": ["AAA", "BBB"], "name": ["A", "B"], "mcap": [5.0, 9.0]}, index=[1, 2])
    events = pd.DataFrame(
        {"company_id": [1, 1, 2], "event_date": [date(2027, 1, 4), date(2027, 1, 3), date(2027, 2, 1)]}
    )
    got = B.upcoming(events, table, "event_date", AS_OF, AS_OF + timedelta(days=14))
    assert got[["symbol", "event_date"]].values.tolist() == [["AAA", date(2027, 1, 3)]]


# ── a whole invented market ──────────────────────────────────────────────────────────────────────────────────────
def invented_base(as_of=AS_OF):
    rng = np.random.default_rng(7)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, N)), axis=0))
    ids = np.arange(1, N + 1)
    table = pd.DataFrame(
        {
            "symbol": [f"SYM{i}" for i in ids],
            "name": [f"Invented {i}" for i in ids],
            "industry_group": [GROUPS[i % 2] for i in ids],
            "mcap": 1000.0 + ids * 10,
            "adv20": 5.0,
            "np_ttm": np.where(ids % 9 == 0, -5.0, 50.0),
            "pb": 2.5,
            "pe": 20.0,
            "close": px[-1],
            "lender": False,
            "q_end": QUARTERS[3],
            "ret_1m": rng.normal(0, 5, N),
            "ret_3m": rng.normal(0, 9, N),
            "ret_12m": rng.normal(0, 20, N),
        },
        index=pd.Index(ids, name="company_id"),
    )
    rows = []
    for cid in ids:
        for end in QUARTERS:
            k = 1 + QUARTERS.index(end) * 0.1
            rows += [(cid, "Q", "rev", end, 100 * k), (cid, "Q", "np", end, 10 * k), (cid, "Q", "ebitda", end, 20 * k)]
    prices = SimpleNamespace(px=px, sessions=SESSIONS, company_ids=ids)
    return SimpleNamespace(as_of=as_of, table=table, prices=prices, facts=facts_frame(rows))


def invented_data():
    days = [d.date() for d in pd.bdate_range(end=AS_OF, periods=800)]
    codes = [*D.BENCHMARKS, *D.SECTOR_INDICES, *D.RATE_CODES]
    series = pd.DataFrame(
        [(c, d, 100.0 + i * 0.05 + (i % 7)) for c in codes for i, d in enumerate(days)],
        columns=["code", "date", "value"],
    )
    months = [date(y, m, 1) for y in (2025, 2026) for m in range(1, 13) if (y, m) <= (2026, 4)]
    monthly = pd.DataFrame(
        [(c, d, 100.0 + i) for c in (D.CPI, D.IIP, D.WPI) for i, d in enumerate(months)],
        columns=["code", "period", "value"],
    )
    metrics = {"n500_ma200_gap": 0.02, "n500_ma200_slope_63d": -0.01, "vix": 15.0, "vix_pct_3y": 70.0}
    labels = {"trend": "Transition", "vol": "Stressed", "breadth": "Neutral"}
    regime = pd.DataFrame(
        [
            (day(-20), 2, metrics | {"pct_above_200dma": 50.0}, labels),
            (day(-40), 1, metrics, labels | {"vol": "Calm"}),
        ],
        columns=["as_of", "run_id", "metrics", "labels"],
    )
    rotation = pd.DataFrame(
        [(g, 101.0, 99.0, q, 20, day(-20), 2) for g, q in zip(GROUPS, ("Leading", "Lagging"), strict=True)],
        columns=["group_code", "rs_ratio", "rs_mom", "quadrant", "n_members", "as_of", "run_id"],
    )
    ends = B.half_month_ends(date(2025, 12, 31), date(2026, 12, 15))
    sector = pd.DataFrame(
        [
            (d, s, "net_curr", v)
            for d in ends
            for s, v in (("Healthcare", 500.0), ("Capital Goods", -200.0), ("Others", 1.0))
        ],
        columns=["report_date", "sector", "measure", "inr_cr"],
    )
    tone = []
    for cid in range(1, N + 1):
        for d, value in ((date(2026, 8, 1), 0.3), (date(2026, 11, 1), 0.3 + (0.1 if cid % 2 else -0.1))):
            tone.append((cid, "concall_transcript", d, d, d, True, value, value))
    return D.MarketData(
        series=series,
        monthly=monthly,
        regime=regime,
        rotation=rotation,
        fpi_daily=daily_frame([day(-i) for i in range(1, 21)], 900.0),
        fpi_sector=sector,
        earnings=pd.DataFrame({"company_id": [N, N - 1], "event_date": [date(2027, 1, 4), date(2027, 1, 20)]}),
        dividends=pd.DataFrame({"company_id": [N], "ex_date": [date(2027, 1, 5)], "value": [2.0]}),
        tone=pd.DataFrame(tone, columns=list(D.TONE_COLUMNS)),
    )


ALLOWED = ("Nifty Next 50", "Nifty 500", "Nifty 50", "Midcap 50", "200-day", "50-day", "52-week", "10-year", "3 months",
           "3-month", "12 months", "20 sessions", "5-session", "20-session", "5 sessions", "100 days")  # fmt: skip


def typed_digits(template: str) -> str:
    text = PLACEHOLDER.sub("", template)
    for name in ALLOWED:
        text = text.replace(name, "")
    return "".join(re.findall(r"\d", text))


SECTIONS = ["summary", "indices", "regime", "breadth", "flows", "rates", "sectors", "results", "tone",
            "valuation", "calendar"]  # fmt: skip


def check_renders(d: Dossier) -> str:
    md = dossier_md(d)
    assert not re.search(r"\bnan\b|\bn/a\b|\bNaN\b|\bNone\b|\bNaT\b", md)
    assert all(f.source and f.as_of for f in d.facts())
    for s in d.sections.values():
        for line in s.lines:
            assert not typed_digits(line), line
    return md


def test_whole_market_renders_every_section_and_template():
    d = B.build_market(invented_base(), invented_data())
    assert list(d.sections) == SECTIONS
    check_renders(d)
    assert d.get("breadth.above_200") is not None
    assert d.get("results.np_up") == 100.0 and d.get("results.prev_np_g") == pytest.approx(20.0)
    assert d.get("regime.changes") == "vol from Calm to Stressed"
    assert d.get("flows.s20_exchange") == pytest.approx(896.0 * 20)
    assert d.get("tone.improving") == "Healthcare" and d.get("tone.worsening") == "Capital Goods"
    assert d.get("calendar.results") == 1 and d.get("calendar.dividends") == 1
    assert len(d.sections["summary"].lines) <= B.T["max_sentences"]


@pytest.mark.parametrize("name", list(vars(D.MarketData())))
def test_each_missing_input_gives_gaps_not_a_crash(name):
    data = invented_data()
    setattr(data, name, getattr(D.MarketData(), name))
    d = B.build_market(invented_base(), data)
    assert list(d.sections) == SECTIONS
    check_renders(d)


def test_nothing_at_all_still_renders():
    d = B.build_market(invented_base(), D.MarketData())
    check_renders(d)
    assert d.gaps()


def test_old_inputs_are_flagged_and_current_ones_are_not():
    d = B.build_market(invented_base(), invented_data())
    assert d.fact("regime.vol").note.startswith("stale")
    assert d.fact("sectors.rotation_date").note.startswith("stale")
    assert d.fact("rates.cpi").note.startswith("stale")
    assert d.fact("indices.n50_close").note == ""
    assert d.fact("flows.s20_total").note == ""
    late = B.build_market(invented_base(AS_OF + timedelta(days=45)), invented_data())
    assert late.fact("flows.fortnight").note.startswith("stale")
    assert late.fact("rates.vix").note.startswith("stale")
    assert B.stale_note(5, 5, "sessions") == "" and B.stale_note(6, 5, "sessions") == "stale: 6 sessions old"


# ── summary rules ────────────────────────────────────────────────────────────────────────────────────────────────
def with_facts(values: dict, note: str = "") -> Dossier:
    d = Dossier(0, "MARKET", "Indian market", AS_OF)
    for key, value in values.items():
        name = key.split(".")[0]
        s = d.sections.setdefault(name, Section(name, name))
        unit = "text" if isinstance(value, str) else "ratio"
        s.facts.append(Fact(key, key, value, unit, AS_OF, "test", note))
    return d


FLOW = {"flows.s20_days": 20, "flows.s20_exchange": 6000.0, "flows.m3": 100.0}
SPLIT = {"breadth.above_200": 32.0, "breadth.above_200_large": 63.0, "breadth.above_200_rest": 27.0}
LOWS = {"breadth.highs_20": 100, "breadth.lows_20": 200, "breadth.highs_20_large": 27, "breadth.lows_20_large": 3}
CASES = [
    (B.rule_trend, {"regime.now_trend": "Down", "regime.now_gap": -3.0}, "trend is down"),
    (B.rule_trend, {"regime.now_trend": "Up", "regime.now_gap": 3.0}, "trend is up"),
    (B.rule_trend, {"regime.now_trend": "Transition", "regime.now_gap": 3.0}, None),
    (B.rule_breadth, {"breadth.above_200": 15.0}, "washed-out"),
    (B.rule_breadth, {"breadth.above_200": 35.0}, "downtrends"),
    (B.rule_breadth, {"breadth.above_200": 85.0}, "stretched"),
    (B.rule_breadth, {"breadth.above_200": 70.0}, "broad"),
    (B.rule_breadth, {"breadth.above_200": 50.0}, None),
    (B.rule_breadth, SPLIT, "mainly in smaller companies"),
    (B.rule_breadth, SPLIT | {"breadth.above_200_large": 27.0, "breadth.above_200_rest": 63.0}, "large companies"),
    (B.rule_breadth, SPLIT | {"breadth.above_200_large": 40.0}, "most are in downtrends"),
    (B.rule_divergence, {"breadth.rel_3m": -5.0}, "narrower"),
    (B.rule_divergence, {"breadth.rel_3m": -5.0, "breadth.rel_3m_large": -1.0}, "among smaller companies"),
    (B.rule_divergence, {"breadth.rel_3m": -5.0, "breadth.rel_3m_large": -4.0}, "most holdings"),
    (B.rule_divergence, {"breadth.rel_3m": 5.0}, "beat"),
    (B.rule_divergence, {"breadth.rel_3m": 1.0}, None),
    (B.rule_highs_lows, {"breadth.highs_20": 100, "breadth.lows_20": 151}, "outnumber"),
    (B.rule_highs_lows, {"breadth.highs_20": 100, "breadth.lows_20": 150}, None),
    (B.rule_highs_lows, LOWS, "not among the largest"),
    (B.rule_highs_lows, LOWS | {"breadth.lows_20_large": 40}, "buying companies at their lows"),
    (B.rule_volatility, {"rates.vix": 30.0, "rates.vix_pct": 50.0, "breadth.above_50": 60.0}, "high"),
    (B.rule_volatility, {"rates.vix": 11.0, "rates.vix_pct": 20.0, "breadth.above_50": 30.0}, "calm"),
    (B.rule_volatility, {"rates.vix": 11.0, "rates.vix_pct": 20.0, "breadth.above_50": 60.0}, None),
    (B.rule_flows, FLOW, "foreign buying has been supporting"),
    (B.rule_flows, FLOW | {"flows.s5_exchange": -100.0}, "ran the other way"),
    (B.rule_flows, FLOW | {"flows.m3": -100.0}, "turned up"),
    (B.rule_flows, FLOW | {"flows.s20_exchange": -6000.0}, "turned down"),
    (B.rule_flows, FLOW | {"flows.s20_exchange": -6000.0, "flows.m3": -1.0}, "sustained foreign selling"),
    (B.rule_flows, FLOW | {"flows.s20_exchange": 4000.0}, None),
    (B.rule_sectors, {"sectors.crowded": "A", "sectors.washed": "B"}, "crowding"),
    (B.rule_sectors, {"sectors.crowded": "A"}, "chase"),
    (B.rule_sectors, {"sectors.washed": "B"}, "cheapness"),
    (B.rule_sectors, {"sectors.best_name": "A"}, None),
    (B.rule_earnings, {"results.np_up_change": 6.0, "results.np_up": 60.0}, "improved"),
    (B.rule_earnings, {"results.np_up_change": -6.0, "results.np_up": 50.0}, "weakened"),
    (B.rule_earnings, {"results.np_up_change": 2.0, "results.np_up": 60.0}, None),
    (B.rule_valuation, {"valuation.high_pe": 30.0, "valuation.pe_mark": 50.0}, "disappointment"),
    (B.rule_valuation, {"valuation.high_pe": 10.0, "valuation.pe_mark": 50.0}, None),
    (B.rule_macro, {"rates.wti_3m": 25.0}, "Crude"),
    (B.rule_macro, {"rates.wti_3m": 1.0, "rates.inr_3m": 3.0}, "rupee weakened"),
    (B.rule_macro, {"rates.wti_3m": 1.0, "rates.inr_3m": -3.0}, None),
]


@pytest.mark.parametrize(("rule", "values", "expect"), CASES)
def test_summary_rule(rule, values, expect):
    d = with_facts(values)
    text = rule(d)
    if expect is None:
        assert text is None
        return
    assert expect in text
    assert not typed_digits(text)
    d.render(text)  # every placeholder exists
    assert rule(with_facts(values, "stale: old")) is None


def test_every_rule_is_exercised():
    assert {c[0] for c in CASES} == set(B.RULES)


def test_summary_says_so_when_nothing_triggers():
    assert B.summary_section(with_facts({"breadth.above_200": 50.0})).lines == [B.QUIET]


def test_filing_date_after_the_file_was_written_is_not_believed():
    rows = [(1, date(2026, 10, 1), date(2026, 12, 11)), (2, date(2026, 10, 1), date(2026, 10, 30))]
    frame = pd.DataFrame(
        [(c, "concall_transcript", d, f, f + timedelta(days=1), True, 0.5, 0.0) for c, d, f in rows],
        columns=list(D.TONE_COLUMNS),
    )
    got = D.drop_impossible_dates(frame, date(2026, 11, 6))
    assert pd.isna(got["filed_date"].iloc[0]) and got["available_from"].iloc[0] == date(2026, 11, 1)
    assert got["filed_date"].iloc[1] == date(2026, 10, 30)


def test_current_narrow_rally_and_macro_tags():
    data = D.MarketData(series=invented_data().series)
    p = panel(np.full((300, 8), 1.0))
    s = B.regime_section(p, data, (50.0, -15.0), AS_OF)
    assert s.get("now_narrow_rally") == "yes"  # the invented index rises and is 15 points ahead of the median stock
    assert B.regime_section(p, data, (50.0, -5.0), AS_OF).get("now_narrow_rally") == "no"
    assert s.get("now_macro") == "none"


def test_quarter_ends_from_disk_timestamps_compare_as_dates():
    table = pd.DataFrame({"q_end": pd.to_datetime(["2026-09-30", "2026-09-30", "2026-06-30", None])})
    assert B.latest_quarter(table) == date(2026, 9, 30)
