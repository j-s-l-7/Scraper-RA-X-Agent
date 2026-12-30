# ruff: noqa: E501
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ideation.agents.funds import is_scheme, small_cap_house
from ideation.agents.stops import HIGH, LOW, SINCE, TIGHT, WIDE, distance, level
from ideation.swarm import book as B
from ideation.swarm import look as L
from ideation.weekly.policy import View


def view(**kw):
    return View(**({"rank": {"1Y": 0.5, "3M": 0.95}, "verdict": "mixed", "close": 100.0, "stop": 85.0} | kw))


def name(i=1, rank=0.95, size=0, group="g", away=0.15, schemes=2, above50=True, houses=2, cyclical=False, crowd=(), says=("", ""), **kw):
    return B.Name(i, f"S{i:03d}", rank, size, group, away, view(**{"verdict": "favourable", **kw}), above50, schemes, houses, cyclical, crowd, says)


def held(i=1, weight=0.10, gain=0.0, rested=True, verdict="mixed"):
    return B.Held(i, f"S{i:03d}", "2026-12-30", weight, gain, {"stop_pct": 0.15, "verdict": verdict}, rested)


def one(h, n, low=0):
    return B.decide({n.company_id: n}, [h], {n.company_id: low})[0]


# ── stops ───────────────────────────────────────────────────────────────────────────────────────────────────────
def prices(closes, start="2026-12-29"):
    before = pd.Series(100.0, index=pd.bdate_range(end="2026-12-28", periods=200))
    return pd.concat([before, pd.Series(closes, index=pd.bdate_range(start, periods=len(closes)), dtype=float)])


def test_distance_is_a_fraction_between_ten_and_twenty_percent():
    rng = np.random.default_rng(0)
    wild, calm = (pd.Series(100 * np.exp(np.cumsum(rng.normal(0, s, 200)))) for s in (0.05, 0.001))
    assert (distance(wild), distance(calm), distance(calm.iloc[:20])) == (HIGH, LOW, HIGH)


def test_trouble_at_the_company_tightens_and_a_market_fall_widens():
    px, issued = prices([100, 88]), date(2026, 12, 28)
    market = pd.Series([1.0, 0.92], index=px.index[-2:])
    assert issued >= SINCE
    assert level(px, issued, 0.15)[:2] == pytest.approx((85, 0.15))
    assert level(px, issued, 0.15, cautious=True, market=market)[1:] == (LOW, TIGHT)
    assert level(px, issued, 0.15, market=market)[1:] == (HIGH, WIDE)
    assert level(px, issued, 0.15, market=market * 0 + 1)[1] == 0.15


def test_the_stop_is_measured_from_the_first_close_after_the_call_or_the_price_paid():
    px = prices([120, 119])
    assert level(px, date(2026, 12, 28), 0.10)[0] == pytest.approx(108)
    assert level(px, date(2026, 12, 28), 0.10, paid=(date(2026, 12, 29), 110.0))[0] == pytest.approx(99)


# ── decisions on a holding ──────────────────────────────────────────────────────────────────────────────────────
def test_stop_and_broken_case_sell_everything():
    assert one(held(), name(close=84.0)).action == "EXIT"
    bad = dict(verdict="cautious", downtrend=True, against=("sales are shrinking",))
    assert one(held(), name(**bad)).action == "EXIT"
    assert one(held(verdict="cautious"), name(**bad)).action != "EXIT"  # it was already cautious when bought


def test_a_low_rank_sells_only_when_it_lasts():
    assert one(held(), name(rank=0.5), low=1).action == "HOLD"
    assert one(held(), name(rank=0.5), low=B.PATIENCE).action == "EXIT"


def test_evidence_turning_cautious_halves_the_holding():
    o = one(held(weight=0.10), name(verdict="cautious"))
    assert (o.action, o.target) == ("TRIM", pytest.approx(0.05))


def test_a_gain_of_fifteen_percent_is_a_review_and_not_a_sale():
    assert one(held(gain=0.2), name(rank=0.95)).action == "HOLD"
    assert one(held(gain=0.2), name(rank=0.8)).action == "TRIM"


def test_more_is_bought_only_when_everything_agrees():
    good = name(verdict="favourable")
    assert one(held(weight=0.05), good).action == "ADD"
    assert one(held(weight=0.05, rested=False), good).action == "HOLD"
    assert one(held(weight=0.05), name(verdict="favourable", rank=0.85)).action == "HOLD"
    assert one(held(weight=0.05), name(verdict="favourable", close=88.0)).action == "HOLD"  # near its stop
    assert one(held(weight=0.05), name(verdict="favourable", size=2, schemes=0)).action == "HOLD"


def test_a_holding_that_grew_too_large_is_cut_to_the_limit():
    o = one(held(weight=0.16), name(away=0.10, verdict="favourable"))
    assert o.action == "TRIM" and o.target <= B.CAP


# ── purchases ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_book_keeps_its_limits():
    names = {i: name(i, rank=1 - i / 1000, size=i % 3, group=f"g{i % 5}") for i in range(1, 100)}
    out = [o for o in B.decide(names, [], {}) if o.action == "NEW"]
    assert len(out) == B.NAMES
    sizes = np.bincount([names[o.company_id].size for o in out], minlength=3).tolist()
    assert sizes[0] >= 6 and sizes[1] <= B.MIX[1] and sizes[2] == 0
    assert sum(o.levels["top"] for o in out) == B.TOP
    assert max(pd.Series([names[o.company_id].group for o in out]).value_counts()) <= B.PER_INDUSTRY
    assert sum(o.target for o in out) <= 1 + 1e-9 and max(o.target for o in out) <= B.CAP


def test_no_micro_caps_and_small_caps_only_with_a_mutual_fund(monkeypatch):
    monkeypatch.setattr(B, "MIX", (10, 4, 2))
    names = {1: name(1, size=3), 2: name(2, size=0, schemes=0), 3: name(3, size=2, houses=2), 4: name(4, size=2, houses=1), 5: name(5, size=2, cyclical=True), 6: name(6, size=0, cyclical=True, houses=0)}
    out = {o.company_id: o for o in B.decide(names, [], {})}
    assert 1 not in out and out[3].action == out[6].action == "NEW"
    assert [out[i].action for i in (2, 4, 5)] == ["WATCH"] * 3
    assert "mutual fund" in out[2].reasons[0] and "2 are needed" in out[4].reasons[0] and "cyclical" in out[5].reasons[0]


def test_places_small_companies_cannot_fill_go_to_large_ones():
    names = {i: name(i, rank=1 - i / 1000, size=0, group=f"g{i % 9}") for i in range(1, 60)}
    assert sum(o.action == "NEW" for o in B.decide(names, [], {})) == B.NAMES


def test_what_was_sold_waits():
    assert B.decide({1: name(sold="2026-12-20")}, [], {})[0].action == "WATCH"


# ── funds, headlines ────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(("text", "yes"), [
    ("Hdfc Small Cap Fund", True), ("Quant Mutual Fund - Quant Small Cap Fund", True), ("Nippon Life India Trustee Ltd-A/C Nippon India Small Cap Fund", True),
    ("Hdfc Life Insurance Company Limited", False), ("Nps Trust- A/C Sbi Pension Fund Scheme - State Govt", False), ("Abakkus Emerging Opportunities Fund-1", False),
    ("360 One Special Opportunities Fund - Series 12", False), ("HDFC Bank Limited", False),
])  # fmt: skip
def test_mutual_fund_schemes_are_told_from_other_holders(text, yes):
    assert is_scheme(text) is yes


@pytest.mark.parametrize(("title", "kind"), [
    ("Announcement under Regulation 30 (LODR)-Resignation of Statutory Auditors", "auditor left"),
    ("Corporate Insolvency Resolution Process (CIRP)-Initiation", "insolvency"), ("Initiation Of Forensic Audit", "fraud or forensic audit"),
    ("Regulation 30 Of The SEBI (LODR) Regulations 2015 - Receipt Of Ethanol Supply Orders", ""), ("Regulation 30 of SEBI (LODR) - Receipt Of GST Order", ""),
    ("Frauds/Default by employees", ""), ("Resignation of Director", ""),
])  # fmt: skip
def test_headlines(title, kind):
    assert L.lasting(title) == kind


def test_wake_order_keeps_holdings_first_and_the_limit():
    e = [L.Event(5, "move", ""), L.Event(6, "problem", ""), L.Event(7, "announcement", ""), L.Event(8, "results", "")]
    assert L.to_wake(e, {1, 2}, 4) == [1, 2, 6, 8]


def test_small_cap_schemes_are_counted_by_house():
    assert small_cap_house("Hdfc Small Cap Fund") == "hdfc"
    assert small_cap_house("Axis Mutual Fund Trustee Ltd A/C Axis Mutual Fund A/C Axis Small Cap Fund") == "axis"
    assert small_cap_house("Uti Value Fund, Uti Small Cap Fund, Uti Elss Tax Saver Fund") == "uti"
    assert small_cap_house("Bandhan Nifty Small Cap 250 Index Fund") == small_cap_house("Kotak Midcap Fund") == ""


def test_one_outside_warning_is_shown_and_two_stop_a_purchase():
    names = {1: name(1, crowd=("a",)), 2: name(2, crowd=("a", "b")), 3: name(3)}
    out = {o.company_id: o for o in B.decide(names, [], {})}
    assert [out[i].action for i in (1, 2, 3)] == ["NEW", "WATCH", "NEW"]
    assert "One warning" in out[1].reasons[1] and "the other agents warn" in out[2].reasons[0]


def test_a_foreign_agent_reads_its_own_prices():
    from ideation.swarm.world import one

    up = np.exp(np.linspace(0, 1, 300))
    assert one(up, np.ones(300))["stance"] == "rising"
    assert one(up[::-1], np.ones(300))["stance"] == "falling"
    assert one(up[:30], np.ones(30))["stance"] == "no view"


def test_a_company_without_news_is_studied_again_every_evening():
    assert L.the_rest([1, 2, 3, 4], {2}, {1, 4}) == [3, 1, 4]


def test_mixed_evidence_is_not_bought_but_a_holding_may_stay():
    assert B.decide({1: name(verdict="mixed")}, [], {})[0].action == "WATCH"
    assert one(held(weight=0.10), name(verdict="mixed")).action == "HOLD"


def test_a_company_whose_own_agent_says_wait_is_not_bought():
    n = name(says=("wait", "the two horizons disagree"))
    o = B.decide({1: n}, [], {})[0]
    assert o.action == "WATCH" and "its own agent says wait" in o.reasons[0]


def test_the_reason_a_name_was_passed_over_is_the_real_one():
    names = {i: name(i, rank=1 - i / 1000, group="g" if i <= 4 else f"h{i}") for i in range(1, 15)}
    out = {o.company_id: o for o in B.decide(names, [], {})}
    assert "already holds 3 in g" in out[4].reasons[0] and "the book is full" in out[14].reasons[0]


def test_daily_rows_do_not_make_a_long_history():
    from ideation.agents.valuation import long_enough

    assert not long_enough(pd.Series(1.0, index=pd.bdate_range("2025-11-10", periods=277)))
    assert long_enough(pd.Series(1.0, index=pd.date_range("2022-01-07", periods=200, freq="W")))


def test_a_waiting_order_keeps_its_place_and_is_not_repeated():
    names = {i: name(i, rank=1 - i / 1000, group=f"g{i}") for i in range(1, 13)}
    names[1] = name(1, rank=0.2, verdict="cautious", group="g1")
    mine = [B.Held(1, "S001", "2026-12-30", 0.10, 0.0, {"stop_pct": 0.15}, waiting="It waits.")]
    out = B.decide(names, mine, {1: 9})
    assert (out[0].action, out[0].target) == ("HOLD", 0.10)
    assert sum(o.action == "NEW" for o in out) == B.NAMES - 1


def test_a_folder_that_never_answers_is_not_waited_for(tmp_path, monkeypatch):
    import time as clock

    from ideation.swarm import run

    assert not run.readable(tmp_path)
    (tmp_path / "prices" / "USA").mkdir(parents=True)
    assert run.readable(tmp_path)
    monkeypatch.setattr(run.Path, "iterdir", lambda self: clock.sleep(5))
    assert not run.readable(tmp_path, 0.1)
