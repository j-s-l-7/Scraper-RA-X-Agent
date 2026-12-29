"""Guidance records: what is accepted, what is refused, direction and delivery. All sentences are invented."""

from datetime import date

import pandas as pd
import pytest

from ideation.claims import guidance as G

JULY = date(2026, 7, 1)  # inside FY27


@pytest.mark.parametrize(
    ("sentence", "metric", "low", "high", "unit", "period"),
    [
        ("We expect revenue growth of 18% to 20% this year.", "revenue_growth", 18, 20, "%", "FY27"),
        ("We are targeting an EBITDA margin of 21-22% in FY28.", "ebitda_margin", 21, 22, "%", "FY28"),
        ("Our capex will be around INR 1,200 crores next year.", "capex", 1200, 1200, "cr", "FY28"),
        ("We will maintain our credit cost guidance below 1.5% for FY27.", "credit_cost", None, 1.5, "%", "FY27"),
        ("We expect at least 25% volume growth in FY 2026-27.", "volume_growth", 25, None, "%", "FY27"),
        ("We expect loan growth of 15% in the second half of FY27.", "loan_growth", 15, 15, "%", "H2 FY27"),
    ],
)
def test_clear_guidance_is_read(sentence, metric, low, high, unit, period):
    g = G.read_sentence(sentence, JULY)
    assert (g.metric, g.low, g.high, g.unit, g.period) == (metric, low, high, unit, period)


@pytest.mark.parametrize(
    "sentence",
    [
        "Revenue growth was 18% this year and we expect it to continue.",  # what happened
        "We may see revenue growth of 18% this year if demand holds.",  # conditional
        "We expect the industry to see volume growth of 10% this year.",  # not the company
        "We expect gizmo revenue growth of 30% this year.",  # one product
        "We expect revenue growth of 18% this year and an EBITDA margin of 20%.",  # two metrics
        "We expect to reach an EBITDA margin of 19% on a run-rate basis this year.",  # exit rate
        "Our capex programme of INR 300 crores we intend to complete by FY28.",  # several years' spend
        "We expect EBITDA margin to improve by 2% this year.",  # a change, not a level
        "We will bring down debt by another INR 300 crores next year.",  # a change, not a level
        "We expect revenue growth of 18%.",  # no period
        "Our unit should give us revenue of INR 30 crores this year.",  # one part of the company
        "We are going to reduce our debt by roughly INR 300 crores this year.",  # a change, not a level
        "We have another INR 200 crores of capex planned this year.",  # what is left, not the total
        "And you have given guidance of 15% revenue growth this year, we expect that.",  # the question repeated
        "We expect revenue growth of 18% this year and next year.",  # two periods
        "We will spend capex of INR 500 crores from the end of FY28.",  # a programme, not a year
        "We do not expect revenue growth of 18% this year.",  # negated
    ],
)
def test_anything_ambiguous_is_skipped(sentence):
    assert G.read_sentence(sentence, JULY) is None


def test_next_year_is_ambiguous_on_a_fourth_quarter_call():
    assert G.read_sentence("We expect revenue growth of 18% next year.", date(2026, 5, 1)) is None
    assert G.read_sentence("We expect revenue growth of 18% this year.", date(2026, 5, 1)).period == "FY27"


def test_a_revision_takes_the_new_figure():
    g = G.read_sentence("We have raised our planned capex for FY27 from Rs. 125 crores to Rs. 250 crores.", JULY)
    assert (g.low, g.high) == (250, 250)


def test_operating_margin_is_not_taken_for_ebitda_margin():
    assert G.read_sentence("Our operating margin guidance for FY27 is 20% to 22%.", JULY).metric == "operating_margin"


def rec(low, high, metric="revenue_growth", unit="%", fy=2027, half=0):
    period = f"H{half} FY{fy % 100}" if half else f"FY{fy % 100}"
    return G.Guidance(metric, low, high, unit, period, fy, half)


def test_direction_is_against_the_same_metric_and_period():
    now = [rec(20, 22), rec(10, 12, "ebitda_margin"), rec(15, 15, "loan_growth")]
    before = [rec(18, 20), rec(12, 14, "ebitda_margin"), rec(15, 15, "loan_growth", fy=2026)]
    assert [g.direction for g in G.compare(now, before)] == [G.RAISED, G.CUT, G.NEW]


def frames():
    idx = [date(2025, 3, 31), date(2026, 3, 31)]
    annual = {"rev": [1000.0, 1200.0], "ebitda": [200.0, 216.0], "capex": [90.0, 50.0], "debt": [400.0, 250.0]}
    a = pd.DataFrame(annual, index=idx)
    q = pd.DataFrame(
        {"rev": [200.0, 200.0, 300.0, 300.0]},
        index=[date(2024, 12, 31), date(2025, 3, 31), date(2025, 12, 31), date(2026, 3, 31)],
    )
    return {"a": a, "q": q}


def outcome(g):
    return G.delivery([g], frames())[0]


def test_delivery_compares_only_what_is_exact():
    assert outcome(rec(20, 22, fy=2026)).outcome == G.MET  # 20%
    assert outcome(rec(10, 12, fy=2026)).outcome == G.BEAT
    assert outcome(rec(25, None, fy=2026)).outcome == G.MISSED
    assert outcome(rec(20, 22, "ebitda_margin", fy=2026)).outcome == G.MISSED  # 18%
    assert outcome(rec(50, 50, fy=2026, half=2)).actual == pytest.approx(50.0)


def test_lower_debt_beats_and_capex_off_plan_is_a_miss():
    assert outcome(rec(300, 300, "debt", "cr", 2026)).outcome == G.BEAT
    assert outcome(rec(100, 100, "capex", "cr", 2026)).outcome == G.MISSED


def test_future_and_uncheckable_guidance_says_why():
    assert outcome(rec(20, 22, fy=2027)).outcome == G.NOT_DUE
    assert outcome(rec(20, 22, "loan_growth", fy=2026)).outcome == G.NOT_COMPARABLE
    assert outcome(rec(20, 22, fy=2023)).outcome == G.NOT_COMPARABLE
