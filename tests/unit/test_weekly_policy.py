# ruff: noqa: E501
"""Weekly decisions and gates: the model proposes, evidence can only hold back, open calls leave on stated triggers."""

from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from ideation.weekly import gates as G
from ideation.weekly.policy import Idea, Open, View, decide

GOOD = View(rank={"1Y": 0.95, "3M": 0.9}, verdict="favourable", score=40.0, close=100.0)


def idea(h="1Y", side="long", cid=1) -> Idea:
    return Idea(cid, f"S{cid}", h, side, 3, "High", {"stop": 80.0})


def call(h="1Y", side="long", status="open") -> Open:
    return Open(1, "S1", h, side, "2026-11-05", {"stop": 80.0}, status)


def one(ideas=(), opens=(), **change):
    got = decide(ideas, opens, {1: replace(GOOD, **change)})
    assert len({(d.company_id, d.horizon) for d in got}) == len(got)
    return got[0]


def test_a_listed_name_with_nothing_against_it_is_new() -> None:
    assert one([idea()]).action == "NEW"


@pytest.mark.parametrize(("change", "word"), [
    ({"verdict": "cautious", "against": ("Debt is high",)}, "Debt is high"), ({"event": "a business was separated"}, "price history"),
    ({"tradable": False}, "liquidity"), ({"verdict": "not enough data for a view"}, "not enough data"),
])  # fmt: skip
def test_evidence_only_holds_back(change, word) -> None:
    d = one([idea()], **change)
    assert d.action == "WATCH" and word in " ".join(d.reasons)


def test_a_favourable_verdict_never_adds_a_name() -> None:
    assert decide([], [], {1: GOOD}) == []


def test_horizons_that_disagree_are_watched() -> None:
    got = {d.horizon: d.action for d in decide([idea("1Y"), idea("3M", "avoid")], [], {1: GOOD})}
    assert got == {"1Y": "WATCH", "3M": "AVOID"}


def test_a_name_near_the_bottom_on_the_other_horizon_is_watched() -> None:
    d = one([idea()], rank={"1Y": 0.95, "3M": 0.06})
    assert d.action == "WATCH" and "bottom 30%" in d.reasons[0]


def test_promoter_selling_known_before_the_call_does_not_close_it() -> None:
    old = {"promoter_qoq": -3.0, "promoter_known": "2026-10-22"}
    assert one([], [call()], **old).action == "HOLD" and one([idea()], **old).action == "WATCH"
    assert one([], [call()], promoter_qoq=-3.0, promoter_known="2027-01-22").action == "EXIT"


@pytest.mark.parametrize("change", [
    {}, {"promoter_qoq": -3.0, "promoter_known": "2026-10-22"}, {"tradable": False}, {"rank": {"1Y": 0.95, "3M": 0.05}}, {"rank": {"1Y": 0.02, "3M": 0.95}},
    {"verdict": "cautious"}, {"event": "a business was separated"}, {"rank": {"1Y": 0.95, "3M": None}},
])  # fmt: skip
def test_a_call_issued_now_is_not_closed_on_the_same_facts(change) -> None:
    for i in (idea(), idea("3M"), idea("1Y", "avoid")):
        p = change.get("rank", GOOD.rank)[i.horizon]
        if p is None or (p < 0.3) != (i.side == "avoid"):
            continue  # the lists come from the ranks: buys sit at the top, avoids at the bottom
        first = one([i], **change)
        if first.action in ("NEW", "AVOID"):
            again = one([i], [Open(1, "S1", i.horizon, i.side, "2026-12-24", {"stop": 80.0}, "open")], **change)
            assert again.action == "HOLD", (change, i, again.reasons)


def test_open_calls_are_held_in_the_band_and_not_issued_again() -> None:
    assert one([idea()], [call()]).action == "HOLD"
    d = one([], [call()], rank={"1Y": 0.72, "3M": None})
    assert d.action == "HOLD" and "top 30%" in d.reasons[0]


@pytest.mark.parametrize(("change", "word"), [
    ({"stop": 101.0}, "stop"), ({"rank": {"1Y": 0.6, "3M": 0.9}}, "top 30%"), ({"promoter_qoq": -3.0, "promoter_known": "2027-01-22"}, "Promoters"), ({"tradable": False, "still_liquid": False}, "trades enough"),
    ({"rank": {"1Y": None, "3M": None}}, "no longer ranks"),
])  # fmt: skip
def test_exit_triggers(change, word) -> None:
    d = one([], [call()], **change)
    assert d.action == "EXIT" and word in " ".join(d.reasons)


def test_a_held_name_at_the_floor_stays() -> None:
    assert one([], [call()], tradable=False).action == "HOLD"


def test_expiry_and_side_change() -> None:
    assert one([idea()], [call(status="expired")]).action == "EXIT"
    assert one([idea(side="avoid")], [call()]).action == "EXIT"


def test_a_misread_price_does_not_force_an_exit() -> None:
    d = one([], [call()], rank={"1Y": 0.1, "3M": 0.1}, event="a bonus was missed")
    assert d.action == "HOLD" and "not reliable" in " ".join(d.reasons)


def test_avoid_calls_end_when_the_rank_recovers() -> None:
    assert one([], [call(side="avoid")], rank={"1Y": 0.2, "3M": 0.2}).action == "HOLD"
    assert one([], [call(side="avoid")], rank={"1Y": 0.5, "3M": 0.2}).action == "EXIT"


def bars(last: date, n_last: int = 3000) -> pd.DataFrame:
    days = [d.date() for d in pd.bdate_range(end=last, periods=25)]
    return pd.DataFrame({"date": days, "n": [3000] * 24 + [n_last]})


def test_gates() -> None:
    fri = date(2026, 12, 25)
    assert G.prices_fresh(bars(fri), date(2026, 12, 27)).ok
    assert not G.prices_fresh(bars(fri), date(2027, 1, 2)).ok
    assert G.day_complete(bars(fri)).ok and not G.day_complete(bars(fri, 1200)).ok
    a = pd.Series(range(100), dtype=float)
    assert all(g.ok for g in G.scored("1Y", a, a))
    assert not all(g.ok for g in G.scored("1Y", a, -a)) and not all(g.ok for g in G.scored("1Y", a.head(50), a))
    assert not G.built(0, 0).ok and G.built(99, 100).ok
