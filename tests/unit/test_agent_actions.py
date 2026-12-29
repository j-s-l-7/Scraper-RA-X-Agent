# ruff: noqa: E501
"""Price corrections taken from NSE notices: they complete a vendor's factor and never invent one."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ideation.agents import actions as A

DAYS = np.arange("2026-01-01", "2026-01-31", dtype="datetime64[D]")


def run(purposes, closes, applied=(), opened=None, ex=date(2026, 1, 15)):
    n = pd.DataFrame({"symbol": "X", "ex_date": ex, "purpose": list(purposes), "open": opened})
    n["open"] = n["open"].astype(float)
    sec = pd.DataFrame({"symbol": ["X"], "security_id": [7], "valid_from": [date(2020, 1, 1)], "valid_to": [None]})
    fac = pd.DataFrame({"security_id": [7] * len(applied), "eff_date": [ex] * len(applied), "factor": list(applied)})
    return A.corrections(n, sec, fac, np.asarray(closes, float).reshape(-1, 1), DAYS, np.array([7]))


def step(before, after, at=14):
    return [before] * at + [after] * (len(DAYS) - at)


@pytest.mark.parametrize(("text", "want"), [
    ("BONUS 3:1", 0.25), ("FVSPLT FRM RS 10 TO RS 2", 0.2), ("FV SPLT FRM RS 10 TO 1", 0.1), ("BONUS 1:2", 2 / 3),
    ("FV SPLIT RS.10 TO RS.5", 0.5), ("SPLDIV - RS 30 PER SH", None), ("INTDIV - RS 13 PER SH", None), ("DEMERGER", None),
    ("SCH AGMT-BONUS NCRPS1:10", None),
])  # fmt: skip
def test_ratio_of_reads_nse_wording(text, want) -> None:
    got = A.ratio_of(text)
    assert got is None if want is None else got == pytest.approx(want)


def test_missing_bonus_is_completed_even_when_the_share_also_moved() -> None:
    """BOSCHLTD 2026-12-23: 54,735 to 3,270 with only the split applied."""
    x = run(["BONUS 3:1", "FVSPLT FRM RS 10 TO RS 2"], step(54735.0, 3270.0), applied=[0.2])
    assert x["factor"].tolist() == [pytest.approx(0.25)] and x["kind"].tolist() == ["notice"]


def test_a_notice_the_price_does_not_show_is_ignored() -> None:
    """TVSMOTOR 2025-08-25: the bonus was in preference shares."""
    assert run(["BONUS 4:1"], step(100.0, 101.0)).empty


def test_a_complete_factor_is_left_alone_when_the_notice_is_half_read() -> None:
    assert run(["BONUS 1:1"], step(100.0, 26.0), applied=[0.5, 0.5]).empty


def test_two_events_close_together_are_not_undone() -> None:
    """SIKKO 2025: a 1-to-10 split and, eleven days later, a 1:1 bonus, both already applied."""
    assert run(["BONUS 1:1"], step(100.0, 98.0), applied=[0.1, 0.5]).empty


def test_demerger_uses_the_first_opening_price() -> None:
    x = run(["DEMERGER"], step(773.6, 271.55), opened=289.5)
    assert x["kind"].tolist() == ["demerger"] and x["factor"].iloc[0] == pytest.approx(289.5 / 773.6)
    assert run(["DEMERGER"], step(100.0, 101.0), opened=100.5).empty


def test_odd_moves_only_in_the_last_year() -> None:
    px = np.full((600, 2), 100.0)
    px[100:, 0] = 50.0
    px[550:, 1] = 50.0
    days = np.arange(np.datetime64("2025-01-01"), np.timedelta64(600, "D") + np.datetime64("2025-01-01"))
    (a, _), (b, r) = A.odd_moves(px, days)
    assert a is None and b == days[550].astype(object) and r == pytest.approx(-0.5)
