# ruff: noqa: E501
"""The daily check, alerts and custom index on made-up prices."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ideation.tools import alerts, basket
from ideation.weekly import daily

T = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "close": [100.0, 200.0, 50.0], "pe": [10.0, 20.0, np.nan], "mcap": [1000.0, 3000.0, 500.0],
                  "dist_high": [-10.0, -50.0, 0.0], "vol_1y": [20.0, 40.0, 30.0]}, index=[1, 2, 3])  # fmt: skip
CLOSES = pd.DataFrame({"symbol": ["AAA", "BBB"], "close": [110.0, 100.0]})


def test_todays_prices_move_the_multiples_but_a_split_does_not() -> None:
    t, odd = daily.refreshed(T, CLOSES)
    assert t.loc[1, "pe"] == pytest.approx(11) and t.loc[1, "mcap"] == pytest.approx(1100) and t.loc[1, "dist_high"] == pytest.approx(-1)
    assert odd == ["BBB"] and t.loc[2, "close"] == 200 and t.loc[3, "close"] == 50
    assert T.loc[1, "close"] == 100  # the weekly table itself is untouched


def test_stops_are_read_in_the_prices_of_their_own_date() -> None:
    opens = pd.DataFrame([{"symbol": "AAA", "company_id": 1, "horizon": "1Y", "levels": {"stop": 90.0}, "entry_price": 100.0, "ret_pct": -5.0},
                          {"symbol": "BBB", "company_id": 2, "horizon": "1Y", "levels": None, "entry_price": 10.0, "ret_pct": -90.0}])  # fmt: skip
    down = T.assign(close=[94.0, 200.0, 50.0])
    assert daily.breaches(opens, T, T) == []
    assert daily.breaches(opens, down, T) == ["AAA (one year) closed below its stop of Rs 90.00."]


def test_alerts_fire_on_the_right_side_only() -> None:
    def a(i: int, m: str, above: bool, level: float, cid: int = 1) -> alerts.Alert:
        return alerts.Alert(i, cid, "AAA", m, above, level, "", False)

    got = alerts.due([a(1, "close", True, 99), a(2, "close", False, 99), a(3, "pe", False, 15), a(4, "pe", True, 1, 3), a(5, "pe", True, 1, 99)], T)
    assert [x.alert_id for x, _ in got] == [1, 3]
    assert got[0][0].text(100.0) == "AAA: Close above Rs 99.00; now Rs 100.00"


def test_basket_weights_and_level() -> None:
    assert basket.weights_of(T, [1, 2], "mcap").tolist() == [0.25, 0.75]
    assert basket.weights_of(T, [1, 2], "low-vol").tolist() == pytest.approx([2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="unknown weighting"):
        basket.weights_of(T, [1], "magic")
    days = pd.bdate_range("2026-01-01", periods=130)
    tr = pd.DataFrame({1: np.linspace(100, 200, 130), 2: 100.0}, index=days)
    x = basket.level(tr, pd.Series({1: 0.5, 2: 0.5}))
    assert x.iloc[0] == 100 and len(x) == 130 and x.index.is_unique
    held = 100 * (1 + 0.5 * (tr[1].iloc[63] / 100 - 1))
    assert x.iloc[63] == pytest.approx(held)
    assert x.iloc[64] == pytest.approx(held * (0.5 * tr[1].iloc[64] / tr[1].iloc[63] + 0.5))  # weights reset


def test_note_says_none_plainly() -> None:
    text = daily.note(date(2026, 12, 28), date(2026, 12, 24), [], [], pd.DataFrame(columns=["period_label", "company_id", "title"]), {}, [])
    assert "Alerts that hold\n\nNone." in text and "28 Dec 2026" in text
