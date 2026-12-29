"""Section arithmetic on hand-made numbers: names, indicators, accounting screens, valuation and the verdict."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

from ideation.agents import fundamentals as F
from ideation.agents import relative as R
from ideation.agents import technical as T
from ideation.agents import thesis as H
from ideation.agents import trading as X
from ideation.agents import valuation as V
from ideation.agents.context import evidence_of, fy, quarter
from ideation.agents.facts import Check, Section
from ideation.agents.names import Names
from ideation.config import REPO_ROOT

TABLE = pd.DataFrame(
    {
        "symbol": ["RELIANCE", "TCS", "ETERNAL", "TMPV", "TMCV", "OIL", "LT"],
        "name": [
            "Reliance Industries Ltd",
            "Tata Consultancy Services Ltd",
            "Eternal Ltd",
            "Tata Motors Passenger Vehicles Ltd",
            "Tata Motors Ltd",
            "Oil India Ltd",
            "Larsen & Toubro Ltd",
        ],
        "mcap": [1.6e6, 9e5, 2e5, 1.3e5, 1.6e5, 6e4, 5e5],
    },
    index=[1, 2, 3, 4, 5, 6, 7],
)
CHANGES = pd.DataFrame({"old_symbol": ["ZOMATO"], "new_symbol": ["ETERNAL"]})


@pytest.fixture(scope="module")
def names() -> Names:
    return Names(TABLE, CHANGES)


# ── names ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(("text", "want"), [
    ("Should I invest in Reliance? Compare with TCS.", ["RELIANCE", "TCS"]),
    ("is ZOMATO still cheap", ["ETERNAL"]),
    ("what is happening in the market", []),
    ("Oil India dividend history", ["OIL"]),
    ("why did oil prices rise", []),
    ("What does Reliance's annual report say?", ["RELIANCE"]),
])  # fmt: skip
def test_find_companies(names: Names, text: str, want: list[str]) -> None:
    assert [m.symbol for m in names.find(text)] == want


def test_unknown_names_are_reported(names: Names) -> None:
    assert names.unknown("Tell me about Zorblax Industries") == ["Zorblax Industries"]
    assert names.unknown("Tell me about Reliance") == []


def test_one_takes_the_whole_argument(names: Names) -> None:
    assert names.one("tcs").symbol == "TCS"
    assert names.one("nosuchco") is None


# ── indicators ──────────────────────────────────────────────────────────────────────────────────────────────────
def series(v: list[float]) -> pd.Series:
    return pd.Series(np.asarray(v, dtype=float), index=pd.date_range("2026-01-01", periods=len(v)))


def test_indicators_by_hand() -> None:
    up = series([float(x) for x in range(1, 61)])
    assert T.sma(up, 5).iloc[-1] == 58
    assert T.rsi(up).iloc[-1] == 100
    zigzag = series([100 + (i % 2) for i in range(200)])
    assert T.rsi(zigzag).iloc[-1] == pytest.approx(50, abs=5)
    b = T.bollinger(series([1, 1, 1, 1, 6]), n=5, k=2)
    assert b["mid"].iloc[-1] == 2 and b["hi"].iloc[-1] == pytest.approx(6) and b["pos"].iloc[-1] == pytest.approx(100)
    assert T.macd(up)["line"].iloc[-1] > 0
    assert T.ret(up, 10) == pytest.approx(20.0)
    assert T.drawdown(series([10, 20, 5, 15]))[0] == pytest.approx(-75)


def test_cross_and_beta() -> None:
    a, b = series([1, 1, 3, 3, 3]), series([2, 2, 2, 2, 2])
    assert T.days_since_cross(a, b) == (2, "up")
    assert T.days_since_cross(b * 0, b) is None
    m = np.cumsum(np.random.default_rng(0).normal(0, 0.01, 300))
    assert T.beta(series(np.exp(1.5 * m)), series(np.exp(m))) == pytest.approx(1.5)
    assert T.beta(series(np.exp(m[:50])), series(np.exp(m[:50]))) is None


def test_reaction_is_two_sessions_less_the_index() -> None:
    days = np.arange("2026-01-05", "2026-01-10", dtype="datetime64[D]")
    s, b = pd.Series([100.0, 100, 110, 121, 90], index=days), pd.Series([100.0, 100, 100, 105, 105], index=days)
    assert X.reaction(s, b, date(2026, 1, 7)) == pytest.approx(21 - 5)
    assert X.reaction(s, b, date(2026, 1, 9)) is None  # only one close after it


# ── announcements ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("title", "routine"),
    [
        ("Closure of Trading Window", True),
        ("Newspaper Publication", True),
        ("Resignation of Chief Financial Officer", False),
    ],
)
def test_routine_announcements_carry_no_flag(title: str, routine: bool) -> None:
    assert (X.classify(title) is None) == routine


# ── accounting screens ──────────────────────────────────────────────────────────────────────────────────────────
def years(**kw: list[float]) -> pd.DataFrame:
    cols = {
        "rev": [100, 110, 121],
        "np": [10, 11, 12.1],
        "np_own": [10, 11, 12.1],
        "eps": [10, 11, 12.1],
        "ta": [200, 210, 220],
        "cfo": [12, 13, 15],
        "mat_pct": [50, 50, 48],
        "ebitda": [20, 22, 25],
        "debt": [40, 38, 30],
        "recv": [10, 11, 12.1],
        "stock": [5, 5, 5],
        "cash": [5, 5, 5],
        "fa": [100, 105, 110],
        "dep": [5, 5.25, 5.5],
        "eqcap": [10, 10, 10],
        "reserves": [100, 110, 120],
        "nci": [0, 0, 0],
    }
    return pd.DataFrame({**cols, **kw}, index=[date(y, 3, 31) for y in (2024, 2025, 2026)], dtype=float)


def test_piotroski_counts_each_test() -> None:
    assert sum(ok for _, ok in F.piotroski(years())) == 8
    worse = dict(F.piotroski(years(cfo=[12, 13, -1], debt=[40, 38, 80], eps=[10, 11, 10.0])))
    assert [k for k, ok in worse.items() if not ok] == [
        "operating cash flow was positive",
        "cash flow exceeded profit",
        "debt fell against assets",
        "no new shares",
    ]


def test_beneish_rises_when_profit_is_not_cash() -> None:
    clean, dressed = F.beneish(years()), F.beneish(years(cfo=[12, 13, -20], recv=[10, 11, 30]))
    assert clean < -1.78 < dressed
    assert F.beneish(years(recv=[10, 0, 12])) is None


# ── valuation ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_discount_rates_equal_the_portfolio_settings() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "profiles.yaml").read_text())
    assert (100 * cfg["bl"]["rf"], 100 * cfg["bl"]["erp"]) == pytest.approx((V.RF, V.ERP))
    assert cfg["profiles"][cfg["default_profile"]]["stop_loss"] == H.STOP
    from ideation.ideas.select import IdeasConfig

    d = IdeasConfig()
    assert {"mcap": d.min_mcap_cr, "adv20": d.min_adv_cr, "close": d.min_price} == R.FLOORS


def test_firm_value_reduces_to_the_perpetuity() -> None:
    g = V.LATER  # growing at the final rate from the start is the Gordon formula
    want = (1 + g / 100) * (1 - g / 20) / (0.12 - g / 100)
    assert V.firm_value(g, 20, 12) == pytest.approx(want)


def test_implied_growth_inverts_firm_value() -> None:
    assert V.implied_growth(V.firm_value(11, 30, 12), 30, 12) == pytest.approx(11, abs=1e-6)
    assert V.implied_growth(20, 12.5, 12) is None  # returns too close to the cost of capital
    assert V.implied_growth(1e6, 30, 12) is None


def test_implied_returns_at_book_value_equal_the_cost_of_capital() -> None:
    assert V.implied_return(1.0, 11) == pytest.approx(11)
    assert V.implied_roe(1.0, 13) == pytest.approx(13)
    assert V.implied_roe(3.0, 13) > V.implied_roe(2.0, 13) > 13


def test_cost_of_equity_is_shrunk_and_held() -> None:
    assert V.cost_of_equity(None) == 12
    assert V.cost_of_equity(1.0) == 12
    assert V.cost_of_equity(9.0) == V.RF + 1.6 * V.ERP
    assert V.cost_of_equity(-1.0) == V.RF + 0.6 * V.ERP


def test_scenarios_start_from_todays_multiple() -> None:
    rows = V.scenarios(20.0, np.array([0.0, 10, 20]), np.array([0.9, 1.0, 1.1]), 30.0)
    change = {r[0]: r[3] for r in rows}
    assert change["Normal year, multiple unchanged"] == pytest.approx(10)
    assert change["Poor year"] == pytest.approx(100 * (1.05 * 0.95 - 1))
    assert change["Good year"] == pytest.approx(100 * (1.15 * 1.05 - 1))
    assert change["Normal year, back to the usual multiple"] == pytest.approx(65)


def test_one_year_change_matches_the_week_a_year_before() -> None:
    days = [d.date() for d in pd.date_range("2024-01-05", periods=60, freq="7D")]
    r = V.one_year_change(pd.Series(np.arange(100.0, 160.0), index=days))
    assert r.iloc[-1] == pytest.approx(159 / 107)


def test_judge_implied_weighs_price_against_record() -> None:
    s = Section("val", "Valuation")
    s.add("implied", "x", 15.0, "%+")
    V.judge_implied(s, 5.0)
    assert [(c.status, c.weight) for c in s.checks] == [("bad", 3)]


# ── verdict ─────────────────────────────────────────────────────────────────────────────────────────────────────
def checks(good: int, bad: int, weight: int = 1) -> list[Check]:
    return [Check(f"a.g{i}", "g", "good", "", weight) for i in range(good)] + [
        Check(f"a.b{i}", "b", "bad", "", weight) for i in range(bad)
    ]


def test_verdict_rule() -> None:
    assert H.balance_of(checks(2, 2)) is None
    assert H.balance_of(checks(6, 0)) == 100
    assert H.balance_of(checks(3, 3)) == 0
    assert [H.verdict(x, False) for x in (None, 30, 0, -20)] == [
        "not enough data for a view",
        "favourable",
        "mixed",
        "cautious",
    ]
    assert H.verdict(90, True) == "cautious"


def test_unranked_reason() -> None:
    row = pd.Series({"mcap": 1000.0, "adv20": 0.5, "close": 100.0})
    assert "2 crore" in R.unranked_reason(row)
    assert "inputs" in R.unranked_reason(row.replace(0.5, 9.0))
    assert "500 crore" in R.unranked_reason(row.replace(1000.0, np.nan))


# ── context ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_periods() -> None:
    assert (fy(date(2026, 3, 31)), fy(date(2026, 6, 30))) == ("FY26", "FY27")
    assert quarter(date(2026, 9, 30)) == "Q2 FY27" and quarter(date(2026, 3, 31)) == "Q4 FY26"


def test_evidence_uses_only_counted_dates() -> None:
    ic = '{"2019-06-28": 0.9, "2020-06-30": 0.02, "2021-06-30": 0.04}'
    e = evidence_of(pd.DataFrame([{"trial": "P1_COMP_EW", "ic": ic, "years": "[2020, 2021]", "lo": None, "hi": None}]))
    assert e["1Y"]["n"] == 2 and e["1Y"]["ic"] == pytest.approx(0.03)


def test_a_missing_description_is_not_an_error() -> None:
    from ideation.agents.trading import plain

    assert plain("Makes pumps [1] and valves[2].") == "Makes pumps and valves." and plain(float("nan")) is None and plain(None) is None  # noqa: E501
