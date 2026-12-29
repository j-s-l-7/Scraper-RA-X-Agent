"""Analyst estimates, insider trades, named holders and futures positions on hand-made rows."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from ideation.agents import positioning as P
from ideation.agents import thesis as H
from ideation.agents.facts import Check, Dossier, Section

AS_OF = date(2026, 12, 28)


class Co:
    """The parts of ``context.Company`` the sections use."""

    id, symbol, name = 1, "X", "X Ltd"

    def __init__(self, frames: dict | None = None, close: float = 100.0, mcap: float = 1000.0) -> None:
        self.frames, self.values = frames or {}, {"close": close, "mcap": mcap}
        self.ctx = type("Ctx", (), {"as_of": AS_OF, "frames": {}})()
        self.years = pd.DataFrame({"eps": [8.0]}, index=[date(2026, 3, 31)])
        self.price_events: dict = {}
        self.prices = pd.Series(dtype=float)

    def rows(self, name: str) -> pd.DataFrame:
        return self.frames.get(name, pd.DataFrame())

    def number(self, key: str) -> float | None:
        return self.values.get(key)

    def px(self, name: str) -> pd.Series:
        return self.prices


def rendered(s: Section) -> str:
    d = Dossier(1, "X", "X Ltd", AS_OF)
    d.put(s)
    out = "\n".join(d.render(x) for x in [*s.lines, *(c.text for c in s.checks)])
    assert "n/a" not in out and "{" not in out
    return out


def estimates(now: float, then: float, up: float, down: float, analysts: float = 10, trend: float | None = None):
    rows = []

    def add(ago: int, kind: str, period: str, field: str, value: float) -> None:
        day = date(2026, 12, 28) if ago == 0 else date(2026, 11, 1)
        rows.append((1, ago, day, kind, period, field, value))

    for ago, v in ((0, now), (60, then)):
        for period, eps, ya in (("0y", v, 8.0), ("+1y", v * 1.2, v)):
            add(ago, "eps", period, "avg", eps)
            add(ago, "eps", period, "yearAgoEps", 8.0 if period == "0y" else ya)
            add(ago, "eps", period, "numberOfAnalysts", analysts)
            add(ago, "eps", period, "low", eps * 0.9)
            add(ago, "eps", period, "high", eps * 1.1)
    for period in ("0y", "+1y"):
        add(0, "eps_revisions", period, "upLast30days", up)
        add(0, "eps_revisions", period, "downLast30days", down)
        add(0, "eps_trend", period, "current", trend if trend is not None else now * (1.2 if period == "+1y" else 1))
        add(0, "eps_trend", period, "30daysAgo", now)
    add(0, "price_target", "current", "median", 150.0)
    add(0, "price_target", "current", "low", 90.0)
    add(0, "price_target", "current", "high", 180.0)
    return pd.DataFrame(rows, columns=["company_id", "ago", "as_of", "estimate_type", "period", "field", "value"])


def test_estimates_raised_needs_the_counts_to_agree() -> None:
    s = P.expectations(Co({"estimates": estimates(11.0, 10.0, up=4, down=1)}))
    assert [(c.key, c.status, c.weight) for c in s.checks] == [("expectations.raised", "good", 3)]
    assert s.get("growth_fy0") == pytest.approx(37.5) and s.get("chg60_fy1") == pytest.approx(10.0)
    assert s.get("target_gap") == pytest.approx(50.0)
    rendered(s)
    assert not P.expectations(Co({"estimates": estimates(11.0, 10.0, up=2, down=3)})).checks
    cut = P.expectations(Co({"estimates": estimates(9.0, 10.0, up=0, down=5)}))
    assert [c.key for c in cut.checks] == ["expectations.cut"]


def test_few_analysts_another_basis_and_no_target_check() -> None:
    s = P.expectations(Co({"estimates": estimates(11.0, 10.0, up=4, down=0, analysts=1)}))
    assert [c.key for c in s.checks] == ["expectations.few"] and s.get("target") is None
    assert not H.scored(s.checks[0])
    wrong = P.expectations(Co({"estimates": estimates(11.0, 10.0, up=4, down=0, trend=5.0)}))
    assert wrong.get("trend30_fy0") is None and any(g.key == "expectations.trend_fy0" for g in wrong.gaps)
    assert not any("target" in c.key for c in wrong.checks)
    assert P.expectations(Co({"estimates": estimates(11.0, 10.0, 4, 0)}), prices=False).get("target") is None
    assert P.basis_fault(0.9, 80.0, 1.0, 1000.0) and P.basis_fault(8.0, 8.0, 9.0, 100.0) is None
    assert P.expectations(Co()).get("analysts") is None


def trades(*rows: tuple) -> pd.DataFrame:
    cols = ["company_id", "start_date", "insider", "position", "text", "shares", "value", "close", "volume"]
    return pd.DataFrame([(1, *r) for r in rows], columns=cols)


def row(who: str, verb: str, shares: float, day: date = date(2026, 12, 1), position: str = "Promoter",
        usd: float = 1 / 95, volume: float = 1e7) -> tuple:  # fmt: skip
    """The feed's value is in dollars: shares x close / 95."""
    return (day, who, position, f"{verb} at price 1.05 per share.", shares, Decimal(shares * 100 * usd), 100.0, volume)


def test_only_market_trades_count() -> None:
    t = P.classify_trades(
        trades(
            row("A", "Acquisition", 100_000, date(2026, 12, 10)),
            row("A", "Acquisition", 100_000, date(2026, 12, 10)),  # listed twice
            row("B", "Sale", 50_000),
            row("C", "Acquisition", 50_000),  # the other side of B: a transfer
            row("D", "Gift", 70_000),
            row("E", "Sale", 60_000, usd=1e-6),  # not a market price
            row("F", "Acquisition", 90_000_000),  # more than the market traded
            row("G Family Trust", "Acquisition", 80_000, date(2026, 11, 2)),  # its own day
            (date(2026, 12, 2), "H", None, None, 10.0, np.nan, np.nan, np.nan),
        ),
        mcap=1000.0,
    )
    assert len(t) == 8
    counted = t[t["side"] != 0]
    assert counted["insider"].tolist() == ["A"] and counted["cr"].iloc[0] == pytest.approx(1.0)  # 1 lakh x Rs 100


def test_a_family_trust_day_is_not_buying_or_selling() -> None:
    day = date(2025, 12, 29)
    t = P.classify_trades(
        trades(
            row("Nirav Trust", "Acquisition", 1_450_000, day),
            row("Sanjiv Trust", "Acquisition", 131_000, day),
            row("Bajaj (S)", "Sale", 127_000, day),  # not the same size as any one leg
            row("K", "Sale", 5_000, date(2026, 6, 1)),
        ),
        mcap=1e6,
    )
    assert t.loc[t["side"] != 0, "insider"].tolist() == ["K"]


def test_insider_check_is_not_counted_twice() -> None:
    frames = {"insiders": trades(row("A", "Sale", 3_000_000))}  # Rs 30 cr of Rs 1000 cr
    own = Section("own", "Owners")
    s = P.insiders(Co(frames), own)
    assert [(c.key, c.status, c.weight) for c in s.checks] == [("insiders.selling", "bad", 3)]
    assert s.get("net_365") == pytest.approx(-30.0)
    rendered(s)
    own.add("prom_yoy", "Promoters", -5.0, "pp+")
    assert not P.insiders(Co(frames), own).checks
    empty = P.insiders(Co(), Section("own", "Owners"))
    assert empty.get("trades") is None and not empty.checks


def test_estimate_against_own_earnings_and_the_other_window() -> None:
    assert P.basis_fault(None, 8.0, 900.0, 1000.0) and P.basis_fault(None, 8.0, 20.0, 1000.0) is None
    rows = estimates(11.0, 10.0, up=4, down=1)
    month = rows[rows["ago"] == 60].assign(ago=30, as_of=date(2026, 12, 2))
    month.loc[month["field"] == "avg", "value"] *= 1.2  # a month ago higher than now: the last month went down
    assert not P.expectations(Co({"estimates": pd.concat([rows, month])})).checks


def test_named_holder_moves() -> None:
    q1, q2 = date(2026, 6, 30), date(2026, 9, 30)
    rows = [
        (q1, 1, "Alpha Fund", "dii", 2.0), (q2, 1, "Alpha Fund", "dii", 3.0),
        (q1, 2, "Beta", "fii", 1.5), (q2, 3, "Gamma", "fii", 1.2),
        (q1, 4, "Invesco India A Fund", "dii", 7.4), (q2, 5, "Invesco India B Fund", "dii", 7.4),
        (date(2026, 10, 31), 1, "Alpha Fund", "dii", 9.0),  # not a quarter end
    ]  # fmt: skip
    df = pd.DataFrame(rows, columns=["period_end", "holder_id", "name", "category", "pct"])
    then, now, moves = P.holder_moves(df)
    assert (then, now) == (q1, q2)
    assert [(m[0], m[4]) for m in moves] == [("Beta", "no longer listed"), ("Gamma", "newly listed"),
                                             ("Alpha Fund", "added")]  # fmt: skip
    assert P.holder_moves(df[df["period_end"] == q2]) is None
    partial = pd.concat([df, pd.DataFrame([(date(2026, 12, 31), 1, "Alpha Fund", "dii", 9.0)], columns=df.columns)])
    assert P.holder_moves(partial)[:2] == (q1, q2)


def test_build_up_names_and_derivatives() -> None:
    assert "long build-up" in P.build_up(5, 10) and "short build-up" in P.build_up(-5, 10)
    assert "covering" in P.build_up(5, -10) and "unwinding" in P.build_up(-5, -10)
    assert P.build_up(0.5, 20) == "no clear build-up"
    assert P.derivatives(Co()).get("oi") is None
    days = [date(2026, 12, 21), AS_OF]
    expiries = [date(2026, 12, 29), date(2027, 1, 25)]
    rows = [(d, "STF", e, "", oi, 101.0) for d, oi in zip(days, (100.0, 150.0), strict=True) for e in expiries]
    rows += [(AS_OF, "STO", expiries[1], k, v, None) for k, v in (("CE", 0.0), ("PE", 5.0))]
    c = Co({"futures": pd.DataFrame(rows, columns=["date", "instrument", "expiry", "option_type", "oi", "close"]),
            "spot": pd.DataFrame({"date": [AS_OF], "close": [100.0]})})  # fmt: skip
    c.prices = pd.Series([90.0, 99.0], index=np.asarray(days, dtype="datetime64[D]"))
    s = P.derivatives(c)
    assert s.get("oi_1w") == pytest.approx(50.0) and s.get("px_1w") == pytest.approx(10.0)
    assert s.get("expiry") == expiries[1] and s.get("premium_year") == pytest.approx(365 / 28)
    assert s.get("pcr") is None  # no call positions
    assert s.get("oi_1m") is None
    c.frames["futures"].loc[c.frames["futures"]["expiry"] == expiries[0], "expiry"] = date(2026, 12, 24)
    rolled = P.derivatives(c)
    assert rolled.get("oi_1w") is None and any("expiry" in g.reason for g in rolled.gaps)
    assert [c.status for c in s.checks] == ["neutral"] and not H.scored(s.checks[0])
    rendered(s)
    assert H.scored(Check("insiders.buying", "x", "good"))
