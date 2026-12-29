"""Ledger rules on synthetic prices: entry timing, exits, splits, scoring and the clustered interval."""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from ideation.db.migrate import discover
from ideation.db.writer import guard
from ideation.ledger import marks as M
from ideation.ledger import report as R
from ideation.ledger.book import Rec
from ideation.ledger.cli import rec_from_idea
from tests.unit.p3_store import SPLIT, make_store

# Mon 3 .. Tue 11 Jan 2022 business days, with Wed 5 Jan a holiday.
SESSIONS = np.array(
    ["2022-01-03", "2022-01-04", "2022-01-06", "2022-01-07", "2022-01-10", "2022-01-11"], dtype="datetime64[D]"
)


def at(day: str, hhmm: str = "20:00") -> datetime:
    return datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=M.IST)


@pytest.mark.parametrize(
    ("issued", "entry"),
    [
        (at("2022-01-03", "08:59"), "2022-01-03"),  # before the open: that day's close
        (at("2022-01-03", "09:00"), "2022-01-04"),
        (at("2022-01-03", "16:00"), "2022-01-04"),  # after close
        (at("2022-01-05", "08:00"), "2022-01-06"),  # holiday
        (at("2022-01-08", "08:00"), "2022-01-10"),  # weekend
        (datetime.fromisoformat("2022-01-03T23:00+00:00"), "2022-01-04"),  # UTC evening is 4 Jan 04:30 IST
    ],
)
def test_entry_date_rule(issued: datetime, entry: str) -> None:
    assert str(SESSIONS[M.entry_index(SESSIONS, issued)]) == entry


def test_entry_after_the_last_session_is_pending() -> None:
    assert M.entry_index(SESSIONS, at("2022-01-11")) is None


def _mark(close: list[float], bench: list[float] | None = None, **kw) -> dict:
    c = np.array(close, dtype=float)
    args = {"issued_at": at("2022-01-03", "08:00"), "exit_issued_at": None, "horizon": "1Y", "side": "long"}
    args.update({"cost": 0.5, **kw})
    b = np.array(bench if bench is not None else [100.0] * len(c), dtype=float)
    return M.mark_one(SESSIONS[: len(c)], c, c, b, **args)


def test_open_exit_and_cost() -> None:
    m = _mark([100, 105, 110, 120, 130, 140], [100, 101, 102, 103, 104, 110])
    assert (m["status"], m["exit_date"]) == ("open", None)
    assert m["ret_pct"] == pytest.approx(40) and m["excess_pct"] == pytest.approx(30)
    assert m["net_ret_pct"] == pytest.approx(39.5)
    m = _mark([100, 105, 110, 120, 130, 140], exit_issued_at=at("2022-01-06", "18:00"))
    assert (m["status"], m["exit_date"], m["ret_pct"]) == ("closed", date(2022, 1, 7), pytest.approx(20))


def test_exit_not_yet_tradable_stays_open() -> None:
    assert _mark([100, 101, 102], exit_issued_at=at("2022-01-06", "18:00"))["status"] == "open"


def test_first_later_exit_closes_each_new() -> None:
    recs = pd.DataFrame(
        {"action": ["NEW", "EXIT", "NEW", "EXIT"], "company_id": 1, "horizon": "1Y", "side": "long",
         "issued_at": pd.to_datetime([at(f"2022-01-{d}") for d in ("03", "06", "07", "10")], utc=True)}
    )  # fmt: skip
    got = [M.exit_time(recs, r) for r in recs[recs["action"] == "NEW"].itertuples()]
    assert got == [at("2022-01-06"), at("2022-01-10")]


def test_expiry_and_fixed_ages_ignore_the_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(M.EXPIRY, "3M", 3)
    monkeypatch.setattr(M, "AGES", (1, 4, 99))
    px = [100, 110, 120, 130, 140, 150]
    m = _mark(px, horizon="3M")
    assert (m["status"], m["exit_date"], m["ret_pct"]) == ("expired", date(2022, 1, 7), pytest.approx(30))
    m = _mark(px, horizon="3M", exit_issued_at=at("2022-01-03", "18:00"))
    assert m["status"] == "closed" and m["ret_pct"] == pytest.approx(10)
    assert sorted(m["fixed_age"]) == ["1", "4"] and m["fixed_age"]["4"]["ret"] == pytest.approx(40)
    late = _mark(px, horizon="3M", exit_issued_at=at("2022-01-10", "18:00"))  # an exit after expiry changes nothing
    assert late["status"] == "expired"


def test_suspension_keeps_last_price_and_late_listing_never_uses_an_earlier_one() -> None:
    m = _mark([100, 110, np.nan, np.nan])
    assert m["ret_pct"] == pytest.approx(10) and m["flags"] == ["stale_price"]
    m = _mark([np.nan, 50, 55])
    assert (m["entry_date"], m["entry_price"], m["flags"]) == (date(2022, 1, 4), 50.0, ["entry_delayed"])
    m = _mark([np.nan, np.nan])
    assert m["status"] == "pending" and m["flags"] == ["no_price"]


def test_avoid_call_has_no_net_return() -> None:
    assert _mark([100, 90], side="avoid")["net_ret_pct"] is None


def test_split_between_entry_and_mark_leaves_return_unchanged(tmp_path) -> None:
    store = make_store(tmp_path)
    sid, eff, factor = SPLIT
    issued = at("2018-06-01", "08:00")
    panel, securities, bench = M.load_prices(store, issued.date())
    recs = pd.DataFrame(
        {"rec_id": [1], "issued_at": pd.to_datetime([issued], utc=True), "horizon": ["3M"], "company_id": [sid // 10],
         "security_id": [None], "action": ["NEW"], "side": ["long"]}
    )  # fmt: skip
    (m,) = M.mark_frame(recs, panel, securities, bench, 0.0)
    assert m["entry_date"] < eff < m["exit_date"]
    c = list(panel.security_ids).index(sid)
    days = list(panel.sessions.astype(object))
    i, j = days.index(m["entry_date"]), days.index(m["exit_date"])
    assert m["entry_price"] == pytest.approx(panel.close_raw[i, c])
    raw = panel.close_raw[j, c] / panel.close_raw[i, c]
    assert m["ret_pct"] == pytest.approx((raw / factor - 1) * 100)  # the raw halving is undone


def test_company_with_two_securities_takes_the_one_trading_latest() -> None:
    panel = type("P", (), {})()
    panel.security_ids = np.array([1, 2])
    panel.close_raw = np.array([[10, 20], [11, np.nan]])
    panel.value_cr = np.ones((2, 2))
    securities = pd.DataFrame({"security_id": [1, 2], "company_id": [7.0, 7.0]})
    assert M.pick_column(panel, securities, 7, None) == 0
    assert M.pick_column(panel, securities, 7, 2) == 1
    assert M.pick_column(panel, securities, 8, None) is None


def test_cost_is_the_round_trip_on_one_position() -> None:
    assert 0.2 < M.cost_pct() < 0.4


def test_avoid_side_is_right_when_it_lags() -> None:
    assert R.stats([-5.0, -1.0, 2.0], [date(2022, 1, 1)] * 3, "avoid")["hit_rate"] == pytest.approx(200 / 3)
    assert R.stats([-5.0, -1.0, 2.0], [date(2022, 1, 1)] * 3, "long")["hit_rate"] == pytest.approx(100 / 3)


def test_clustered_bootstrap() -> None:
    rng = np.random.default_rng(1)
    dates = np.repeat(np.arange(10), 25)
    values = rng.normal(0, 5, 10)[dates] + rng.normal(0, 1, len(dates))  # a shared weekly shock
    clustered = R.cluster_bootstrap(values, dates)
    assert clustered == R.cluster_bootstrap(values, dates)
    naive = R.cluster_bootstrap(values, np.arange(len(values)))
    assert clustered[1] - clustered[0] > 2 * (naive[1] - naive[0])
    assert R.cluster_bootstrap(values[:25], dates[:25]) is None


def _row(n: int, **kw) -> dict:
    base = {"horizon": "1Y", "side": "long", "as_of": date(2022, 1, 7), "status": "open", "excess_pct": float(n),
            "net_ret_pct": float(n), "bench_ret_pct": 0.0, "flags": [], "fixed_age": {}, "mark_date": date(2022, 2, 1),
            "issued_at": at("2022-01-07"), "recorded_at": at("2022-01-07")}  # fmt: skip
    return {**base, **kw}


def test_too_early_wording_and_when_it_stops() -> None:
    early = R.render(R.summarise([_row(n) for n in range(5)]))
    assert "too early to judge" in early and "+2.00%" in early and "not available (one issue date)" in early
    assert "written into the ledger" not in early
    enough = [_row(n, as_of=date(2022, 1, 1 + n % 8)) for n in range(32)]
    assert "enough to read" in R.render(R.summarise(enough))
    assert R.summarise(enough)["groups"][0]["since_entry"]["too_early"] is False
    assert R.summarise(enough[:29])["groups"][0]["since_entry"]["too_early"] is True
    late = R.render(R.summarise([_row(1, recorded_at=at("2022-03-01"))]))
    assert "1 of them were written into the ledger" in late


def test_idea_becomes_a_recommendation() -> None:
    idea = {"as_of": date(2022, 1, 7), "horizon": "1Y", "company_id": 3, "symbol": "INVENTED", "side": "long",
            "rank": 2, "conviction": "High", "flags": [], "thesis": {"drivers": {"top": [{"feature": "roic"}]}},
            "invalidation": ["price stop: close below 1,155.12 (25% under 1,540.16, Balanced profile)"]}  # fmt: skip
    rec = rec_from_idea(idea)
    assert isinstance(rec, Rec) and rec.action == "NEW" and rec.levels["stop"] == 1155.12
    assert rec.reasons[1] == "Scored well on: roic."
    avoid = rec_from_idea({**idea, "side": "avoid"})
    assert avoid.action == "AVOID" and avoid.levels == {}


def test_migration_passes_the_write_guard() -> None:
    (m,) = [m for m in discover() if m.version == 70]
    assert guard(m.sql) == m.sql
