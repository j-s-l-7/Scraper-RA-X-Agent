"""The ledger in Postgres. Everything runs inside a transaction that is rolled back, triggers and all."""

from __future__ import annotations

from datetime import date, datetime

import psycopg
import pytest

from ideation.ledger import book, marks, report
from ideation.ledger.book import Rec

pytestmark = pytest.mark.lake
WEEK = date(1999, 1, 8)
CID = -7001  # no real company


def at(day: str) -> datetime:
    return datetime.fromisoformat(f"{day}T20:00").replace(tzinfo=marks.IST)


def rec(action: str = "NEW", **kw) -> Rec:
    return Rec(**{"as_of": WEEK, "horizon": "1Y", "company_id": CID, "symbol": "INVENTED", "action": action,
                  "side": "long", "reasons": ("Because.",), "levels": {"stop": 1.0}, **kw})  # fmt: skip


@pytest.mark.parametrize(
    "sql",
    [
        "update ideation.recommendation set symbol = 'X' where company_id = -7001",
        "delete from ideation.recommendation where company_id = -7001",
        "truncate ideation.recommendation cascade",
    ],
)
def test_trigger_refuses_change(ddl_sandbox: psycopg.Connection, sql: str) -> None:
    book.record(ddl_sandbox, None, at("1999-01-08"), [rec()], "weekly")
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"), ddl_sandbox.transaction():
        ddl_sandbox.execute(sql)


def test_first_publication_stands(ddl_sandbox: psycopg.Connection) -> None:
    assert book.record(ddl_sandbox, None, at("1999-01-08"), [rec()], "weekly") == (1, 0)
    assert book.record(ddl_sandbox, None, at("1999-01-09"), [rec(symbol="LATER")], "weekly") == (0, 1)
    assert book.history(ddl_sandbox, [CID])["symbol"].tolist() == ["INVENTED"]


def test_open_positions_and_marks(ddl_sandbox: psycopg.Connection) -> None:
    db = ddl_sandbox
    book.record(db, None, at("1999-01-08"), [rec()], "weekly")
    got = book.open_positions(db, "1Y")
    mine = got[got["company_id"] == CID]
    assert mine["reasons"].iloc[0] == ["Because."] and mine["levels"].iloc[0] == {"stop": 1.0}
    m = dict.fromkeys(marks.MARK_COLUMNS) | {"rec_id": int(mine["rec_id"].iloc[0]), "mark_date": date(1999, 2, 1),
                                             "status": "open", "flags": ["stale_price"], "fixed_age": {},
                                             "excess_pct": 1.0}  # fmt: skip
    marks.write_marks(db, [m])
    marks.write_marks(db, [m | {"excess_pct": 2.0}])  # recomputed, not duplicated
    assert book.history(db, [CID])["excess_pct"].tolist() == [2.0]
    assert report.summary(db)["n"] >= 1
    book.record(db, None, at("1999-01-15"), [rec("EXIT", as_of=date(1999, 1, 15))], "weekly")
    assert CID not in book.open_positions(db, "1Y")["company_id"].tolist()
