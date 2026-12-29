"""The append-only record: what was recommended and when. Nothing here changes a row once written."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd
from psycopg.types.json import Jsonb


@dataclass(frozen=True)
class Rec:
    """One recommendation; ``issued_at``, ``source`` and ``run_id`` are given per batch to :func:`record`."""

    as_of: date
    horizon: str
    company_id: int
    symbol: str
    action: str
    side: str
    security_id: int | None = None
    conviction: str | None = None
    weight: float | None = None
    reasons: tuple[str, ...] = ()
    levels: dict[str, Any] = field(default_factory=dict)


def record(conn: Any, run_id: int | None, issued_at: datetime, recs: Iterable[Rec], source: str) -> tuple[int, int]:
    """Insert ``recs``; returns ``(inserted, already_on_record)``. The first publication of a week stands."""
    if issued_at.tzinfo is None:
        raise ValueError("issued_at must carry a time zone")
    inserted = total = 0
    with conn.transaction():
        for r in recs:
            total += 1
            row = conn.execute(
                "insert into ideation.recommendation (as_of, issued_at, horizon, company_id, symbol, security_id,"
                " action, side, conviction, weight, reasons, levels, source, run_id)"
                " values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
                " on conflict (as_of, horizon, company_id, source) do nothing returning rec_id",
                (r.as_of, issued_at, r.horizon, r.company_id, r.symbol, r.security_id, r.action, r.side, r.conviction,
                 r.weight, Jsonb(list(r.reasons)), Jsonb(r.levels), source, run_id),
            ).fetchone()  # fmt: skip
            inserted += row is not None
    return inserted, total - inserted


_WITH_MARK = (
    "select r.*, m.mark_date, m.entry_date, m.entry_price, m.exit_date, m.ret_pct, m.bench_ret_pct, m.excess_pct,"
    " m.net_ret_pct, m.status, m.flags, m.fixed_age from ideation.recommendation r"
    " left join lateral (select * from ideation.recommendation_mark x where x.rec_id = r.rec_id"
    " order by x.mark_date desc limit 1) m on true"
)


def frame(conn: Any, query: str, params: Any = None) -> pd.DataFrame:
    cur = conn.execute(query, params)
    return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


def open_positions(conn: Any, horizon: str, side: str = "long") -> pd.DataFrame:
    """Every NEW (or AVOID, for the avoid side) without a later EXIT for the same company and horizon, with its original
    reasons and levels and its latest mark.
    A position past its holding period stays here until exited; its ``status`` then says ``expired``."""
    return frame(
        conn,
        f"{_WITH_MARK} where r.action = %s and r.horizon = %s"
        " and not exists (select 1 from ideation.recommendation e"
        " where e.action = 'EXIT' and e.horizon = r.horizon and e.company_id = r.company_id and e.side = r.side"
        " and e.issued_at > r.issued_at) order by r.issued_at, r.rec_id",
        ("NEW" if side == "long" else "AVOID", horizon),
    )


def history(conn: Any, company_ids: Iterable[int]) -> pd.DataFrame:
    """Everything ever said about these companies, oldest first, each row with its latest mark."""
    return frame(
        conn,
        f"{_WITH_MARK} where r.company_id = any(%s) order by r.company_id, r.issued_at, r.rec_id",
        ([int(i) for i in company_ids],),
    )


def all_with_marks(conn: Any) -> pd.DataFrame:
    """The scored actions (NEW and AVOID) with their latest mark."""
    return frame(conn, f"{_WITH_MARK} where r.action in ('NEW', 'AVOID') order by r.rec_id")
