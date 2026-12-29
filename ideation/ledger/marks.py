"""Score recommendations from prices only.

Rules. Entry is the close of the first session that opens after ``issued_at`` (IST): a recommendation issued before
09:00 on a session day gets that day's close. Exit is the same rule applied to the first later EXIT; without one a
position expires after 252 (1Y) or 63 (3M) sessions. Returns use the snapshot's back-adjusted close, which covers
splits, bonuses AND dividends (``PitView.factors`` includes them by default). The benchmark is the Nifty 500 PRICE
index, so excess return is flattered by about the index dividend yield on long calls and penalised on avoid calls.
A name with no price keeps its last known one and is flagged, never dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb

from ideation.ledger.book import frame
from ideation.portfolio.config import load_costs
from ideation.portfolio.costs import round_trip

IST = ZoneInfo("Asia/Kolkata")
BEFORE_OPEN = time(9, 0)
EXPIRY = {"1Y": 252, "3M": 63}
AGES = (21, 63, 126, 252)
POSITION_INR = 50_000.0
BENCH_CODE = "^CRSLDX"
MARK_COLUMNS = ("entry_date", "entry_price", "exit_date", "ret_pct", "bench_ret_pct", "excess_pct", "net_ret_pct",
                "status", "flags", "fixed_age")  # fmt: skip


def entry_index(sessions: np.ndarray, issued_at: datetime) -> int | None:
    """Position of the first session that opens after ``issued_at``; None if the prices do not reach it yet."""
    local = issued_at.astimezone(IST)
    day = np.datetime64(local.date(), "D")
    if day < sessions[0]:
        raise ValueError(f"issued {day}, before the price history starts ({sessions[0]})")
    i = int(np.searchsorted(sessions, day, side="left" if local.time() < BEFORE_OPEN else "right"))
    return i if i < len(sessions) else None


def cost_pct(costs: dict[str, Any] | None = None) -> float:
    """Retail round trip on one position, as a percent of it."""
    return round_trip(POSITION_INR, costs or load_costs()) / POSITION_INR * 100.0


def _returns(adj: np.ndarray, bench: np.ndarray, start: int, end: int) -> tuple[float, float | None, float | None, int]:
    """(return, benchmark return, excess, session of the price used) from ``start`` to ``end``, in percent."""
    last = start + int(np.flatnonzero(~np.isnan(adj[start : end + 1]))[-1])
    ret = float(adj[last] / adj[start] - 1) * 100
    b = float(bench[end] / bench[start] - 1) * 100
    if not np.isfinite(b):
        return ret, None, None, last
    return ret, b, ret - b, last


def mark_one(
    sessions: np.ndarray,
    close_raw: np.ndarray,
    close_adj: np.ndarray,
    bench: np.ndarray,
    *,
    issued_at: datetime,
    exit_issued_at: datetime | None,
    horizon: str,
    side: str,
    cost: float,
) -> dict[str, Any]:
    """One recommendation against one security's price column. ``bench`` is NaN where the index has no value."""
    out: dict[str, Any] = dict.fromkeys(MARK_COLUMNS)
    out.update(status="pending", flags=[], fixed_age={})
    i = entry_index(sessions, issued_at)
    if i is None:
        return out
    traded = np.flatnonzero(~np.isnan(close_raw[i:]))
    if not len(traded):
        out["flags"] = ["no_price"]
        return out
    j = i + int(traded[0])  # never an earlier price: it was not available to a buyer
    flags = ["entry_delayed"] if j > i else []
    filled = pd.Series(bench).ffill().to_numpy()
    last_i = len(sessions) - 1
    expiry = j + EXPIRY[horizon]
    k = entry_index(sessions, exit_issued_at) if exit_issued_at is not None else None
    if k is not None and k <= expiry:
        end, status = max(k, j), "closed"
    elif expiry <= last_i:
        end, status = expiry, "expired"
    else:
        end, status = last_i, "open"
    ret, b, excess, used = _returns(close_adj, filled, j, end)
    if used < end:
        flags.append("stale_price")
    if b is None:
        flags.append("no_benchmark")
    elif np.isnan(bench[end]):
        flags.append("stale_benchmark")
    ages = {}
    for age in AGES:
        if j + age <= last_i:
            r, br, ex, u = _returns(close_adj, filled, j, j + age)
            ages[str(age)] = {"ret": r, "bench": br, "excess": ex, "stale": u < j + age}
    out.update(
        entry_date=sessions[j].astype(object),
        entry_price=float(close_raw[j]),
        exit_date=sessions[end].astype(object) if status != "open" else None,
        ret_pct=ret,
        bench_ret_pct=b,
        excess_pct=excess,
        net_ret_pct=ret - cost if side == "long" else None,
        status=status,
        flags=flags,
        fixed_age=ages,
    )
    return out


def pick_column(panel: Any, securities: pd.DataFrame, company_id: int, security_id: Any) -> int | None:
    """Panel column of the recommended security, else of the company's security that traded most recently."""
    col = {int(s): n for n, s in enumerate(panel.security_ids)}
    if not pd.isna(security_id) and int(security_id) in col:
        return col[int(security_id)]
    ids = securities.loc[securities["company_id"] == company_id, "security_id"]
    best: tuple[int, float, int] | None = None
    for c in (col[int(s)] for s in ids if int(s) in col):
        rows = np.flatnonzero(~np.isnan(panel.close_raw[:, c]))
        if len(rows):
            key = (int(rows[-1]), float(panel.value_cr[rows[-1], c]), c)
            best = key if best is None or key > best else best
    return None if best is None else best[2]


def exit_time(recs: pd.DataFrame, row: Any) -> datetime | None:
    """``issued_at`` of the first EXIT after ``row`` for the same company, horizon and side."""
    m = recs[
        (recs["action"] == "EXIT")
        & (recs["company_id"] == row.company_id)
        & (recs["horizon"] == row.horizon)
        & (recs["side"] == row.side)
        & (recs["issued_at"] > row.issued_at)
    ]
    return None if m.empty else m["issued_at"].min().to_pydatetime()


def mark_frame(
    recs: pd.DataFrame, panel: Any, securities: pd.DataFrame, bench: pd.Series, cost: float
) -> list[dict[str, Any]]:
    """Marks for every NEW and AVOID in ``recs``. ``bench`` is indexed by date."""
    b = bench.reindex(panel.sessions.astype("datetime64[D]").astype(object)).to_numpy(dtype=float)
    out = []
    for row in recs[recs["action"].isin(["NEW", "AVOID"])].itertuples(index=False):
        c = pick_column(panel, securities, int(row.company_id), row.security_id)
        nothing = np.full(len(panel.sessions), np.nan)
        mark = mark_one(
            panel.sessions,
            nothing if c is None else panel.close_raw[:, c],
            nothing if c is None else panel.close_adj[:, c],
            b,
            issued_at=row.issued_at.to_pydatetime(),
            exit_issued_at=exit_time(recs, row),
            horizon=row.horizon,
            side=row.side,
            cost=cost,
        )
        if c is None and mark["flags"]:
            mark["flags"] = ["no_security"]
        out.append({"rec_id": int(row.rec_id), "mark_date": panel.sessions[-1].astype(object), **mark})
    return out


def load_prices(store: Any, earliest: date) -> tuple[Any, pd.DataFrame, pd.Series]:
    """Panel from just before ``earliest`` to the snapshot's last session, the security map and the benchmark."""
    from ideation.pit.contract import PitStore

    live = PitStore(store.snapshot_dir, mode="live")
    cal = live.calendar
    anchor = cal.good[-1].astype(object)
    view = live.as_of(anchor, record=False)
    panel = view.price_panel(cal.n_good_between(earliest, anchor) + 2)
    idx = view.macro([BENCH_CODE])
    return panel, view.securities(), pd.Series(idx["value"].to_numpy(dtype=float), index=idx["date"].to_numpy())


_UPSERT = (
    f"insert into ideation.recommendation_mark (rec_id, mark_date, {', '.join(MARK_COLUMNS)})"
    f" values ({', '.join(['%s'] * (2 + len(MARK_COLUMNS)))}) on conflict (rec_id, mark_date) do update set "
    + ", ".join(f"{c} = excluded.{c}" for c in MARK_COLUMNS)
)


def write_marks(conn: Any, marks: Sequence[dict[str, Any]]) -> None:
    with conn.transaction():
        for m in marks:
            values = [Jsonb(m[c]) if c == "fixed_age" else m[c] for c in MARK_COLUMNS]
            conn.execute(_UPSERT, [m["rec_id"], m["mark_date"], *values])


def run_mark(conn: Any, store: Any) -> list[dict[str, Any]]:
    """Recompute and store the marks of everything on record."""
    recs = frame(
        conn,
        "select rec_id, issued_at, horizon, company_id, security_id, action, side from ideation.recommendation"
        " where action in ('NEW', 'AVOID', 'EXIT') order by rec_id",
    )
    if recs.empty:
        return []
    recs["issued_at"] = pd.to_datetime(recs["issued_at"], utc=True)
    earliest = recs["issued_at"].min().tz_convert(IST).date()
    marks = mark_frame(recs, *load_prices(store, earliest), cost_pct())
    write_marks(conn, marks)
    return marks
