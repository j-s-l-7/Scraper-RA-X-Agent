"""Writes to the existing ``ideation.portfolio`` / ``portfolio_weight`` / ``backtest`` tables (no migration: shares, rupee
amounts and costs live in ``portfolio.metrics`` jsonb)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ideation.predict.assemble import to_jsonable

PW_COLUMNS = ["portfolio_id", "company_id", "symbol", "w", "w_prev", "pi", "q", "omega", "mu_bl", "cap", "action"]


def previous_portfolio(
    conn: Any, capital: float, profile: str, horizon: str, before: date
) -> tuple[int, pd.Series] | None:
    r = conn.execute(
        "select p.portfolio_id from ideation.portfolio p join ideation.run r on r.run_id = p.run_id"
        " where p.capital_inr = %s and p.profile = %s and p.horizon = %s and p.as_of < %s and r.status = 'ok'"
        " order by p.as_of desc, p.portfolio_id desc limit 1", (capital, profile, horizon, before)).fetchone()  # fmt: skip
    if not r:
        return None
    rows = conn.execute(
        "select company_id, w from ideation.portfolio_weight where portfolio_id = %s", (r[0],)
    ).fetchall()
    return int(r[0]), pd.Series({int(c): float(w) for c, w in rows}, dtype=float)


def write_portfolio(conn: Any, run_id: int, as_of: date, profile: str, horizon: str, capital: float, params: dict[str, Any],
                    metrics: dict[str, Any], holdings: pd.DataFrame, prev_id: int | None, w_prev: pd.Series | None) -> int:  # fmt: skip
    row = conn.execute(
        "insert into ideation.portfolio (run_id, as_of, profile, horizon, capital_inr, params, metrics, prev_portfolio_id)"
        " values (%s, %s, %s, %s, %s, %s, %s, %s) returning portfolio_id",
        (run_id, as_of, profile, horizon, capital, json.dumps(params, allow_nan=False), json.dumps(metrics, allow_nan=False), prev_id),
    ).fetchone()  # fmt: skip
    pid = int(row[0])
    rows = []
    for cid, r in holdings.iterrows():
        prev = float(w_prev.get(cid, 0.0)) if w_prev is not None else None
        action = (
            "Buy"
            if not prev
            else ("Add" if r["weight"] > 1.25 * prev else "Trim" if r["weight"] < 0.75 * prev else "Hold")
        )
        rows.append((pid, int(cid), r["symbol"], float(r["weight"]), prev, float(r["pi"]), float(r["q"]), float(r["omega"]),
                     float(r["mu_bl"]), float(r["cap"]), action))  # fmt: skip
    conn.copy_rows("ideation.portfolio_weight", PW_COLUMNS, rows)
    return pid


def write_backtest(conn: Any, run_id: int, kind: str, horizon: str, profile: str | None, config: dict[str, Any], lo: date, hi: date,
                   summary: dict[str, Any], disclosures: list[str], report_path: str) -> int:  # fmt: skip
    r = conn.execute(
        "insert into ideation.backtest (run_id, kind, horizon, profile, config, period, summary, disclosures, report_path)"
        " values (%s, %s, %s, %s, %s, daterange(%s, %s, '[]'), %s, %s, %s) returning backtest_id",
        (run_id, kind, horizon, profile, json.dumps(config, allow_nan=False), lo, hi, json.dumps(summary, allow_nan=False), disclosures,
         report_path),
    ).fetchone()  # fmt: skip
    return int(r[0])


def latest_pick_backtest(conn: Any, capital: float) -> dict[str, Any] | None:
    r = conn.execute("select summary from ideation.backtest where kind = 'pick' and (config->>'capital')::numeric = %s"
                     " order by backtest_id desc limit 1", (capital,)).fetchone()  # fmt: skip
    return dict(r[0]) if r and r[0] else None


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return jsonable(x.to_dict())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return to_jsonable(x) if x is not None and not isinstance(x, (str, int, bool)) else x
