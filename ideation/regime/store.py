"""Stores the market regime and the sector rotation of one date (``ideation.regime_snapshot``, ``sector_rotation``)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pandas as pd

ROTATION_COLUMNS = ["as_of", "group_type", "group_code", "rs_ratio", "rs_mom", "quadrant", "n_members", "run_id"]


def _num(x: Any) -> float | None:
    return None if pd.isna(x) else float(x)


def write_state(conn: Any, run_id: int, anchor: date, regime: dict[str, float], labels: dict[str, str],
                rrg: pd.DataFrame) -> int:  # fmt: skip
    """Replaces the rows of ``anchor``. ``conn`` is a guarded writer connection. Returns the rotation row count."""
    metrics = json.dumps({k: _num(v) for k, v in regime.items()})
    conn.execute(
        "insert into ideation.regime_snapshot (as_of, run_id, metrics, labels) values (%s, %s, %s, %s) "
        "on conflict (as_of) do update set run_id = excluded.run_id, metrics = excluded.metrics, "
        "labels = excluded.labels",
        (anchor, run_id, metrics, json.dumps(labels)),
    )
    conn.execute("delete from ideation.sector_rotation where as_of = %s", (anchor,))
    rows = [(anchor, r.group_type, r.group_code, _num(r.rs_ratio), _num(r.rs_mom),
             None if pd.isna(r.quadrant) else r.quadrant, None if pd.isna(r.n_members) else int(r.n_members), run_id)
            for r in rrg.itertuples()]  # fmt: skip
    return conn.copy_rows("ideation.sector_rotation", ROTATION_COLUMNS, rows)
