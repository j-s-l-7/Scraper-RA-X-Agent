# ruff: noqa: E501
"""Who the agents are: every listed Indian company in full, and the most traded companies of other markets by price only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TOTAL = 11_000
MIN_USD = 100_000.0
"""median traded value a day; below it a price says little"""
MAX_AGE = 10
STATS = ["symbol", "iso3", "last_date", "last_close", "ret_1y", "vol_1y", "max_drawdown", "traded_value_3m_usd", "stale", "quality_flag"]
CHARS = ["symbol", "ret_1m", "mom_6_1", "mom_12_1", "vol_3m", "high52", "beta_36m"]


def abroad(folder: Path, room: int) -> pd.DataFrame:
    """The ``room`` most traded companies outside India with fresh, unflagged prices. Read only; empty when the other
    project's data are not on this machine."""
    paths = [folder / f"{n}.parquet" for n in ("company", "company_stats", "characteristics_latest")]
    if not all(p.is_file() for p in paths):
        return pd.DataFrame(columns=["symbol", "iso3", "name"])
    names = pd.read_parquet(paths[0], columns=["symbol", "name", "currency"]).drop_duplicates("symbol")
    d = pd.read_parquet(paths[1], columns=STATS).merge(names, on="symbol").merge(pd.read_parquet(paths[2], columns=CHARS).drop_duplicates("symbol"), on="symbol", how="left")
    last = pd.to_datetime(d["last_date"])
    fresh = last >= last.max() - pd.Timedelta(days=MAX_AGE)
    ok = fresh & ~d["stale"].astype(bool) & ~d["quality_flag"].astype(bool) & (d["iso3"] != "IND") & (d["traded_value_3m_usd"] >= MIN_USD) & d["name"].notna()
    return d[ok].sort_values("traded_value_3m_usd", ascending=False).drop_duplicates("name").head(max(room, 0)).reset_index(drop=True)


def price_stance(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """What a price-only agent can say. It is never a call to buy: there are no accounts, filings or ranking behind it."""
    mom, high = d["mom_12_1"].astype(float), d["high52"].astype(float)
    month = d["ret_1m"].astype(float) / (d["vol_3m"].astype(float) / np.sqrt(12))
    up, down = (mom > 0) & (high > 0.85), (mom < 0) & (high < 0.7)
    stance = np.select([mom.isna(), up, down], ["no view", "rising", "falling"], "mixed")
    why = [
        "too little history" if s == "no view" else f"{100 * m:+.0f}% over a year to last month, {100 * (1 - h):.0f}% under its 52-week high"
        + (f"; an unusual month ({100 * r:+.0f}%)" if abs(z) > 2 else "")
        for s, m, h, r, z in zip(stance, mom, high, d["ret_1m"].astype(float), month.fillna(0), strict=True)
    ]
    return stance, why


def full_ids(table: pd.DataFrame) -> list[int]:
    return [int(i) for i in table.index]


def agent_id(company_id: int) -> str:
    return f"IND:{company_id}"


def clean(row: Any) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in row.items() if isinstance(v, int | float | np.floating) and np.isfinite(v)}
