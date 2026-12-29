# ruff: noqa: E501
"""Past votes of the foreign agents, for the third round of the book experiment."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ideation.swarm.world import FEWEST, PEERS


def _falling(job: tuple[str, list[tuple[str, str]], list[str]]) -> list[np.ndarray]:
    """1 falling, 0 not, NaN no view, on each date, from closes strictly before it."""
    days = pd.to_datetime(job[2]).to_numpy()
    out = []
    for iso, sym in job[1]:
        row = np.full(len(days), np.nan)
        try:
            d = pd.read_parquet(Path(job[0]) / iso / f"{sym}.parquet", columns=["date", "adj_close"]).dropna()
        except (OSError, ValueError, KeyError):
            out.append(row)
            continue
        px, when = d["adj_close"].to_numpy(float), pd.to_datetime(d["date"]).to_numpy()
        total = np.concatenate([[0.0], np.cumsum(px)])
        for k, n in enumerate(np.searchsorted(when, days)):  # rows before the decision day
            if n >= 200 and (days[k] - when[n - 1]) <= np.timedelta64(10, "D"):
                s50, s200 = (total[n] - total[n - 50]) / 50, (total[n] - total[n - 200]) / 200
                row[k] = float(px[n - 1] < s50 and px[n - 1] < s200)
        out.append(row)
    return out


def past_votes(folder: Path, roster: pd.DataFrame, days: list[str], workers: int = 4) -> dict[str, np.ndarray]:
    kinds = pd.read_parquet(folder / "classification.parquet", columns=["symbol", "industry"]).drop_duplicates("symbol")
    d = roster.merge(kinds, on="symbol", how="left")
    pairs = list(zip(d["iso3"], d["symbol"], strict=True))
    with ProcessPoolExecutor(workers) as pool:
        got = np.array([r for part in pool.map(_falling, [(str(folder / "prices"), pairs[i : i + 150], days) for i in range(0, len(pairs), 150)]) for r in part])
    out = {}
    for group, names in PEERS.items():
        x = got[d["industry"].isin(names).to_numpy()]
        seen = np.isfinite(x).sum(axis=0)
        with np.errstate(all="ignore"):
            out[group] = np.where(seen >= FEWEST, np.nansum(x, axis=0) / np.maximum(seen, 1), np.nan)
    return out
