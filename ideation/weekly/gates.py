# ruff: noqa: E501
"""Checks that stop the weekly run. A failed gate means no pack and no ledger entry, never a quiet warning."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

MAX_LAG = 2
"""Sessions the prices may be behind the last finished one."""
MIN_ROWS = 0.90
MIN_SCORED = 0.90
MIN_RANK_CORR = 0.50
MIN_BUILT = 0.95


@dataclass(frozen=True)
class Gate:
    name: str
    ok: bool
    detail: str


def prices_fresh(bars: pd.DataFrame, today: date, holidays: Collection[date] = ()) -> Gate:
    """``bars``: date, n (rows a day), oldest first. Weekdays that are not known holidays count as sessions."""
    last = bars["date"].iloc[-1]
    missed, d = 0, last + timedelta(days=1)
    while d < today:
        missed += d.weekday() < 5 and d not in holidays
        d += timedelta(days=1)
    return Gate("prices are recent", missed <= MAX_LAG, f"last session {last}, {missed} session(s) missing before today")


def day_complete(bars: pd.DataFrame) -> Gate:
    usual, got = float(bars["n"].iloc[:-1].tail(20).median()), int(bars["n"].iloc[-1])
    return Gate("last day is complete", got >= MIN_ROWS * usual, f"{got} shares priced against {usual:.0f} usually")


def same_day(name: str, got: date | None, want: date) -> Gate:
    return Gate(name, got == want, f"dated {got}, prices to {want}")


def scored(horizon: str, now: pd.Series, before: pd.Series | None) -> list[Gate]:
    """``now`` and ``before``: rank share by company of this and the previous run."""
    if before is None or not len(before):
        return [Gate(f"{horizon} scores exist", len(now) > 0, f"{len(now)} companies; no earlier run to compare with")]
    both = pd.concat([now, before], axis=1, join="inner")
    corr = float(both.iloc[:, 0].corr(both.iloc[:, 1], method="spearman")) if len(both) > 2 else float("nan")
    return [
        Gate(f"{horizon} coverage", len(now) >= MIN_SCORED * len(before), f"{len(now)} companies against {len(before)} last time"),
        Gate(f"{horizon} order is stable", corr >= MIN_RANK_CORR, f"rank correlation {corr:.2f} with the last run"),
    ]


def built(done: int, wanted: int) -> Gate:
    return Gate("company pages", wanted > 0 and done >= MIN_BUILT * wanted, f"{done} of {wanted} built")
