"""The stop-loss rule: how far under its cost a share may close before the call ends.

The distance is one and a half times the share's usual monthly move, never less than 10% or more than 20%, fixed when
the call is issued. Two things move it. Trouble at the company (the evidence has turned cautious) tightens it to 10%,
because that kind of fall tends to be lasting. A fall that is at least half the market's, with the evidence intact,
widens it to 20%. Past 20% it always sells.

It sits under the cost and does not follow the price up: in the replay (``portfolio/exits.py``) stops that followed the
peak, and selling at a fixed profit, gave up more return than stops under cost. A stop limits a loss. It cannot sell
before a fall, and a price gap can go straight through it.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

LOW, HIGH = 0.10, 0.20
MONTHS = 1.5
WINDOW = 126
SINCE = date(2026, 12, 28)
"""Calls issued before the rule existed are measured from this day's close, not from their own cost."""
OWN, TIGHT, WIDE = "the share's own swings", "the evidence has turned cautious", "most of the fall is the market's"


def distance(px: pd.Series) -> float:
    """From closes adjusted for splits and bonuses. A share with too little history gets the widest stop."""
    moves = np.log(px.dropna()).diff().dropna().iloc[-WINDOW:]
    if len(moves) < WINDOW // 2:
        return HIGH
    return float(np.clip(MONTHS * moves.std() * np.sqrt(21), LOW, HIGH))


def reference(px: pd.Series, issued: date) -> tuple[pd.Timestamp, float] | None:
    """The day and close the stop is measured from: the first close after the call, when it could be bought."""
    px = px.dropna()
    old = issued < SINCE
    after = px[px.index >= pd.Timestamp(SINCE)] if old else px[px.index > pd.Timestamp(issued)]
    if after.empty:
        return None if px.empty else (px.index[-1], float(px.iloc[-1]))
    return after.index[0], float(after.iloc[0])


def level(px: pd.Series, issued: date, own: float | None = None, *, cautious: bool = False, paid: tuple[date, float] | None = None, market: pd.Series | None = None) -> tuple[float, float, str] | None:  # noqa: E501
    """``(stop, distance, why)`` today, on the share basis of ``px``. ``paid`` is the day and average price of a real
    holding, when there is one; ``market`` is an index of the typical share."""
    ref = (pd.Timestamp(paid[0]), paid[1]) if paid else reference(px, issued)
    if ref is None:
        return None
    day, cost = ref
    own = own or distance(px[px.index <= day])
    d, why = own, OWN
    fall = 1 - float(px.dropna().iloc[-1]) / cost
    if cautious:
        d, why = LOW, TIGHT
    elif market is not None and fall > 0:
        m = market[market.index >= day].dropna()
        if len(m) and 1 - float(m.iloc[-1] / m.iloc[0]) >= fall / 2:
            d, why = HIGH, WIDE
    return cost * (1 - d), d, why
