"""Stress cases: the index's worst recent windows, its older deep falls, and set shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (1, 5, 21)
PER_LENGTH = 5
DEEP_FALL = -0.15
OLD_FALLS = 5
NAMED = {2008: "global financial crisis", 2009: "global financial crisis", 2020: "March 2020 covid fall"}


def worst_windows(level: np.ndarray, h: int, n: int = PER_LENGTH) -> list[tuple[int, int, float]]:
    """The n worst h-day windows of a level series that share no day: (start row, end row, return), worst first."""
    move = level[h:] / level[:-h] - 1
    out: list[tuple[int, int, float]] = []
    for i in np.argsort(move, kind="stable"):
        if len(out) == n or not move[i] < 0:
            break
        if all(abs(int(i) - s) >= h for s, _, _ in out):
            out.append((int(i), int(i) + h, float(move[i])))
    return out


def falls(level: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, float]]:
    """Every peak-to-trough episode: it starts at a high and ends when that high is passed again."""
    out = []
    peak = trough = float(level.iloc[0])
    peak_at = trough_at = level.index[0]
    for day, x in level.items():
        if x >= peak:
            if trough < peak:
                out.append((peak_at, trough_at, trough / peak - 1))
            peak = trough = float(x)
            peak_at = trough_at = day
        elif x < trough:
            trough, trough_at = float(x), day
    if trough < peak:
        out.append((peak_at, trough_at, trough / peak - 1))
    return out


def old_falls(level: pd.Series, panel_start: pd.Timestamp) -> list[tuple[str, pd.Timestamp, pd.Timestamp, float]]:
    """The deepest falls that bottomed before the stock prices begin, worst first: (name, peak, trough, fall)."""
    old = [f for f in falls(level) if f[1] < panel_start and f[2] <= DEEP_FALL]
    old = sorted(old, key=lambda f: f[2])[:OLD_FALLS]
    return [(NAMED.get(t.year, f"{t:%b %Y} fall"), p, t, x) for p, t, x in old]


def shocks(beta: float, group_w: float, top_w: float, invested: float) -> list[tuple[str, str, float]]:
    """(key, scenario, loss as a positive fraction of capital). The combined case adds the three extra falls."""
    out = []
    if np.isfinite(beta):
        out += [("market10", "Market falls 10%, through beta", beta * 0.10),
                ("market20", "Market falls 20%, through beta", beta * 0.20)]  # fmt: skip
    out += [("group", "Largest industry group falls 20%", group_w * 0.20),
            ("name", "Largest name falls 30% overnight", top_w * 0.30)]  # fmt: skip
    if np.isfinite(beta):
        together = beta * 0.20 + group_w * 0.20 + top_w * 0.30
        out.append(("together", "Market falls 20%, and the group and name falls come on top", together))
    return [(k, s, min(max(x, 0.0), invested)) for k, s, x in out]
