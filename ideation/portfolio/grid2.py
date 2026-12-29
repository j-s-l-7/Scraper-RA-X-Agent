"""The second, short round of the book experiment: size mix, cyclical small companies, warnings of group and market."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np

from ideation.portfolio import grid as G

NAMES, PER_GROUP, KEEP, ENTER = 25, 6, 0.70, 0.75
RULES = G.Book("shipped", 0.0, NAMES, KEEP, "invvol", 0.25, "free", False, True)
GRID = {
    "places": ((13, 7, 5), (9, 8, 8), (18, 4, 3)),
    "cyclical": (True, False),
    "group": (0.0, 0.35, 0.50),
    "market": (0.0, 0.30, 0.40),
}


@dataclass(frozen=True)
class Extra:
    places: tuple[int, int, int]
    cyclical: bool
    group: float
    market: float


def books() -> list[Extra]:
    return [Extra(*c) for c in itertools.product(*GRID.values())]


def choose(x: Extra, m: G.Month, held: set[int], cyclical: np.ndarray) -> np.ndarray:
    p = m.p[("shipped", 0.0)]
    mine = np.isin(m.ids, list(held)) if held else np.zeros(len(p), bool)
    above = {g: m.up[m.group == g].mean() for g in set(m.group)}
    fine = np.array([above[g] >= x.group for g in m.group]) & bool(m.up.mean() >= x.market)
    if not x.cyclical:
        fine &= ~((m.size == 2) & cyclical)
    order = np.argsort(-np.nan_to_num(p, nan=-1), kind="stable")
    out = [int(j) for j in order if mine[j] and p[j] >= KEEP][:NAMES]
    room, count = list(x.places), {}
    for j in out:
        room[m.size[j]] -= 1
        count[m.group[j]] = count.get(m.group[j], 0) + 1
    taken = set(out)
    for spill in (False, True):
        if spill:
            room[0] = NAMES - len(out)
        for j in order:
            if len(out) == NAMES or not p[j] >= ENTER:
                break
            g = m.group[j]
            if int(j) in taken or mine[j] or not fine[j] or room[m.size[j]] <= 0 or count.get(g, 0) >= PER_GROUP:
                continue
            out.append(int(j))
            taken.add(int(j))
            room[m.size[j]] -= 1
            count[g] = count.get(g, 0) + 1
    return np.array(out, int)


def run(x: Extra, months: list[G.Month], cyclical: list[np.ndarray], cost: float) -> np.ndarray:
    turn = iter(cyclical)
    return G.run(replace(RULES), months, cost, pick=lambda _b, m, held: choose(x, m, held, next(turn)))
