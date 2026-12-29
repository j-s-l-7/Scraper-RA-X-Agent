"""The book experiment of ``docs/plan/10_BOOK_EXPERIMENT.md``: every combination of book rules on stored scores."""

from __future__ import annotations

import itertools
from dataclasses import astuple, dataclass, fields
from typing import Any

import numpy as np

from ideation.portfolio.exits import RF

SEED = 20261230
BLOCK = 6


@dataclass(frozen=True)
class Book:
    score: str
    year: float
    names: int
    keep: float
    sizing: str
    industry: float
    mix: str
    trend: bool
    stop: bool


GRID: dict[str, tuple[Any, ...]] = {
    "score": ("shipped", "rankavg", "ridge", "forest", "boosted"),
    "year": (0.0, 0.5),
    "names": (15, 25, 40),
    "keep": (0.9, 0.7, 0.5),
    "sizing": ("equal", "invvol"),
    "industry": (1.0, 0.25, 0.15),
    "mix": ("free", "70/20/10", "50/30/20", "34/33/33", "20/30/50"),
    "trend": (False, True),
    "stop": (False, True),
}


def books() -> list[Book]:
    return [Book(*c) for c in itertools.product(*GRID.values())]


@dataclass(frozen=True)
class Month:
    """One decision date. Arrays run over the liquid pool of that date; ``ids`` are columns of the price panel."""

    ids: np.ndarray
    p: dict[tuple[str, float], np.ndarray]
    """(score, weight of the 1Y score) -> rank share 0 to 1, NaN when not ranked"""
    vol: np.ndarray
    up: np.ndarray
    group: np.ndarray
    size: np.ndarray
    """0 large, 1 mid, 2 small"""
    dist: np.ndarray
    path: np.ndarray
    """closes, sessions x panel columns, from this month's trading day to the next one's; forward-filled"""


def places(mix: str, names: int) -> list[int]:
    """Places per size. Rounding differences go to the largest size."""
    if mix == "free":
        return [names] * 3
    n = [round(int(x) / 100 * names) for x in mix.split("/")]
    return [names - n[1] - n[2], n[1], n[2]]


def choose(b: Book, m: Month, held: set[int]) -> np.ndarray:
    """Positions in ``m.ids``: held names that still rank well enough, then the best new ones, within the industry limit."""
    p = m.p[(b.score, b.year)]
    ok = np.isfinite(p)
    mine = np.isin(m.ids, list(held)) if held else np.zeros(len(p), bool)
    first = np.where(mine & ok & (p >= b.keep))[0]
    fresh = np.where(~mine & ok & (m.up if b.trend else True))[0]
    order = [*first[np.argsort(-p[first], kind="stable")], *fresh[np.argsort(-p[fresh], kind="stable")]]
    most = max(1, int(np.floor(b.industry * b.names + 1e-9)))
    room = places(b.mix, b.names)
    out: list[int] = []
    count: dict[Any, int] = {}
    for j in order:
        g = m.group[j]
        if count.get(g, 0) < most and room[m.size[j]] > 0:
            room[m.size[j]] -= 1
            out.append(int(j))
            count[g] = count.get(g, 0) + 1
            if len(out) == b.names:
                break
    return np.array(out, int)


def run(b: Book, months: list[Month], cost: float, pick: Any = None) -> np.ndarray:
    """Net return of every month. ``cost`` is charged on each rupee bought or sold."""
    out = np.zeros(len(months))
    w: dict[int, float] = {}
    entry: dict[int, tuple[float, float]] = {}
    for t, m in enumerate(months):
        chosen = (pick or choose)(b, m, set(w))
        ids = m.ids[chosen]
        raw = 1 / np.clip(m.vol[chosen], 0.1, None) if b.sizing == "invvol" else np.ones(len(chosen))
        size = raw / raw.sum() * min(1.0, len(chosen) / b.names) if len(chosen) else raw
        new = {int(i): float(x) for i, x in zip(ids, size, strict=True)}
        paid = cost * sum(abs(new.get(i, 0) - w.get(i, 0)) for i in {*new, *w})
        cash = 1 - sum(new.values())
        px = m.path[:, ids]
        entry = {int(i): entry.get(int(i), (float(px[0, k]), float(m.dist[chosen[k]]))) for k, i in enumerate(ids)}
        rel = px / px[0]
        n = len(rel)
        end = rel[-1].copy()
        gone = np.zeros(len(ids), bool)
        if b.stop and len(ids):
            level = np.array([c * (1 - d) for c, d in (entry[int(i)] for i in ids)])
            hit = px < level
            hit[-1] = False  # the month-end decision takes over
            gone = hit.any(axis=0)
            at = np.minimum(hit.argmax(axis=0) + 1, n - 1)
            end = np.where(gone, rel[at, np.arange(len(ids))] * (1 - cost) * (1 + RF) ** ((n - 1 - at) / 252), end)
        value = size * end
        total = float(value.sum()) + cash * (1 + RF) ** ((n - 1) / 252)
        out[t] = total - paid - 1
        w = {int(i): float(v) / total for i, v, g in zip(ids, value, gone, strict=True) if not g}
        entry = {i: entry[i] for i in w}
    return out


def draws(k: int, n: int = 5000) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, k, (n, int(np.ceil(k / BLOCK))))
    return ((starts[:, :, None] + np.arange(BLOCK)).reshape(n, -1)[:, :k]) % k


def best_of_all(excess: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """p-value of each row (book) against the distribution of the best t-like statistic among all rows with no edge."""
    k = excess.shape[1]
    mean, sd = excess.mean(axis=1), excess.std(axis=1, ddof=1) / np.sqrt(k)
    count = np.stack([np.bincount(i, minlength=k) for i in idx]) / k
    boot = excess @ count.T
    top = ((boot - mean[:, None]) / sd[:, None]).max(axis=0)
    return np.array([(top >= z).mean() for z in mean / sd])


def fall(r: np.ndarray) -> float:
    v = np.cumprod(1 + np.concatenate([[0.0], r]))
    return float((v / np.maximum.accumulate(v) - 1).min())


def effects(all_books: list[Book], ret: np.ndarray, idx: np.ndarray) -> list[dict[str, Any]]:
    """Every value of a setting against its first value, averaged over all other settings, in points a year."""
    names = [f.name for f in fields(Book)]
    table = np.array([[str(x) for x in astuple(b)] for b in all_books])
    out = []
    for j, name in enumerate(names):
        base = ret[table[:, j] == str(GRID[name][0])].mean(axis=0)
        for v in GRID[name][1:]:
            d = ret[table[:, j] == str(v)].mean(axis=0) - base
            m = d[idx].mean(axis=1)
            p = min(1.0, max(2 * min((m <= 0).mean(), (m >= 0).mean()), 1 / len(m)))
            out.append({"setting": name, "value": v, "against": GRID[name][0], "effect": 1200 * float(d.mean()),
                        "lo": 1200 * float(np.quantile(m, 0.05)), "hi": 1200 * float(np.quantile(m, 0.95)), "p": p})  # fmt: skip
    return out
