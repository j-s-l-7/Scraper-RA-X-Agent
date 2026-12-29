"""Would a stop loss or a profit target have helped? A replay of fixed exit rules on past picks.

The rules were written down before the first run and are all reported; the two "volatility under cost" rules were added
after it, because stops under cost had done better than trailing ones, so their figures are not an independent test. Decisions use closes only and trade at the next
close; money taken out earns the risk-free rate until the holding period ends. Nothing after ``LAST_DATE`` is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ideation.agents.stops import HIGH, LOW, MONTHS, WINDOW
from ideation.portfolio.backtest import LAST_DATE as LAST_DATE

RF = 0.065
SEED = 20261230


@dataclass(frozen=True)
class Rule:
    name: str
    stop: float | None = None
    """distance under the reference price; ``-1`` = the share's own distance, 10% to 20%"""
    trail: bool = False
    target: float | None = None
    market_aware: bool = False
    """a fall that is mostly the market's gets the widest stop"""


RULES = (
    Rule("Hold to the end"),
    Rule("Stop 10% under cost", 0.10), Rule("Stop 15% under cost", 0.15), Rule("Stop 20% under cost", 0.20),
    Rule("Stop by volatility under cost, 10-20%", -1), Rule("Stop by volatility under cost, 20% when the market fell too", -1, False, None, True),
    Rule("Trailing stop 10%", 0.10, True), Rule("Trailing stop 15%", 0.15, True), Rule("Trailing stop 20%", 0.20, True),
    Rule("Trailing stop by volatility, 10-20%", -1, True),
    Rule("Trailing by volatility, 20% when the market fell too", -1, True, None, True),
    Rule("Sell at +15%", None, False, 0.15),
    Rule("Sell at +15%, stop 15% under cost", 0.15, False, 0.15),
    Rule("Sell at +15%, trailing by volatility", -1, True, 0.15),
)  # fmt: skip


def distances(before: np.ndarray) -> np.ndarray:
    """Per column, from the closes up to the decision day; the rule of ``agents/stops.py``."""
    x = np.diff(np.log(before[-WINDOW - 1 :]), axis=0)
    n = np.isfinite(x).sum(axis=0)
    with np.errstate(all="ignore"):
        d = np.clip(MONTHS * np.nanstd(x, axis=0, ddof=1) * np.sqrt(21), LOW, HIGH)
    return np.where(n >= WINDOW // 2, d, HIGH)


def outcome(px: np.ndarray, bench: np.ndarray, dist: np.ndarray, rule: Rule) -> tuple[np.ndarray, np.ndarray]:
    """``px``: sessions x names from the entry close to the end, forward-filled. Returns the total return of each name
    over the whole period and whether it was sold early."""
    n, m = px.shape
    rel = px / px[0]
    hit = np.zeros((n, m), bool)
    if rule.stop is not None:
        d = np.broadcast_to(dist if rule.stop < 0 else rule.stop, (m,))
        ref = np.maximum.accumulate(rel, axis=0) if rule.trail else np.ones_like(rel)
        fall = 1 - rel / ref
        wide = np.broadcast_to(d, (n, m))
        if rule.market_aware:
            top = np.zeros((n, m), int) if not rule.trail else np.maximum.accumulate(np.where(rel >= ref - 1e-12, np.arange(n)[:, None], 0), axis=0)
            market = 1 - bench[:, None] / bench[top]
            wide = np.where(market >= fall / 2, HIGH, wide)
        hit |= fall > wide
    if rule.target is not None:
        hit |= rel >= 1 + rule.target
    hit[-1] = False
    early = hit.any(axis=0)
    out = np.where(early, np.minimum(hit.argmax(axis=0) + 1, n - 1), n - 1)
    ret = rel[out, np.arange(m)] * (1 + RF) ** ((n - 1 - out) / 252)
    return ret - 1, early


def compare(diff: np.ndarray, block: int, n: int = 5000) -> tuple[float, float, float, float]:
    """Mean of a series of dates, its 90% interval and two-sided p, resampling whole blocks of neighbouring dates."""
    rng, k = np.random.default_rng(SEED), len(diff)
    starts = rng.integers(0, k, (n, int(np.ceil(k / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :k] % k
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(diff.mean()), float(lo), float(hi), float(min(1.0, max(p, 1 / n)))


def holm(ps: list[float]) -> list[float]:
    order, out, worst = np.argsort(ps), [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, ps[j] * (len(ps) - i)))
        out[j] = worst
    return out


def replay(close: np.ndarray, bench: np.ndarray, picks: list[tuple[int, np.ndarray]], hold: int) -> list[dict[str, Any]]:
    """``picks``: (row of the decision day, columns bought at the next close)."""
    per = {r.name: [] for r in RULES}
    for at, cols in picks:
        path = close[at + 1 : at + 2 + hold, :][:, cols]
        ok = np.isfinite(path[0])
        path, chosen = path[:, ok], cols[ok]
        for i in range(1, len(path)):
            path[i] = np.where(np.isfinite(path[i]), path[i], path[i - 1])
        d = distances(close[: at + 1, :][:, chosen])
        for r in RULES:
            per[r.name].append(outcome(path, bench[at + 1 : at + 2 + hold], d, r))
    base = np.array([x.mean() for x, _ in per[RULES[0].name]])
    block = max(3, int(np.ceil(hold / 21)))
    rows = []
    for r in RULES:
        by_date = np.array([x.mean() for x, _ in per[r.name]])
        every = np.concatenate([x for x, _ in per[r.name]])
        diff, lo, hi, p = compare(by_date - base, block) if r is not RULES[0] else (0.0, 0.0, 0.0, 1.0)
        rows.append({"rule": r.name, "mean": float(by_date.mean()), "sd_dates": float(by_date.std(ddof=1)), "median": float(np.median(every)), "p5": float(np.quantile(every, 0.05)),
                     "loss20": float((every < -0.2).mean()), "worst_date": float(by_date.min()), "sold_early": float(np.mean([e.mean() for _, e in per[r.name]])), "diff": diff, "lo": lo, "hi": hi, "p": p})
    for row, q in zip(rows[1:], holm([x["p"] for x in rows[1:]]), strict=True):
        row["p_adj"] = q
    return rows
