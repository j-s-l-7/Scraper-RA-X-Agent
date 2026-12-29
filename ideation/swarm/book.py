# ruff: noqa: E501
"""The daily decision on every holding and candidate: buy, buy more, hold, sell some, sell all. No database here.

Settings come from ``docs/plan/10_BOOK_EXPERIMENT.md``. The ranking picks and orders names; the evidence of the full
agents may shrink a holding, hold a purchase back, or (with a falling price) end it. It never adds a name by itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ideation.weekly.policy import COOL_OFF, KEEP_RANK, Open, View, exits, promoters_sold

NAMES = 10
MIX = (10, 4, 0)
"""most places for large (100 largest), mid (101-250) and small (251-500) companies; anything smaller is a micro cap.
The owner wants few names, large and mid only, most of the book in large ones. Ten did best of 1, 3, 5, 10 and 25 on past
data. To let small companies in again, give them places: the rules below for them then apply."""
TOP = 5
"""the strongest purchases are marked, so that the record can compare them with the rest"""
FUND_HOUSES = 2
"""a small company needs small cap schemes of this many fund houses among its holders"""
CYCLICAL = {
    "Metals & Mining", "Oil, Gas & Consumable Fuels", "Chemicals", "Construction Materials", "Construction", "Realty", "Automobile and Auto Components",
    "Capital Goods", "Textiles", "Forest Materials", "Consumer Durables", "Transport Services", "Leisure Services", "Capital Markets", "Agricultural Food & other Products", "Diversified",
}  # fmt: skip
"""industry groups and industries whose profits swing with commodity prices, building, vehicle and travel demand or markets"""
ENTER = 0.75
"""least rank for a purchase; a holding leaves under 0.70"""
SIZES = ("large", "mid", "small", "micro")
PER_INDUSTRY = 3
CAP = 0.13
ADD_RANK = 0.90
GAIN_REVIEW = 0.15
BAND = 0.01
"""a change of target smaller than one point of the book is not worth its costs"""
REST = 5
"""sessions between two size changes of one holding"""
PATIENCE = 3
"""evenings in a row a rank must be under the line before it ends a holding"""


@dataclass(frozen=True)
class Held:
    company_id: int
    symbol: str
    issued: str
    weight: float
    gain: float
    levels: dict[str, Any]
    rested: bool = True
    waiting: str = ""
    """an order from an earlier evening that has not been traded yet; nothing new is decided until it is"""


@dataclass(frozen=True)
class Name:
    """A company the book may hold today."""

    company_id: int
    symbol: str
    rank: float | None
    """share of the pool it beats on the 3M score"""
    size: int
    group: str
    away: float
    """stop distance for a purchase today"""
    view: View
    above50: bool = True
    schemes: int = 0
    """mutual fund schemes named among the holders (1% or more)"""
    houses: int = 0
    """fund houses whose small cap scheme is among them"""
    cyclical: bool = False
    crowd: tuple[str, ...] = ()
    """warnings of the other agents: the industry in India, the same trade abroad"""
    says: tuple[str, str] = ("", "")
    """the company's own agent before the book decides: its stance and the reason"""


@dataclass(frozen=True)
class Order:
    company_id: int
    symbol: str
    action: str
    target: float
    now: float
    reasons: tuple[str, ...]
    levels: dict[str, Any] = field(default_factory=dict)


def pool(table: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """The names the experiment covered: the 500 most traded, less micro caps. Rank is taken again inside it."""
    size = table["mcap"].rank(ascending=False)
    ok = (size <= 500) & (table["adv20"].rank(ascending=False) <= 500) & (table["close"] >= 20)
    out = pd.DataFrame({"size": pd.cut(size, [0, 100.5, 250.5, 500.5, float("inf")], labels=False), "group": table["industry_group"].fillna("not classified")})
    out["rank"] = score.reindex(table.index[ok]).rank(pct=True)
    out["in_pool"] = ok
    return out


def base_weight(n: Name) -> float:
    """Equal parts; half of one when the evidence is cautious."""
    return 1 / NAMES * (0.5 if n.view.verdict == "cautious" else 1.0)


def _words(x: float) -> str:
    return f"{100 * x:.1f}%"


def refuse(n: Name) -> list[str]:
    """Why a well-ranked name is not bought today."""
    v, out = n.view, []
    if v.event:
        out.append(f"the ranking read its price history wrongly: {v.event}")
    if v.sold:
        out.append(f"it was sold on {v.sold} and waits {COOL_OFF} days")
    if not v.tradable:
        out.append("it is below the liquidity floor")
    if not n.schemes:
        out.append("no mutual fund scheme is named among its holders of 1% or more")
    elif n.size == 2 and n.houses < FUND_HOUSES:
        out.append(f"it is a small company and small cap schemes of {n.houses or 'no'} fund house{'' if n.houses == 1 else 's'} hold 1% or more; {FUND_HOUSES} are needed")
    if n.size == 2 and n.cyclical:
        out.append("it is a small company in a cyclical industry")
    if promoters_sold(v):
        out.append(f"promoters cut their holding by {-(v.promoter_qoq or 0):.1f} points last quarter")
    if v.verdict == "cautious":
        out.append("the evidence is cautious" + (f" ({'; '.join(v.against[:2])})" if v.against else ""))
    elif v.verdict is None or v.verdict.startswith("not enough"):
        out.append("there is not enough data for a view")
    elif v.verdict != "favourable":
        out.append(f"the evidence is {v.verdict}, and a book this small only buys on favourable evidence")
    if n.says[0] in ("avoid", "wait") and v.verdict != "cautious":
        out.append(f"its own agent says {n.says[0]}: {n.says[1]}")
    if len(n.crowd) > 1:
        out.append("the other agents warn: " + " and ".join(n.crowd))
    return out


def _held(h: Held, n: Name, low_days: int) -> Order:
    v, rank = n.view, n.rank
    if h.waiting:
        return Order(h.company_id, h.symbol, "HOLD", h.weight, h.weight, (h.waiting,), h.levels)
    kept = View(**{**v.__dict__, "rank": {**v.rank, "3M": rank if rank is None or rank >= KEEP_RANK or low_days >= PATIENCE else KEEP_RANK}})
    why = exits(Open(h.company_id, h.symbol, "3M", "long", h.issued, h.levels, "open"), kept)
    if why:
        return Order(h.company_id, h.symbol, "EXIT", 0.0, h.weight, tuple(why), h.levels)
    target, note = base_weight(n), []
    if v.verdict == "cautious":
        note.append("The evidence has turned cautious" + (f" ({'; '.join(v.against[:2])})" if v.against else "") + ", so the holding is halved.")
    if h.gain >= GAIN_REVIEW and ((rank or 0) < ADD_RANK or not n.above50):
        target /= 2
        note.append(f"It is up {_words(h.gain)} on cost and " + ("no longer in the top tenth" if (rank or 0) < ADD_RANK else "has slipped under its 50-day average") + ", so half the target is taken off.")
    where = f"Ranks above {100 * (rank or 0):.0f}% of the pool." if rank is not None else "Not ranked today."
    if rank is not None and rank < KEEP_RANK:
        note.append(f"Its rank is under the line; it is sold if that lasts {PATIENCE} evenings (now {low_days}).")
    over = h.weight > CAP + BAND
    if h.rested or over:
        if h.weight - target > BAND and (note or over or h.weight - target > target / 2):
            return Order(h.company_id, h.symbol, "TRIM", min(target, CAP), h.weight, tuple([*note, f"The holding is {_words(h.weight)} of the book against a target of {_words(min(target, CAP))}.", where]), h.levels)
        room = v.close is not None and v.stop is not None and v.close > v.stop * (1 + n.away / 2)
        if target - h.weight > max(BAND, target / 4) and (rank or 0) >= ADD_RANK and room and not note and not refuse(n):
            return Order(h.company_id, h.symbol, "ADD", target, h.weight, (f"Still in the top tenth, the evidence is {v.verdict}, and the holding is {_words(h.weight)} against a target of {_words(target)}.", where), h.levels)
    return Order(h.company_id, h.symbol, "HOLD", h.weight, h.weight, tuple([*note, where, f"The evidence is {v.verdict or 'not available'}."]), h.levels)


def decide(names: dict[int, Name], held: list[Held], low_days: dict[int, int]) -> list[Order]:
    """Every holding first, then purchases from the top of the ranking while places and money last."""
    out = [_held(h, names[h.company_id], low_days.get(h.company_id, 0)) for h in sorted(held, key=lambda h: h.symbol)]
    stay = [o for o in out if o.action != "EXIT"]
    room = list(MIX)
    groups: dict[str, int] = {}
    for o in stay:
        n = names[o.company_id]
        if n.size < 3:
            room[n.size] -= 1
        groups[n.group] = groups.get(n.group, 0) + 1
    money = 1 - sum(o.target for o in stay)
    left = NAMES - len(stay)
    mine = {h.company_id for h in held}
    fresh = sorted((n for n in names.values() if n.company_id not in mine and n.rank is not None and n.rank >= ENTER and n.size < 3 and MIX[n.size]), key=lambda n: (-(n.rank or 0), n.symbol))
    done: dict[int, Order] = {}
    for spill in (False, True):
        if spill:
            room[0] = left
        for n in fresh:
            if n.company_id in done and done[n.company_id].action == "NEW":
                continue
            if left <= 0 and n.company_id in done:
                continue  # the first reason stands
            why = refuse(n)
            if not why:
                if left <= 0:
                    why = ["the book is full"]
                elif room[n.size] <= 0:
                    why = [f"the places for {SIZES[n.size]} companies are taken"]
                elif groups.get(n.group, 0) >= PER_INDUSTRY:
                    why = [f"the book already holds {PER_INDUSTRY} in {n.group}"]
            held_by = f"{n.schemes} mutual fund scheme{'' if n.schemes == 1 else 's'} with 1% or more" if n.schemes else "no mutual fund scheme named"
            where = f"Ranks above {100 * (n.rank or 0):.0f}% of the pool; {SIZES[n.size]} company, {held_by}; evidence {n.view.verdict}."
            warned = (f"One warning, not enough to stop it: {n.crowd[0]}.",) if len(n.crowd) == 1 else ()
            target = min(base_weight(n), money)
            if not why and target < 0.02:
                why = ["the book has no money left"]
            if why:
                done[n.company_id] = Order(n.company_id, n.symbol, "WATCH", 0.0, 0.0, ("Not bought: " + "; ".join(why) + ".", where))
                continue
            room[n.size] -= 1
            groups[n.group] = groups.get(n.group, 0) + 1
            money, left = money - target, left - 1
            done[n.company_id] = Order(n.company_id, n.symbol, "NEW", target, 0.0, (where, *warned), {"stop_pct": round(n.away, 4), "verdict": n.view.verdict, "rank": round(n.rank or 0, 4)})
    bought = sorted((o for o in done.values() if o.action == "NEW"), key=lambda o: (names[o.company_id].view.verdict != "favourable", bool(names[o.company_id].crowd), -(names[o.company_id].rank or 0)))
    out += [Order(**{**o.__dict__, "levels": o.levels | {"top": k < TOP}}) for k, o in enumerate(bought)]
    return out + [o for o in done.values() if o.action != "NEW"]
