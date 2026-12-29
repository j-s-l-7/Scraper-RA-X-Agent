# ruff: noqa: E501
"""What to do with each name this week. Plain rules, no database, no prices fetched here.

The ranking model proposes names and their order. The checklist verdict of the dossier may only hold a new name back
(WATCH); it never adds one, because it has not been tested as a signal. Open calls are kept until a trigger that was
known when they were issued fires, so the list does not churn with small moves in the ranking.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

KEEP_RANK = 0.70
"""An open call stays while the name ranks in the top 30%. Buy lists come from the very top, so there is a wide gap
between entering and leaving."""
AVOID_KEEP = 0.30
PROMOTER_SOLD_PP = -2.0
COOL_OFF = 30
ACTIONS = ("NEW", "HOLD", "WATCH", "EXIT", "AVOID")
WORDS = {"1Y": "one year", "3M": "three months"}


@dataclass(frozen=True)
class Idea:
    company_id: int
    symbol: str
    horizon: str
    side: str
    rank: int
    conviction: str
    levels: dict[str, Any] = field(default_factory=dict)
    drivers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Open:
    """An open call from the ledger."""

    company_id: int
    symbol: str
    horizon: str
    side: str
    issued: str
    levels: dict[str, Any]
    status: str
    """open, pending or expired"""
    excess: float | None = None


@dataclass(frozen=True)
class View:
    """What is known about one company this week."""

    rank: dict[str, float | None]
    """horizon -> share of ranked names below it, 0 to 1; None when it is not ranked"""
    tradable: bool = True
    still_liquid: bool = True
    """a lower floor for names already held, so a name at the floor does not come and go"""
    verdict: str | None = None
    score: float | None = None
    against: tuple[str, ...] = ()
    event: str = ""
    """a price event that the model read wrongly (``agents/actions.py``)"""
    close: float | None = None
    stop: float | None = None
    """the stop of the open call, on today's share basis"""
    stop_pct: float | None = None
    """how far the stop is under the cost; empty for the fixed stop of an older call"""
    stop_why: str = ""
    downtrend: bool = False
    """below both its 50-day and its 200-day average"""
    sold: str = ""
    """the day (ISO) a buy call on the name was last closed, when that was within ``COOL_OFF`` days"""
    sma50: float | None = None
    promoter_qoq: float | None = None
    promoter_known: str = ""
    """the day the last shareholding pattern was due to be public (ISO); a call can only end on news later than itself"""
    unranked: str = ""


@dataclass(frozen=True)
class Decision:
    company_id: int
    symbol: str
    horizon: str
    action: str
    side: str
    reasons: tuple[str, ...]
    rank: int | None = None
    conviction: str | None = None
    levels: dict[str, Any] = field(default_factory=dict)
    issued: str | None = None
    excess: float | None = None


def exits(o: Open, v: View) -> list[str]:
    """Triggers that close an open call, most binding first; empty = keep it."""
    out = []
    p = v.rank.get(o.horizon)
    if o.status == "expired":
        out.append(f"The {WORDS[o.horizon]} holding period is over.")
    if o.side == "avoid":
        if p is not None and p > AVOID_KEEP:
            out.append(f"It no longer ranks in the bottom 30% over {WORDS[o.horizon]}.")
        return out
    if v.stop and v.close and v.close < v.stop:
        under = f"{100 * v.stop_pct:.0f}% under cost, set by {v.stop_why}" if v.stop_pct else "the level it was issued with"
        out.append(f"It closed below its stop (Rs {v.stop:,.1f}, {under}; last close Rs {v.close:,.1f}).")
    if v.verdict == "cautious" and v.downtrend and o.levels.get("verdict") not in (None, "cautious"):
        why = f" ({'; '.join(v.against[:2])})" if v.against else ""
        out.append(f"The case has broken: the evidence turned cautious{why} and the price is in a downtrend.")
    if not v.still_liquid:
        out.append("It no longer trades enough: under half the liquidity floor.")
    if p is None and v.still_liquid and not v.event:
        out.append(f"The model no longer ranks it: {v.unranked or 'too few inputs'}.")
    if p is not None and p < KEEP_RANK and not v.event:
        out.append(f"It fell out of the top 30% over {WORDS[o.horizon]}.")
    if promoters_sold(v) and v.promoter_known > o.issued:
        out.append(f"Promoters cut their holding by {-(v.promoter_qoq or 0):.1f} points in the quarter reported since the call.")
    return out


def promoters_sold(v: View) -> bool:
    return v.promoter_qoq is not None and v.promoter_qoq <= PROMOTER_SOLD_PP


def holds_back(i: Idea, v: View, avoided: set[tuple[int, str]]) -> list[str]:
    """Reasons a listed name is only watched."""
    out = []
    if v.event:
        out.append(f"The model read its price history wrongly: {v.event}.")
    if v.sold:
        out.append(f"A buy call on it was closed on {v.sold}; it waits {COOL_OFF} days before it can come back.")
    if not v.tradable:
        out.append("It is below the liquidity floor.")
    other = "3M" if i.horizon == "1Y" else "1Y"
    if (i.company_id, other) in avoided:
        out.append(f"The model's {WORDS[other]} list says avoid, so the two horizons disagree.")
    elif (p := v.rank.get(other)) is not None and p <= AVOID_KEEP:
        out.append(f"It ranks in the bottom 30% over {WORDS[other]}, so the two horizons disagree.")
    if promoters_sold(v):
        out.append(f"Promoters cut their holding by {-(v.promoter_qoq or 0):.1f} points in the last reported quarter.")
    if v.verdict == "cautious":
        why = f" ({'; '.join(v.against[:3])})" if v.against else ""
        out.append(f"The evidence on the company is cautious{why}.")
    elif v.verdict and v.verdict.startswith("not enough"):
        out.append("There is not enough data for a view on the company.")
    return out


def decide(ideas: Iterable[Idea], opens: Iterable[Open], views: dict[int, View]) -> list[Decision]:
    """One decision per company and horizon."""
    ideas, opens = list(ideas), list(opens)
    avoided = {(i.company_id, i.horizon) for i in ideas if i.side == "avoid"}
    listed = {(i.company_id, i.horizon): i for i in ideas}
    out: dict[tuple[int, str], Decision] = {}

    def put(company_id: int, symbol: str, horizon: str, action: str, side: str, reasons: list[str], **kw: Any) -> None:
        out[(company_id, horizon)] = Decision(company_id, symbol, horizon, action, side, tuple(reasons), **kw)

    for o in opens:
        v, i = views[o.company_id], listed.get((o.company_id, o.horizon))
        kw = {"rank": i.rank if i else None, "conviction": i.conviction if i else None, "issued": o.issued, "excess": o.excess, "levels": o.levels}
        why = exits(o, v)
        if o.side == "long" and i is not None and i.side == "avoid":
            why.append(f"It is now on the {WORDS[o.horizon]} avoid list.")
        if why:
            put(o.company_id, o.symbol, o.horizon, "EXIT", o.side, why, **kw)
            continue
        if o.side == "avoid":
            put(o.company_id, o.symbol, o.horizon, "HOLD", "avoid", ["It still ranks near the bottom."], **kw)
            continue
        note = ["Still on the list." if i else "Off the top of the list, but still in the top 30%, so it is kept."]
        if v.event:
            note.append(f"Its rank is not reliable: {v.event}.")
        if promoters_sold(v):
            note.append(f"Promoters had already cut their holding by {-(v.promoter_qoq or 0):.1f} points when the call was issued.")
        if v.verdict == "cautious":
            note.append("The evidence has turned cautious" + (f" ({'; '.join(v.against[:2])})" if v.against else "") + ": no more should be added.")
        put(o.company_id, o.symbol, o.horizon, "HOLD", "long", note, **kw)
    for i in ideas:
        key = (i.company_id, i.horizon)
        before = out.get(key)
        if before and not (before.action == "EXIT" and before.side != i.side):
            continue
        if before:  # one line per name and week: the exit is recorded now, the opposite call can start next week
            continue
        v = views[i.company_id]
        kw = {"rank": i.rank, "conviction": i.conviction, "levels": i.levels}
        if i.side == "avoid":
            if v.event:
                put(i.company_id, i.symbol, i.horizon, "WATCH", "avoid", [f"Listed as avoid, but the model read its price history wrongly: {v.event}."], **kw)
            else:
                put(i.company_id, i.symbol, i.horizon, "AVOID", "avoid", [f"Number {i.rank} on the {WORDS[i.horizon]} avoid list."], **kw)
            continue
        back = holds_back(i, v, avoided)
        first = f"Number {i.rank} on the {WORDS[i.horizon]} list" + (f"; scored well on {'; '.join(i.drivers[:3])}." if i.drivers else ".")
        put(i.company_id, i.symbol, i.horizon, "WATCH" if back else "NEW", "long", [*back, first] if back else [first], **kw)
    order = {a: n for n, a in enumerate(ACTIONS)}
    return sorted(out.values(), key=lambda d: (d.horizon != "1Y", order[d.action], d.side == "avoid", d.rank or 999, d.symbol))
