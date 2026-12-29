# ruff: noqa: E501
"""The daily look at every Indian company: what moved, what is new, and what that makes of it. No database here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ideation.agents.universe import tradable
from ideation.claims.pages import flat

SHOCK = 3.0
"""a one-day move this many times the share's usual day, measured against the typical share, wakes its agent"""
LASTING = (
    ("fraud or forensic audit", r"\bfrauds?\b(?!.*employees)|forensic audit"),
    ("insolvency", r"insolvency resolution|\bcirp\b"),
    ("default", r"\bdefaults? on payment|delay in (?:payment|repayment) of"),
    ("auditor left", r"resignation of (?:the )?statutory auditor"),
    ("rating cut", r"rating.{0,60}downgrad|downgrad.{0,60}rating"),
    ("chief left", r"resignation of.{0,60}(?:chief (?:executive|financial) officer|managing director|\bceo\b|\bcfo\b)"),
)
"""Headlines that may point to a lasting problem. They wake the agent and are listed to be read. They decide nothing by
themselves: a first, wider list took ethanol orders and tax notices for trouble."""
NOT_THESE = r"\bno default|clarification|denies|denial|settled|withdrawn|upgrad|nil\b|not applicable"


@dataclass(frozen=True)
class Event:
    company_id: int
    kind: str
    text: str
    url: str = ""


def typical(px: np.ndarray) -> np.ndarray:
    """Median daily move of all shares, per session."""
    with np.errstate(all="ignore"):
        return np.nanmedian(px[1:] / px[:-1] - 1, axis=1)


def price_events(prices: Any, table: pd.DataFrame) -> list[Event]:
    """Shocks and crossings on the last session, for companies that trade enough for a price to mean something."""
    px = prices.px[-260:].astype(float)
    ok = set(table.index[tradable(table)])
    with np.errstate(all="ignore"):
        ret = px[1:] / px[:-1] - 1
        own = ret - np.nanmedian(ret, axis=1)[:, None]
        z = own[-1] / np.nanstd(own[-64:-1], axis=0, ddof=1)
        avg = {n: (np.nanmean(px[-n - 1 : -1], axis=0), np.nanmean(px[-n:], axis=0)) for n in (50, 200)}
        top, low = np.nanmax(px[:-1], axis=0), np.nanmin(px[:-1], axis=0)
    out = []
    for j, cid in enumerate(int(c) for c in prices.company_ids):
        if cid not in ok or not np.isfinite(px[-2:, j]).all():
            continue
        if abs(z[j]) >= SHOCK:
            out.append(Event(cid, "move", f"{100 * ret[-1, j]:+.1f}% in a day, {abs(z[j]):.0f} times its usual move against the market"))
        for n, (was, now) in avg.items():
            if (px[-2, j] - was[j]) * (px[-1, j] - now[j]) < 0:
                out.append(Event(cid, "trend", f"closed {'above' if px[-1, j] > now[j] else 'below'} its {n}-day average"))
        if px[-1, j] > top[j]:
            out.append(Event(cid, "high", "highest close in a year"))
        elif px[-1, j] < low[j]:
            out.append(Event(cid, "low", "lowest close in a year"))
    return out


def lasting(title: str) -> str:
    """The kind of lasting problem a headline names, or nothing."""
    import re

    t = flat(title).lower()
    if re.search(NOT_THESE, t):
        return ""
    return next((k for k, rx in LASTING if re.search(rx, t)), "")


def news_events(news: pd.DataFrame, symbols: dict[int, str]) -> list[Event]:
    out = []
    for r in news.itertuples():
        title = " ".join(str(r.title).split())[:240]
        if int(r.company_id) in symbols and title:
            kind = lasting(title)
            out.append(Event(int(r.company_id), "problem" if kind else "announcement", f"{kind}: {title}" if kind else title, str(r.url or "")))
    return out


def report_events(table: pd.DataFrame, before: dict[int, dict[str, Any]]) -> list[Event]:
    """New accounts or a new shareholding pattern since the agent's last look."""
    out = []
    for cid, was in before.items():
        if cid not in table.index:
            continue
        q = table.at[cid, "q_end"]
        if was.get("quarter") and pd.notna(q) and str(q) > was["quarter"]:
            out.append(Event(cid, "results", f"accounts for the quarter to {q:%b %Y} are in"))
        prom = table.at[cid, "prom"]
        if was.get("prom") is not None and pd.notna(prom) and abs(prom - was["prom"]) >= 0.5:
            out.append(Event(cid, "owners", f"promoter holding moved from {was['prom']:.1f}% to {prom:.1f}%"))
    return out


WAKE = ("move", "problem", "results", "owners")


def to_wake(events: list[Event], must: set[int], limit: int) -> list[int]:
    """Open names always; then problems, results, owner changes and shocks, in that order."""
    order = {"problem": 0, "results": 1, "owners": 2, "move": 3}
    want = sorted((order[e.kind], e.company_id) for e in events if e.kind in WAKE)
    rest = [c for c in dict.fromkeys(c for _, c in want) if c not in must]
    return [*sorted(must), *rest[: max(0, limit - len(must))]]


def the_rest(every: list[int], chosen: set[int], known: set[int]) -> list[int]:
    """Everyone not chosen yet, those never studied first."""
    return sorted((i for i in every if i not in chosen), key=lambda i: i in known)


def stance(row: pd.Series, ranks: dict[str, float | None], thesis: dict[str, Any], decided: tuple[str, str] | None) -> tuple[str, str]:
    """``(stance, reason)`` of one Indian company today. A decision of the book stands as it is."""
    if decided:
        return decided
    if not bool(tradable(row.to_frame().T.infer_objects()).iloc[0]):
        return "too illiquid", "below the liquidity floor"
    verdict = thesis.get("verdict")
    best = max((r for r in ranks.values() if r is not None), default=None)
    worst = min((r for r in ranks.values() if r is not None), default=None)
    if verdict == "cautious":
        return "avoid", "the evidence is cautious"
    if best is None:
        return "no view", "the model does not rank it"
    if worst is not None and worst <= 0.3:
        return "avoid" if best < 0.7 else "wait", "ranked near the bottom" if best < 0.7 else "the two horizons disagree"
    up = row["sma50_gap"] > 0 and row["sma200_gap"] > 0
    if best >= 0.9:
        return ("near a buy", "ranked in the top tenth and rising") if up else ("wait", "ranked in the top tenth, but not in an uptrend")
    return "watch", "nothing stands out"
