# ruff: noqa: E501
"""The evening report: ``daily.md`` to read and ``daily.json`` for the API and the site."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from ideation.agents.facts import fmt, jsonable
from ideation.swarm import book as B

VOTES = ["Industry group", "Agents in India", "Above 200-day average", "Evidence cautious", "India", "Agents abroad", "Falling", "Abroad"]
WORDS = {"NEW": "Buy", "ADD": "Buy more", "TRIM": "Sell some", "EXIT": "Sell all", "HOLD": "Hold", "WATCH": "Not bought"}
NOTE = (
    "Paper book: nothing is ordered anywhere. The rules were tested on ten years of month-end data and no version passed the bar "
    "set in advance (docs/plan/10_BOOK_EXPERIMENT.md). Daily timing, the evidence checks, buying more, selling some and the mutual fund rule are untested. In the past about six picks in ten beat the typical share after a year and one in three lost money. "
    "Stops limit a loss; they cannot sell before a fall, and a price gap can go through them."
)


def rs(x: float) -> str:
    return fmt(x, "inr0") if abs(x) >= 1000 else f"Rs {x:,.2f}"


def mix(rows: list[tuple[str, float]]) -> list[list[str]]:
    c: Counter[str] = Counter()
    for k, w in rows:
        c[k] += w  # type: ignore[assignment]
    return [[k, f"{100 * w:.1f}%"] for k, w in sorted(c.items(), key=lambda x: -x[1])]


def md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |" for r in rows), ""]


def write(settings: Any, base: Any, day: date, draft: bool, orders: list[B.Order], names: dict[int, B.Name], held: list[Any], worth: float, realised: float, filled: list[str], ended: list[Any],
          events: list[Any], table: pd.DataFrame, own: list[Any], advice: dict[int, tuple[float | None, str]], alerts: list[str], costs: dict[str, Any], stats: dict[str, Any], abroad: pd.DataFrame, home: dict[str, Any], world: dict[str, Any]) -> Path:  # fmt: skip
    pos = {p.company_id: p for p in held}
    decisions = []
    for o in orders:
        p, n = pos.get(o.company_id), names[o.company_id]
        stop = n.view.stop if p else (n.view.close or 0) * (1 - n.away) if o.action == "NEW" else None
        decisions.append({
            "company_id": o.company_id, "symbol": o.symbol, "name": str(table.at[o.company_id, "name"]), "action": o.action, "word": WORDS[o.action], "size": B.SIZES[n.size], "group": n.group,
            "now": f"{100 * o.now:.1f}%", "target": f"{100 * o.target:.1f}%", "close": rs(n.view.close) if n.view.close else "", "stop": rs(stop) if stop else "",
            "cost": rs(p.cost) if p else "", "gain": f"{p.profit_pct(costs):+.1f}%" if p else "", "reasons": list(o.reasons), "top": bool(o.levels.get("top")) and o.action != "WATCH", "crowd": list(n.crowd),
        })  # fmt: skip
    after = [(names[o.company_id], o.target) for o in orders if o.action not in ("EXIT", "WATCH")]
    sizes, groups = mix([(B.SIZES[n.size], w) for n, w in after]), mix([(n.group, w) for n, w in after])
    unreal = sum(p.profit(costs) for p in held)
    kinds = Counter(e.kind for e in events)
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    votes = [[g, str(h["agents"]), pct(h["above200"]), pct(h["cautious"]), "warns" if h["warns"] else "", str(w["agents"]) if (w := world.get(g)) else "", pct(w["falling"]) if w else "", "warns" if w and w["warns"] else ""] for g, h in sorted(home.items())]
    symbol = table["symbol"].to_dict()
    trouble = [{"symbol": symbol[e.company_id], "text": e.text, "url": e.url} for e in events if e.kind == "problem" and e.company_id in symbol]
    book = {"worth": rs(worth), "cash_after": f"{100 * (1 - sum(w for _, w in after)):.1f}%", "realised": rs(realised), "unrealised": rs(unreal), "names": len(after)}
    mine = [{"symbol": p.symbol, "shares": f"{p.shares:,.0f}", "cost": rs(p.cost), "close": rs(p.close), "gain": f"{p.profit_pct(costs):+.1f}%", "profit": rs(p.profit(costs)), "stop": rs(s) if (s := advice[p.company_id][0]) else "", "view": advice[p.company_id][1]} for p in own]
    data = {"as_of": day, "draft": draft, "note": NOTE, "book": book, "sizes": sizes, "groups": groups, "decisions": decisions, "filled": filled, "trouble": trouble, "events": dict(kinds), "own": mine, "alerts": alerts,
            "ended": [{"symbol": d.symbol, "horizon": d.horizon, "side": d.side, "reasons": list(d.reasons)} for d in ended], "stats": stats, "abroad": len(abroad), "votes": votes, "vote_columns": VOTES}  # fmt: skip
    out = [f"# Daily decisions, {day:%d %b %Y}" + (" (draft)" if draft else ""), "", NOTE, "", f"Book {book['worth']}: {book['names']} names after today, {book['cash_after']} cash. * marks the five strongest purchases. Profit taken {book['realised']}, open {book['unrealised']} after charges.", ""]
    if filled:
        out += ["## Traded since the last report", "", *[f"- {f}" for f in filled], ""]
    for a in ("EXIT", "TRIM", "ADD", "NEW", "HOLD"):
        rows = [d for d in decisions if d["action"] == a]
        if rows:
            out += [f"## {WORDS[a]} ({len(rows)})", "", *md_table(["Symbol", "Size", "Industry group", "Now", "Target", "Close", "Cost", "After charges", "Stop", "Why"], [[d["symbol"] + (" *" if d["top"] else ""), d["size"], d["group"], d["now"], d["target"], d["close"], d["cost"], d["gain"], d["stop"], " ".join(d["reasons"])] for d in rows])]
    if after:
        out += ["## How it is spread", "", *md_table(["Size", "Share of the book"], sizes), *md_table(["Industry group", "Share of the book"], groups)]
    if mine:
        out += ["## Your own holdings", "", *md_table(["Symbol", "Shares", "Cost", "Close", "After charges", "Profit", "Stop", "View"], [list(m.values()) for m in mine])]
    if ended:
        out += ["## Earlier calls that end today", "", *[f"- {d.symbol} ({d.horizon}, {d.side}): {' '.join(d.reasons)}" for d in ended], ""]
    if trouble:
        out += ["## Headlines to read", "", *[f"- {t['symbol']}: {t['text']}" for t in trouble], ""]
    if alerts:
        out += ["## Alerts", "", *[f"- {a}" for a in alerts], ""]
    out += ["## What the agents say by industry", "", *md_table(VOTES, votes)]
    rows = [d for d in decisions if d["action"] == "WATCH"]
    out += [f"## Ranked high, not bought ({len(rows)})", "", *[f"- {d['symbol']}: {' '.join(d['reasons'])}" for d in rows], ""]
    out += ["## What the agents did", "", f"{len(table):,} Indian companies looked at and {len(abroad):,} foreign ones studied on their own prices; {stats['studies']} full studies. Events: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()) + ".", ""]
    folder = Path(settings.data_dir) / "reports" / str(day) / ("daily_draft" if draft else "daily")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "daily.md").write_text("\n".join(out), encoding="utf-8")
    (folder / "daily.json").write_text(json.dumps(jsonable(data), ensure_ascii=False), encoding="utf-8")
    return folder / "daily.md"
