# ruff: noqa: E501
"""The pack as text: one page to read first, then the lists, the companies, the market, the book and the record."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import pandas as pd

from ideation.agents.facts import Dossier, Table
from ideation.agents.render import section_md, table_md
from ideation.chat.guard import DISCLOSURE
from ideation.weekly.gates import Gate
from ideation.weekly.policy import WORDS, Decision

MODEL_NOTE = (
    "No tested model has passed the promotion test (0 of 103 trials). The lists come from a simple composite that is itself weak: "
    "its average yearly rank correlation with later returns is 0.029 over one year (5 test dates, standard error 0.017) and 0.100 "
    "over three months (138 overlapping dates, standard error 0.023). Treat the order as a weak tilt and read the case for each name."
)
BACKTEST_NOTE = (
    "Replayed over June 2020 to June 2025 (five yearly selections), the model book did not beat chance: it returned less than the median "
    "random book of the same size, and names the ranking chose did +0.3 points a year against the liquid pool they came from (90% range "
    "-8.0 to +10.0). Its lead over the Nifty 500 in those years is a small-company effect that random books shared. What this pack adds is the "
    "research on each company and the discipline of the rules, not a proven edge in the ranking."
)
RULES = (
    "NEW: on the buy list, liquid, it does not rank in the bottom 30% over the other horizon, promoters have not just sold, and the evidence on the company is not cautious.",
    "WATCH: on the buy list, but something holds it back; the reason is given.",
    "HOLD: issued earlier and no exit trigger has fired. A name is kept while it ranks in the top 30%.",
    "EXIT: closed below its stop, left the top 30%, promoters sold more than two points in a quarter reported after the call, trades too little, or the holding period ended.",
    "AVOID: at the bottom of the ranking. It is not a suggestion to sell short.",
)
LEFT_OUT = (
    "News sentiment (no reliable feed), derivatives positioning and intraday prices are not used.",
    "Yearly accounts are as restated today, and old sector labels are not available, so backtests look somewhat better than reality.",
    "The verdict on a company is a checklist, not a tested signal. It can only hold a name back.",
)


@dataclass
class Pack:
    as_of: date
    today: date
    decisions: list[Decision]
    dossiers: dict[int, Dossier]
    market: Dossier
    risk: Dossier | None
    record: str
    unranked: pd.DataFrame
    gates: list[Gate]
    names: dict[int, tuple[str, str]]
    """company_id -> (name, industry group)"""
    weights: dict[int, float] = field(default_factory=dict)
    turnover: float | None = None
    """one-way share of the model book that changes against the last one"""
    memos: dict[int, str] = field(default_factory=dict)
    failed: list[tuple[int, str]] = field(default_factory=list)
    draft: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def of(self, action: str, horizon: str, side: str | None = None) -> list[Decision]:
        return [d for d in self.decisions if d.action == action and d.horizon == horizon and side in (None, d.side)]


def day(d: date) -> str:
    return f"{d.day} {d:%b %Y}"


def _row(p: Pack, d: Decision) -> list[Any]:
    x = p.dossiers.get(d.company_id)
    name, group = p.names[d.company_id]
    get = x.get if x else (lambda _k: None)
    return [d.rank, d.symbol, name, group, get("thesis.verdict"), get("thesis.score"), get("snap.mcap"), get("val.pe"), get("qual.roce"), get("gr.np_yoy"), get("tech.ret_3m"),
            100 * p.weights[d.company_id] if d.company_id in p.weights and d.horizon == "1Y" else None]  # fmt: skip


COLUMNS = ["No.", "Symbol", "Company", "Industry group", "Evidence", "Score", "Market value", "P/E", "Return on capital", "Profit growth, quarter", "Return, 3 months", "Weight in the Rs 10 lakh book"]
UNITS = ["n", "text", "text", "text", "text", "n+", "cr", "x", "%", "%+", "%+", "%"]


def listing(p: Pack, title: str, ds: list[Decision]) -> str:
    return table_md(Table("list", title, COLUMNS, [_row(p, d) for d in ds], UNITS)) if ds else f"**{title}**\n\nNone."


def because(ds: list[Decision]) -> str:
    return "\n".join(f"- **{d.symbol}**: {' '.join(d.reasons)}" for d in ds)


def exits_table(p: Pack, ds: list[Decision]) -> str:
    rows = [[d.symbol, p.names[d.company_id][0], "buy" if d.side == "long" else "avoid", d.issued, d.excess, " ".join(d.reasons)] for d in ds]
    return table_md(Table("exits", "Calls closed", ["Symbol", "Company", "Call", "Issued", "Return over the Nifty 500 since", "Why"], rows, ["text", "text", "text", "text", "%+", "text"])) if rows else "**Calls closed**\n\nNone."


def first_page(p: Pack) -> str:
    out = [f"# Weekly research pack, {day(p.as_of)}", f"_{DISCLOSURE}_"]
    if p.draft:
        out.append("**Draft: not recorded in the track record.**")
    counts = []
    for h, words in WORDS.items():
        n = {a: len(p.of(a, h)) for a in ("NEW", "WATCH", "HOLD", "EXIT", "AVOID")}
        counts.append([words.capitalize(), n["NEW"], len(p.of("HOLD", h, "long")), n["WATCH"], n["EXIT"], n["AVOID"] + len(p.of("HOLD", h, "avoid"))])
    out.append(table_md(Table("counts", "This week", ["Horizon", "New", "Kept", "Watched", "Closed", "Avoid"], counts, ["text", *["n"] * 5])))
    for h, words in WORDS.items():
        new = p.of("NEW", h)
        out.append(f"**New over {words}:** " + (", ".join(d.symbol for d in new) if new else "nothing passes this week, which is a valid result") + ".")
    s = p.market.sections.get("summary")
    if s:
        out.append("## The market in brief\n\n" + "\n".join(f"- {p.market.render(x)}" for x in s.lines))
    out.append(f"## How far to trust this\n\n{MODEL_NOTE}\n\n{BACKTEST_NOTE}")
    return "\n\n".join(out)


def horizon_part(p: Pack, h: str) -> str:
    w = WORDS[h]
    out = [f"## {w.capitalize()}", listing(p, f"New, {w}", p.of("NEW", h))]
    if p.of("NEW", h):
        out.append(because(p.of("NEW", h)))
    out += [listing(p, f"Watched, {w}", p.of("WATCH", h)), because(p.of("WATCH", h))]
    out.append(exits_table(p, p.of("EXIT", h)))
    kept = p.of("HOLD", h, "long")
    out.append(listing(p, f"Kept, {w}", kept))
    out.append(because([d for d in kept if len(d.reasons) > 1]))
    out.append(listing(p, f"Avoid, {w}", [*p.of("AVOID", h), *p.of("HOLD", h, "avoid")]))
    return "\n\n".join(x for x in out if x)


def note(p: Pack, cid: int, actions: Iterable[Decision]) -> str:
    d = p.dossiers[cid]
    said = "; ".join(f"{a.action} over {WORDS[a.horizon]}" for a in actions)
    parts = [f"### {d.name} ({d.symbol})", f"{said}. Full page: `companies/{file_name(d.symbol)}`."]
    if cid in p.memos:
        parts.append(p.memos[cid])
    parts.append(section_md(d.sections["thesis"], d, level=4))
    if "peers" in d.sections:  # the comparison only; the full page has every measure and the rivals' own words
        s = d.sections["peers"]
        parts.append(section_md(replace(s, tables=s.tables[:1], quotes=[], gaps=[]), d, level=4))
    return "\n\n".join(parts)


def file_name(symbol: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in symbol) + ".md"


def report(p: Pack) -> str:
    out = [first_page(p), *(horizon_part(p, h) for h in WORDS)]
    pages: dict[int, list[Decision]] = {}
    for d in p.decisions:
        if d.action in ("NEW", "WATCH") and d.side == "long" and d.company_id in p.dossiers:
            pages.setdefault(d.company_id, []).append(d)
    if pages:
        out.append("## Company notes\n\nNew and watched names. Every name on any list has a full page in `companies/`.")
        out += [note(p, cid, ds) for cid, ds in pages.items()]
    out.append("## The market in detail")
    out += [section_md(s, p.market, level=3) for k, s in p.market.sections.items() if k != "summary"]
    if p.risk:
        cautious = {d.company_id for d in p.decisions if (x := p.dossiers.get(d.company_id)) and x.get("thesis.verdict") == "cautious"}
        held = [d for d in p.decisions if (d.action in ("WATCH", "EXIT", "AVOID") or d.company_id in cautious) and d.horizon == "1Y" and d.company_id in p.weights]
        out.append("## The model book")
        if held:
            out.append("The book is built from the ranking alone. This week's rules disagree with it on: " + ", ".join(f"{d.symbol} ({d.action if d.action != 'HOLD' else 'HOLD, but add no more'})" for d in held) + ".")
        if p.turnover is not None:
            out.append(f"Moving from the last book to this one changes {100 * p.turnover:.0f}% of it. The optimiser's 60% cap applies to its first pass only, so a book can exceed it.")
        out += [section_md(s, p.risk, level=3) for s in p.risk.sections.values()]
    out.append(p.record.replace("\n## ", "\n### ").replace("# Recommendation track record", "## Track record", 1))
    u = p.unranked
    rows = [[r.symbol, r.name_, r.industry_group, r.mcap, r.reason] for r in u.rename(columns={"name": "name_"}).itertuples()]
    out.append("## Liquid companies the model does not rank\n\n" + (table_md(Table("unranked", f"{len(rows)} companies, largest first", ["Symbol", "Company", "Industry group", "Market value", "Why"], rows, ["text", "text", "text", "cr", "text"])) if rows else "None."))
    out.append("## Rules and limits\n\n" + "\n".join(f"- {x}" for x in (*RULES, *LEFT_OUT)))
    out.append("## Checks\n\n" + "\n".join(f"- ({'ok' if g.ok else 'FAILED'}) {g.name}: {g.detail}" for g in p.gates))
    if p.failed:
        out.append("Pages that could not be built: " + ", ".join(f"{p.names[i][0]} ({why})" for i, why in p.failed) + ".")
    return "\n\n".join(out) + "\n"
