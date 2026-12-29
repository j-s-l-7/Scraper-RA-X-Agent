"""Rule-based answers: the memo about one or several companies, written only from their dossiers."""

from __future__ import annotations

import re

from ideation.agents.dossier import PRICES
from ideation.agents.facts import Dossier, Section, Table
from ideation.agents.render import MARK, quote_md, section_md, table_md

PARTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Valuation", ("val", "peers", "model")),
    ("Earnings", ("gr", "qual", "expectations")),
    ("Management", ("filings", "own", "insiders")),
    ("Risks", ("bs", "bank", "gov", "tech", "derivatives", "liq", "ev", "sector")),
)
"""The reading order of a memo: valuation, earnings, management, risks, thesis."""
FOCUS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"valuation|expensive|cheap|multiple|p/?e\b|p/?b\b|price[- ]to|worth|fair value|overvalued|undervalued", ("val",)),
    (r"grow|revenue|sales|profit|earning|results?|quarter|eps|margin", ("gr", "qual")),
    (r"debt|leverage|borrow|balance sheet|cash flow|capex|working capital|dilut", ("bs", "bank")),
    (r"npa|bad loans?|deposits?|asset quality|\broa\b", ("bank",)),
    (r"quality|accounting|beneish|piotroski|roe\b|roce\b|return on", ("qual",)),
    (r"promoter|shareholding|holding|institution|fii|dii|bulk deal|block deal", ("own",)),
    (r"insider|promoters? (?:buy|sell|bought|sold)|mutual funds?|large holders?", ("insiders", "own")),
    (r"analysts?|estimates?|consensus|expectations?|target price|price target", ("expectations",)),
    (
        r"futures|(?:call|put|stock) options?\b|options? (?:data|chain|positions?)|derivatives?|open interest|"
        r"put.?call|f&o",
        ("derivatives",),
    ),
    (r"technical|chart|trend|rsi|macd|bollinger|moving average|momentum|support|resistance|breakout", ("tech",)),
    (r"peer|compet|rival|versus its|against its|sector|industry", ("peers", "sector")),
    (
        r"management|guidance|said|concall|(?<!put )(?<!put-)call(?! options?)|commentary|"
        r"presentation|annual report|filing|auditor|strategy",
        ("filings",),
    ),
    (r"catalyst|dividend|results? date|next results|upcoming", ("ev",)),
    (r"governance|resign|regulat|penalt|fraud|pledge", ("gov", "own")),
    (r"model|rank|score|factor|parameter", ("model",)),
    (r"liquid|volume|traded|position size", ("liq",)),
    (r"risk|bear|worry|concern|wrong|downside", ("thesis", "bs", "gov", "val")),
)
COMPARE = (
    "thesis.verdict",
    "thesis.score",
    "snap.mcap",
    "val.pe",
    "val.pb",
    "val.ev_ebitda",
    "val.pe_hist",
    "gr.rev_yoy",
    "gr.np_yoy",
    "gr.rev_cagr5",
    "gr.eps_cagr5",
    "qual.roce",
    "qual.roe",
    "bs.de",
    "bank.gnpa",
    "bank.nnpa",
    "own.prom",
    "tech.ret_3m",
    "tech.ret_12m",
    "model.rank_1y",
    "model.rank_3m",
)
PRICE_KEYS = ("val.", "model.", "tech.", "derivatives.", "liq.")


def focus(question: str) -> tuple[str, ...]:
    """Sections the question is about; empty for a general question ("should I invest in ...")."""
    out: list[str] = []
    for rx, names in FOCUS:
        if re.search(rf"\b(?:{rx})", question, re.I):
            out += [n for n in names if n not in out]
    if "filings" in out:  # "what did management say about margins": their words first, then the numbers
        out = ["filings", *(n for n in out if n != "filings")]
    return tuple(out)


def comparison(ds: list[Dossier], *, prices: bool = True) -> Table:
    """The same measures side by side; a measure nobody has is left out."""
    rows = []
    for key in COMPARE:
        if not prices and key.startswith(PRICE_KEYS):
            continue
        facts = [next((f for f in d.facts() if f.key == key), None) for d in ds]
        if any(facts):
            label = next(f.label for f in facts if f)
            rows.append([label, *(f.text() if f else "" for f in facts)])
    return Table(
        "compare", "Side by side", ["Measure", *(d.symbol for d in ds)], rows, ["text"] * (len(ds) + 1), ds[0].as_of
    )


def brief(s: Section, d: Dossier, *, tables: int = 0, quotes: int = 3) -> str:
    """Sentences and judgements of a section, with at most a few tables and quotes."""
    out = [f"- {d.render(x)}" for x in s.lines]
    out += [f"- ({MARK[c.status]}) {c.label}" + (f": {d.render(c.text)}" if c.text else "") for c in s.checks]
    text = "\n".join(out)
    text += "".join("\n\n" + table_md(t) for t in s.tables[:tables] if t.rows)
    return (text + "".join("\n\n" + quote_md(q) for q in s.quotes[:quotes])).strip()


def headline(d: Dossier) -> str:
    return d.render("**{thesis.verdict}** on balance").capitalize() if d.get("thesis.verdict") else ""


def memo(d: Dossier, mode: str = "deep_research", *, level: int = 2) -> str:
    """Verdict first, then valuation, earnings, management and risks."""
    h = "#" * level
    parts = [f"{h} {d.name} ({d.symbol})", section_md(d.sections["thesis"], d, level=level + 1)]
    if mode == "summary":
        return "\n\n".join(parts)
    for title, names in PARTS:
        body = [brief(d.sections[n], d, tables=1 if n in ("val", "gr", "own") else 0) for n in names
                if n in d.sections and not (mode == "business" and n in PRICES)]  # fmt: skip
        body = [b for b in body if b]
        if body:
            parts.append(f"{h}# {title}\n\n" + "\n\n".join(body))
    return "\n\n".join(parts)


def answer(ds: list[Dossier], question: str, mode: str = "deep_research") -> list[str]:
    """Markdown blocks. A narrow question gets the sections it is about; a general one gets the memo."""
    about = () if mode == "summary" else focus(question)
    out = []
    if len(ds) > 1:
        out.append(table_md(comparison(ds, prices=mode != "business")))
    for d in ds:
        names = [n for n in about if n in d.sections and not (mode == "business" and n in PRICES)]
        if names:
            out.append(
                f"## {d.name} ({d.symbol})\n\n" + "\n\n".join(section_md(d.sections[n], d, level=3) for n in names)
            )
        else:
            out.append(memo(d, mode))
    return out
