# ruff: noqa: E501
"""Lists of companies by a measure ("lowest P/E in cement") and fixed screens (contrarian ideas)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import pandas as pd

from ideation.agents.facts import Table
from ideation.agents.universe import METRICS, tradable

WORDS: tuple[tuple[str, str], ...] = (
    (r"free cash flow", "fcf_yield"), (r"ev[/ ]ebitda", "ev_ebitda"), (r"price[- ]to[- ]book|p/?b\b", "pb"),
    (r"p/?e\b|price[- ]to[- ]earnings|cheapest|expensive|earnings multiple", "pe"), (r"peg\b", "peg"),
    (r"dividend", "div_yield"), (r"roce|return on capital", "roce"), (r"roe\b|return on equity", "roe"),
    (r"revenue growth|sales growth", "rev_cagr3"), (r"profit growth|earnings growth|fastest[- ]growing", "np_cagr3"),
    (r"operating margin|margins?\b", "opm_ttm"), (r"debt|leverage", "de"), (r"bad loans?|npa", "gnpa"),
    (r"promoter", "prom"), (r"market (?:value|cap\w*)|largest|biggest|smallest", "mcap"), (r"volatil", "vol_1y"),
    (r"momentum|best perform\w*|worst perform\w*|gainers?|losers?|returned?s?\b", "ret_12m"),
    (r"52[- ]week high|near (?:their|its) high", "dist_high"), (r"liquid|traded", "adv20"),
)  # fmt: skip
ASK = re.compile(
    r"\b(?:which|what|list|show|find|screen|top \d*|best|worst|highest|lowest|cheapest|largest|biggest|smallest|fastest|most|least)\b", re.I)  # fmt: skip
LOW = re.compile(r"\b(?:lowest|least|cheapest|smallest|worst|losers?|low|weakest)\b", re.I)
HIGH = re.compile(r"\b(?:highest|most|largest|biggest|best|top|gainers?|high|strongest|fastest|expensive)\b", re.I)
CONTRARIAN = re.compile(
    r"\bcontrarian|beaten[- ]down|out of favou?r|unloved|fallen (?:quality|angels?)|turnaround", re.I
)
SHOW = ("mcap", "pe", "roce", "np_ttm_g", "eps_cagr3", "de", "ret_12m")


@dataclass(frozen=True)
class Screen:
    title: str
    table: Table
    ids: list[int]


def group_in(question: str, table: pd.DataFrame) -> tuple[str, str] | None:
    """The sector, industry group, industry or line of business named in the question: (column, value)."""
    low = re.sub(r"[^a-z0-9& ]", " ", question.lower())
    synonyms = {" it ": "information technology", " banks ": "banks", " bank ": "banks", " pharma ": "pharmaceuticals",
                " auto ": "automobile", " fmcg ": "fast moving consumer goods", " cement ": "cement", " power ": "power",
                " telecom ": "telecommunication", " metals ": "metals", " realty ": "realty", " chemicals ": "chemicals"}  # fmt: skip
    raw = f" {re.sub(r'[^A-Za-z0-9& ]', ' ', question)} "
    if " IT " not in raw:
        synonyms.pop(" it ")
    text = f" {low} " + " ".join(v for k, v in synonyms.items() if k in f" {low} ")
    best: tuple[int, str, str] | None = None
    for col in ("sector", "industry_group", "industry", "sub_industry"):
        for v in table[col].dropna().unique():
            words = re.sub(r"[^a-z0-9& ]", " ", str(v).lower()).split()
            core = " ".join(words)
            hit = core in text or (words and len(words[0]) > 4 and f" {words[0]} " in text and len(words) <= 3)
            if hit and (best is None or len(core) > best[0]):
                best = (len(core), col, str(v))
    return best[1:] if best else None


def contrarian(table: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Good businesses the market has turned away from: far below the high, yet profitable, growing and not indebted."""
    t = table[tradable(table) & ~table["lender"].astype(bool)]
    keep = (
        (t["dist_high"] <= -30)
        & (t["roce_3y"] >= 15)
        & (t["np_ttm_g"] > 0)
        & (t["de"] < 0.5)
        & (t["cfo_np_3y"] >= 0.7)
        & (t["pe"] <= 30)
    )
    return t[keep].sort_values("dist_high").head(n)


def run(question: str, table: pd.DataFrame, as_of: date) -> Screen | None:
    """None when the question names neither a measure nor a known screen."""
    if CONTRARIAN.search(question):
        t = contrarian(table)
        rule = "30% or more below the year's high, return on capital of 15% or more over three years, profit rising, little debt, cash-backed, P/E up to 30"
        return Screen(
            "Contrarian candidates",
            as_table(t, [*SHOW, "dist_high"], "Contrarian candidates", as_of, rule),
            [int(i) for i in t.index],
        )
    metric = next((m for rx, m in WORDS if re.search(rf"\b(?:{rx})", question, re.I)), None)
    if metric is None or not ASK.search(question):
        return None
    t = table[tradable(table)]
    where = group_in(question, t)
    if where:
        t = t[t[where[0]] == where[1]]
    t = t[t[metric].notna()]
    spec = METRICS[metric]
    low, high = LOW.search(question), HIGH.search(question)
    ascending = bool(low) if low or high else spec.better < 0
    if re.search(r"\bcheapest\b", question, re.I):
        ascending = True
    if re.search(r"\bbest\b", question, re.I) and spec.better:
        ascending = spec.better < 0
    m = re.search(r"\b(?:top|best|first)?\s*(\d{1,2})\b", question)
    n = min(max(int(m[1]), 3), 30) if m and 0 < int(m[1]) <= 50 else 10
    t = t.sort_values([metric, "mcap"], ascending=[ascending, False]).head(n)
    title = f"{'Lowest' if ascending else 'Highest'}: {spec.label}" + (f", {where[1]}" if where else "")
    cols = [metric, *(c for c in SHOW if c != metric)]
    return Screen(
        title, as_table(t, cols, title, as_of, "companies above the liquidity floors"), [int(i) for i in t.index]
    )


def as_table(t: pd.DataFrame, cols: list[str], title: str, as_of: date, note: str) -> Table:
    rows = [[f"{r['symbol']}", str(r["name"]), *(r[c] for c in cols)] for _, r in t.iterrows()]
    return Table("screen", title, ["Symbol", "Company", *(METRICS[c].label for c in cols)], rows,
                 ["text", "text", *(METRICS[c].unit for c in cols)], as_of, "company accounts and prices", note)  # fmt: skip
