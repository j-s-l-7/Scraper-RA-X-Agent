"""``ideation risk``: the risk report of the latest stored book of one capital."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from typing import Annotated, Any

import pandas as pd
import typer
from rich.console import Console

from ideation.agents import base as agent_base
from ideation.agents.facts import Dossier, jsonable
from ideation.agents.render import section_md
from ideation.config import get_settings
from ideation.lake import queries as Q
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.portfolio.config import load_costs, load_profiles
from ideation.risk.engine import Book
from ideation.risk.section import INDEX, limits, risk_section

console = Console(width=200)
BENCH_CODE = "^CRSLDX"
BENCH_SINCE = date(2005, 1, 1)


def stored_book(ses: Any, capital: float, profile: str) -> Book:
    """The latest model portfolio of this capital and profile."""
    books = ses.copy_arrow(Q.AGENT_PORTFOLIOS).to_pandas()
    mine = books[books["profile"] == profile]
    hit = mine[mine["capital_inr"] == capital]
    if hit.empty:
        have = ", ".join(f"{c:.0f}" for c in sorted(mine["capital_inr"]))
        raise LookupError(f"no stored {profile} book of capital {capital:.0f}; stored: {have or 'none'}")
    row = hit.iloc[0]
    metrics = json.loads(row["metrics"]) if isinstance(row["metrics"], str) else row["metrics"]
    weights = pd.Series({int(p["index"]): float(p["weight"]) for p in metrics["positions"]}, dtype=float)
    return Book(f"{profile} book of {row['as_of']}", float(capital), weights)


def load_bench(ses: Any) -> pd.Series:
    x = ses.copy_arrow(Q.AGENT_INDEX, {"codes": [BENCH_CODE], "since": BENCH_SINCE}).to_pandas()
    if x.empty:
        raise LookupError(f"no closes for {INDEX}")
    return x.set_index("date")["value"]


def risk_cmd(
    capital: Annotated[float, typer.Option(help="Capital tier of the stored book, rupees.")] = 100000,
    as_json: Annotated[bool, typer.Option("--json", help="Print the section as JSON.")] = False,
) -> None:
    """Risk report of the latest stored book: concentration, volatility, loss, stress, liquidity, limits."""
    settings = get_settings()
    cfg = load_profiles()
    base = agent_base.load(settings)
    try:
        with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
            book = stored_book(ses, capital, cfg["default_profile"])
            bench = load_bench(ses)
    except LookupError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from None
    section = risk_section(book, base, bench, limits(cfg), load_costs())
    if as_json:
        print(json.dumps(jsonable(asdict(section)), indent=2))
        return
    doc = Dossier(0, "BOOK", book.name, base.as_of)
    doc.put(section)
    text = f"# Risk report: {book.name}\n\nPrices to {base.as_of:%d %b %Y}.\n\n{section_md(section, doc)}\n"
    print(text)
