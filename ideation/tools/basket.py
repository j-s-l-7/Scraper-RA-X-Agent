# ruff: noqa: E501
"""A custom index: any list of companies, weighted equally, by market value or by inverse volatility."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from ideation.agents.facts import Dossier, Section, Table

WEIGHTS = ("equal", "mcap", "low-vol")
REBALANCE = 63


def weights_of(table: pd.DataFrame, ids: list[int], how: str) -> pd.Series:
    if how not in WEIGHTS:
        raise ValueError(f"unknown weighting {how!r}: use one of {', '.join(WEIGHTS)}")
    x = {"equal": pd.Series(1.0, index=ids), "mcap": table.loc[ids, "mcap"], "low-vol": 1 / table.loc[ids, "vol_1y"]}[
        how
    ]
    x = x.astype(float).replace([np.inf, -np.inf], np.nan)
    if x.isna().any():
        missing = ", ".join(table.loc[x.index[x.isna()], "symbol"])
        raise ValueError(f"no figure to weight by for {missing}; use equal weights")
    return x / x.sum()


def level(tr: pd.DataFrame, w: pd.Series) -> pd.Series:
    """Index level from 100, held between quarterly rebalances. It starts when every member has a price."""
    p = tr[w.index].ffill().dropna()
    if len(p) < 2:
        raise ValueError("the companies have no common price history")
    parts, value = [], 100.0
    for i in range(0, len(p) - 1, REBALANCE):
        block = p.iloc[i : i + REBALANCE + 1]
        run = value * (block / block.iloc[0] * w).sum(axis=1)
        parts.append(run if not parts else run.iloc[1:])
        value = float(run.iloc[-1])
    return pd.concat(parts)


def basket(base: Any, bench: pd.Series, ids: list[int], how: str = "equal", since: date | None = None) -> Dossier:
    w = weights_of(base.table, ids, how)
    tr = pd.DataFrame({i: base.prices.of(i, "tr") for i in ids})
    x = level(tr if since is None else tr[tr.index >= pd.Timestamp(since)], w)
    b = bench.copy()
    b.index = pd.to_datetime(b.index)
    b = b.reindex(x.index).ffill()
    d = Dossier(0, "BASKET", f"Custom index, {how} weights", base.as_of)
    s = Section("basket", "Custom index")
    a, src = base.as_of, "NSE closes with dividends; weights reset every 63 sessions; no trading costs"
    s.add("start", "First day", x.index[0].date(), "date", a, src)
    s.add("ret", "Return since the first day", x.iloc[-1] - 100, "%+", a, src)
    s.add(
        "bench",
        "Nifty 500 price index over the same days",
        100 * (b.iloc[-1] / b.iloc[0] - 1),
        "%+",
        a,
        "NSE index closes",
    )
    s.add("vol", "Volatility a year", 100 * float(np.log(x).diff().std() * np.sqrt(252)), "%", a, src)
    s.add("dd", "Worst fall from a high", 100 * float((x / x.cummax() - 1).min()), "%+", a, src)
    s.say("From {basket.start} the basket returned {basket.ret} against {basket.bench} for the Nifty 500 (which leaves out "
          "dividends), with a volatility of {basket.vol} and a worst fall of {basket.dd}.")  # fmt: skip
    s.say("These companies were chosen today, so the past return is flattered by hindsight.")
    t = base.table.loc[ids]
    rows = [[r["symbol"], r["name"], 100 * w[i], r["pe"], r["roce"], r["ret_12m"]] for i, r in t.iterrows()]
    s.tables.append(Table("members", "Members", ["Symbol", "Company", "Weight", "P/E", "Return on capital", "Return, 12 months"],
                          rows, ["text", "text", "%", "x", "%", "%+"], a, "company accounts and prices"))  # fmt: skip
    d.put(s)
    return d


def index_cmd(
    symbols: Annotated[str, typer.Argument(help="Comma list, e.g. TCS,INFY,HCLTECH")],
    weight: Annotated[str, typer.Option(help=f"One of {', '.join(WEIGHTS)}.")] = "equal",
) -> None:
    """Build a custom index from a list of companies and compare it with the Nifty 500."""
    from ideation.agents import base as research
    from ideation.agents.names import Names
    from ideation.agents.render import dossier_md
    from ideation.config import get_settings
    from ideation.lake.adapter import LakeMode, LakeReader
    from ideation.risk.cli import load_bench

    settings = get_settings()
    base = research.load(settings)
    names = Names(base.table)
    found = {x.strip(): names.one(x.strip()) for x in symbols.split(",") if x.strip()}
    if bad := [k for k, m in found.items() if m is None]:
        raise typer.BadParameter(f"no listed company matches {', '.join(bad)}")
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        bench = load_bench(ses)
    try:
        d = basket(base, bench, list(dict.fromkeys(m.company_id for m in found.values() if m)), weight)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    typer.echo(dossier_md(d))
