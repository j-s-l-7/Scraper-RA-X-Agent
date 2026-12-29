# ruff: noqa: E501
"""``ideation daily``: a short check between weekly runs. It reads the newest closing prices, tests the alerts and the open
calls against them, and lists new exchange announcements on the open names. It makes no calls and takes no snapshot."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import typer

SCALES = ("mcap", "pe", "pb", "ps", "peg")
JUMP = (0.7, 1.4)
"""a wider change since the weekly run is more likely a split or bonus than a price move, so it is reported, not used"""


def refreshed(table: pd.DataFrame, closes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The weekly table with today's closes and the measures that move one for one with the price, and names left alone."""
    now = table["symbol"].map(closes.set_index("symbol")["close"])
    k = now / table["close"]
    odd = k.notna() & ~k.between(*JUMP)
    k = k.where(k.notna() & ~odd, 1.0)
    out = table.copy()
    out["close"] = table["close"] * k
    for c in SCALES:
        if c in out:
            out[c] = table[c] * k
    if "dist_high" in out:
        out["dist_high"] = (((1 + table["dist_high"] / 100) * k).clip(upper=1) - 1) * 100
    return out, sorted(table.loc[odd, "symbol"])


def breaches(opens: pd.DataFrame, table: pd.DataFrame, before: pd.DataFrame) -> list[str]:
    """Open buy calls whose published stop has been crossed. Stops are in the prices of their own date, so they are
    compared through the return since then, never with a price adjusted later."""
    out = []
    for r in opens.itertuples():
        stop, entry = (r.levels or {}).get("stop"), r.entry_price
        if not stop or r.company_id not in table.index or pd.isna(entry) or pd.isna(r.ret_pct):
            continue
        moved = table["close"][r.company_id] / before["close"][r.company_id]
        now = float(entry) * (1 + float(r.ret_pct) / 100) * moved
        if now < stop:
            out.append(f"{r.symbol} ({'one year' if r.horizon == '1Y' else 'three months'}) closed below its stop of Rs {stop:,.2f}.")
    return sorted(set(out))


def note(day: date, base_day: date, alerts: list[str], stops: list[str], news: pd.DataFrame, symbols: dict[int, str], odd: list[str]) -> str:
    def part(title: str, rows: list[str], none: str) -> list[str]:
        return [f"## {title}", "", *([f"- {r}" for r in rows] or [none]), ""]

    items = [f"{r.period_label}, {symbols.get(int(r.company_id), '')}: {' '.join(str(r.title).split())[:200]}" for r in news.itertuples()]
    out = [f"# Daily check, {day:%d %b %Y}", "", f"Closing prices of {day:%d %b %Y}; accounts and ranks from the weekly run of {base_day:%d %b %Y}. No calls are made here.", ""]
    out += part("Alerts that hold", alerts, "None.") + part("Stops crossed", stops, "None. The weekly run decides on closing a call.")
    out += part("Announcements on open names", items, "None in the last three days.")
    if odd:
        out += ["Prices moved too far since the weekly run to be read without a check (a split or bonus?): " + ", ".join(odd[:30]) + ".", ""]
    return "\n".join(out)


def daily_cmd() -> None:
    """Alerts, stops and announcements on the newest closing prices."""
    from ideation.agents import base as research
    from ideation.config import get_settings
    from ideation.db.writer import Writer
    from ideation.lake import queries as Q
    from ideation.lake.adapter import LakeMode, LakeReader
    from ideation.ledger.book import open_positions
    from ideation.tools import alerts as A

    settings = get_settings()
    base = research.load(settings)
    with Writer.from_settings(settings).connect() as conn, LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        closes = ses.copy_arrow(Q.AGENT_LAST_CLOSES).to_pandas()
        day = pd.Timestamp(closes["date"].iloc[0]).date()
        if day < base.as_of:
            raise typer.BadParameter(f"the newest prices ({day}) are older than the weekly run ({base.as_of})")
        table, odd = refreshed(base.table, closes)
        opens: Any = pd.concat([open_positions(conn, h) for h in ("1Y", "3M")], ignore_index=True)
        hold = [a.text(v) + (f" Note: {a.note}" if a.note else "") for a, v in A.check(conn, table)]
        ids = sorted({int(i) for i in opens["company_id"]})
        since = (datetime.now().date() - timedelta(days=3)).isoformat()
        news = ses.copy_arrow(Q.AGENT_ANNOUNCEMENTS, {"ids": ids, "since": since}).to_pandas()
    stops = breaches(opens, table, base.table)
    text = note(day, base.as_of, hold, stops, news, base.table["symbol"].to_dict(), [s for s in odd if s in set(opens["symbol"])])
    out = settings.data_dir / "reports" / str(day)
    out.mkdir(parents=True, exist_ok=True)
    (out / "daily.md").write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(f"written: {out / 'daily.md'}")
