"""Alerts on any measure of the research table: ``ideation alerts add TCS pe --below 15``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any

import pandas as pd
import typer

from ideation.agents.facts import fmt
from ideation.agents.universe import METRICS

app = typer.Typer(no_args_is_help=True, help="Alerts on prices and measures, checked against the latest research base.")


@dataclass(frozen=True)
class Alert:
    alert_id: int
    company_id: int
    symbol: str
    measure: str
    above: bool
    level: float
    note: str
    fired: bool

    def text(self, value: float | None = None) -> str:
        label, unit = (
            ("Close", "inr") if self.measure == "close" else (METRICS[self.measure].label, unit_of(self.measure))
        )
        now = "" if value is None else f"; now {fmt(value, unit)}"
        return f"{self.symbol}: {label} {'above' if self.above else 'below'} {fmt(self.level, unit)}{now}"


def unit_of(measure: str) -> str:
    return METRICS[measure].unit


def add(
    conn: Any, table: pd.DataFrame, company_id: int, measure: str, above: bool, level: float, note: str = ""
) -> int:
    if measure != "close" and measure not in METRICS:
        raise ValueError(f"unknown measure {measure!r}: use close, {', '.join(METRICS)}")
    row = conn.execute(
        "insert into ideation.alert (company_id, symbol, measure, above, level, note) values (%s, %s, %s, %s, %s, %s)"
        " on conflict (company_id, measure, above, level) do update set note = excluded.note, fired_at = null,"
        " fired_with = null returning alert_id",
        (company_id, str(table.loc[company_id, "symbol"]), measure, above, level, note),
    ).fetchone()
    return int(row[0])


def stored(conn: Any) -> list[Alert]:
    rows = conn.execute("select alert_id, company_id, symbol, measure, above, level, note, fired_at is not null"
                        " from ideation.alert order by alert_id").fetchall()  # fmt: skip
    return [Alert(*r) for r in rows]


def due(alerts: list[Alert], table: pd.DataFrame) -> list[tuple[Alert, float]]:
    """Alerts whose condition holds now, with the current value."""
    out = []
    for a in alerts:
        v = table[a.measure].get(a.company_id)
        if v is not None and pd.notna(v) and (float(v) > a.level if a.above else float(v) < a.level):
            out.append((a, float(v)))
    return out


def check(conn: Any, table: pd.DataFrame) -> list[tuple[Alert, float]]:
    """Alerts that hold now; the first time is remembered."""
    now = due(stored(conn), table)
    for a, v in now:
        if not a.fired:
            conn.execute(
                "update ideation.alert set fired_at = now(), fired_with = %s where alert_id = %s", (v, a.alert_id)
            )
    return now


def _open() -> tuple[Any, Any]:
    from ideation.agents import base
    from ideation.config import get_settings
    from ideation.db.writer import Writer

    settings = get_settings()
    return Writer.from_settings(settings), base.load(settings)


@app.command("add")
def add_cmd(
    symbol: str,
    measure: Annotated[str, typer.Argument(help="close, pe, roce, ret_1m ... (any column of the research table)")],
    above: Annotated[float | None, typer.Option(help="Fire above this level.")] = None,
    below: Annotated[float | None, typer.Option(help="Fire below this level.")] = None,
    note: str = "",
) -> None:
    from ideation.agents.names import Names

    if (above is None) == (below is None):
        raise typer.BadParameter("give either --above or --below")
    writer, base = _open()
    m = Names(base.table).one(symbol)
    if m is None:
        raise typer.BadParameter(f"no listed company matches {symbol!r}")
    level = above if above is not None else below
    try:
        with writer.connect() as conn:
            typer.echo(
                f"alert {add(conn, base.table, m.company_id, measure, above is not None, float(level or 0), note)} set"
            )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None


@app.command("list")
def list_cmd() -> None:
    writer, _ = _open()
    with writer.connect() as conn:
        for a in stored(conn):
            typer.echo(f"{a.alert_id}  {a.text()}{'  (has fired)' if a.fired else ''}  {a.note}")


@app.command("remove")
def remove_cmd(alert_id: int) -> None:
    writer, _ = _open()
    with writer.connect() as conn:
        n = conn.execute("delete from ideation.alert where alert_id = %s", (alert_id,)).rowcount
    typer.echo("removed" if n else "no such alert")


@app.command("check")
def check_cmd() -> None:
    writer, base = _open()
    with writer.connect() as conn:
        now = check(conn, base.table)
    for a, v in now:
        typer.echo(a.text(v))
    typer.echo(f"{len(now)} alert(s) hold on prices to {base.as_of}")
