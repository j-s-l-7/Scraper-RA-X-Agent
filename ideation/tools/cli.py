"""``ideation tax`` and ``ideation market-status``. The only place in ``ideation.tools`` that reads the clock."""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from ideation.tools import market_hours
from ideation.tools.tax import Lot, TaxError, compute

console = Console(width=200)


def _say(text: str) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


def _lot(raw: dict[str, Any]) -> Lot:
    try:
        dates = {k: date.fromisoformat(raw[k]) for k in ("buy_date", "sell_date") if raw.get(k)}
        return Lot(**{**raw, **dates})
    except (TypeError, ValueError, AttributeError) as e:
        raise TaxError(f"bad lot {raw!r}: {e}") from None


def tax_cmd(
    lots_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            help="JSON list of lots: buy_date, sell_date, quantity, buy_price, sell_price; optional charges, "
            "fmv_31jan2018, symbol, kind, stt_paid.",
        ),
    ],
    total_income: Annotated[str | None, typer.Option(help="Total income for the year, gains included (Rs).")] = None,
    unused_basic_exemption: Annotated[str, typer.Option(help="Unused basic exemption limit (Rs).")] = "0",
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
) -> None:
    """Capital gains tax on listed shares sold on the exchange, tax year 2026-27."""
    try:
        raw = json.loads(lots_file.read_text(encoding="utf-8"), parse_float=Decimal)
        if not isinstance(raw, list):
            raise TaxError("the lots file must hold a JSON list")
        result = compute([_lot(x) for x in raw], total_income, unused_basic_exemption)
    except (TaxError, json.JSONDecodeError) as e:
        _say(f"Refused: {e}")
        raise typer.Exit(1) from None
    if as_json:
        print(json.dumps(result.to_json(), indent=2))
        return
    for line in result.steps:
        _say(line)
    _say("\nAssumptions:")
    for line in result.assumptions:
        _say(f"- {line}")
    _say("\nSources:")
    for line in result.sources:
        _say(f"- {line}")


def market_status_cmd(
    at: Annotated[
        str | None, typer.Option(help="ISO time, India time unless an offset is given. Default: now.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
) -> None:
    """Is the NSE cash equity market open, and when does it next open and close."""
    try:
        now = datetime.fromisoformat(at) if at else datetime.now(market_hours.IST)
    except ValueError:
        _say(f"Refused: {at!r} is not an ISO date-time")
        raise typer.Exit(1) from None
    if now.tzinfo is None:
        now = now.replace(tzinfo=market_hours.IST)
    st = market_hours.status(now)
    if as_json:
        print(json.dumps(st.to_json(), indent=2))
        return
    fmt = "%a %d %b %Y %H:%M IST"
    _say(f"{st.state} at {st.now.strftime(fmt)}")
    _say(st.reason)
    _say(f"Next open:  {st.next_open.strftime(fmt) if st.next_open else 'not known'}")
    _say(f"Next close: {st.next_close.strftime(fmt) if st.next_close else 'not known'}")
