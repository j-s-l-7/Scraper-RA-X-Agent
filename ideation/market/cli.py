"""``ideation market``: print the market part of the weekly pack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer


def market_cmd(
    as_json: Annotated[bool, typer.Option("--json", help="Facts and tables as JSON instead of markdown.")] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Write to this file instead of printing.")] = None,
) -> None:
    """The state of the market: indices, breadth, flows, sectors, results, valuation and calendar."""
    from ideation.agents import base as research
    from ideation.agents.render import dossier_md
    from ideation.config import get_settings
    from ideation.lake.adapter import LakeMode, LakeReader
    from ideation.market.build import build_market
    from ideation.market.data import load_market

    settings = get_settings()
    base = research.load(settings)
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        data = load_market(ses, settings, base)
    dossier = build_market(base, data)
    text = json.dumps(dossier.to_json(), indent=1) + "\n" if as_json else dossier_md(dossier)
    if out is None:
        typer.echo(text, nl=False)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {out}")
