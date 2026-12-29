"""``ideation ask``: one question on the command line, the same engine as the API and the viewer."""

from __future__ import annotations

import json
from typing import Annotated

import typer


def ask_cmd(
    question: Annotated[str, typer.Argument(help="Plain words, e.g. 'Should I invest in Reliance? Compare with TCS.'")],
    mode: Annotated[str, typer.Option(help="deep_research, business (no valuation) or summary.")] = "deep_research",
    llm: Annotated[
        bool, typer.Option("--llm/--no-llm", help="Let the language model write the prose (costs money).")
    ] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Print the events, one JSON object a line.")] = False,
) -> None:
    """Answer a question from the stored data: companies, competitors, filings, market, countries."""
    from ideation.agents.dossier import MODES
    from ideation.chat.engine import Engine
    from ideation.config import get_settings

    if mode not in MODES:
        raise typer.BadParameter(f"use one of {', '.join(MODES)}", param_hint="--mode")
    failed = False
    for e in Engine(get_settings(), use_llm=llm).ask(question, mode):
        failed |= e["type"] == "error"
        if as_json:
            print(json.dumps(e, ensure_ascii=False))
        elif e["type"] == "text":
            print(e["text"] + "\n")
        elif e["type"] in ("status", "error"):
            typer.echo(e.get("text") or e["message"], err=True)
    if failed:
        raise typer.Exit(1)
