"""``ideation ledger``: seed from a stored ideas run, mark against prices, report."""

from __future__ import annotations

import re
from collections import Counter
from typing import Annotated, Any

import typer

from ideation.config import Settings, get_settings
from ideation.db.writer import Writer
from ideation.ledger.book import Rec, frame, record
from ideation.logs import setup_logging

app = typer.Typer(no_args_is_help=True, help="Track record of the recommendations (append-only).")

_STOP = re.compile(r"price stop: close below ([\d,]+(?:\.\d+)?)")
_SMA = re.compile(r"close below SMA50 \(([\d,]+(?:\.\d+)?)\)")


def levels_of(row: dict[str, Any]) -> dict[str, Any]:
    """Price levels a long call was published with. The stored text of an avoid call repeats the long template, so
    its levels mean nothing and are left out."""
    if row["side"] != "long":
        return {}
    out: dict[str, Any] = {}
    text = " ".join(row["invalidation"] or [])
    for key, pattern in (("stop", _STOP), ("sma50", _SMA)):
        if m := pattern.search(text):
            out[key] = float(m.group(1).replace(",", ""))
    return {**out, "price_basis": row["as_of"].isoformat()} if out else {}


def _reasons(row: dict[str, Any]) -> tuple[str, ...]:
    side = row["side"]
    which = "buy" if side == "long" else "avoid"
    conviction = f", conviction {row['conviction']}" if row["conviction"] else ""
    out = [f"Ranked {row['rank']} on the model's {row['horizon']} {which} list{conviction}."]
    drivers = ((row["thesis"] or {}).get("drivers") or {}).get("top" if side == "long" else "bottom") or []
    if drivers:
        verb = "Scored well on" if side == "long" else "Scored poorly on"
        out.append(f"{verb}: {', '.join(d['feature'] for d in drivers)}.")
    if row["flags"]:
        out.append(f"Flagged: {', '.join(row['flags'])}.")
    return tuple(out)


def rec_from_idea(row: dict[str, Any]) -> Rec:
    """An ``ideation.idea`` row as published: a long idea is NEW, an avoid idea is AVOID."""
    return Rec(
        as_of=row["as_of"],
        horizon=row["horizon"],
        company_id=int(row["company_id"]),
        symbol=row["symbol"],
        action="NEW" if row["side"] == "long" else "AVOID",
        side=row["side"],
        conviction=row["conviction"],
        reasons=_reasons(row),
        levels=levels_of(row),
    )


def seed_from_run(conn: Any, run_id: int) -> tuple[int, int]:
    """Record a finished ideas run's ideas, issued at the moment the run finished."""
    run = conn.execute("select kind, status, finished_at from ideation.run where run_id = %s", (run_id,)).fetchone()
    if not run or run[0] != "ideas" or run[1] not in ("ok", "superseded") or run[2] is None:
        raise ValueError(f"run {run_id} is not a successful ideas run")
    ideas = frame(
        conn,
        "select as_of, horizon, company_id, symbol, side, rank, conviction, thesis, invalidation, flags"
        " from ideation.idea where run_id = %s order by horizon, side, rank",
        (run_id,),
    )
    recs = [rec_from_idea(r) for r in ideas.to_dict("records")]
    return record(conn, run_id, run[2], recs, "seed")


def _init() -> Settings:
    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    return settings


@app.command()
def seed(ideas_run: Annotated[int, typer.Option(help="run_id of a successful `ideas` run.")]) -> None:
    """Record the stored ideas of an earlier ideas run."""
    settings = _init()
    with Writer.from_settings(settings).connect() as conn:
        inserted, existing = seed_from_run(conn, ideas_run)
    typer.echo(f"inserted {inserted}, already on record {existing}")


@app.command()
def mark() -> None:
    """Recompute every mark from the latest price snapshot."""
    from ideation.ledger.marks import run_mark
    from ideation.pit.contract import PitStore

    settings = _init()
    with Writer.from_settings(settings).connect() as conn:
        marks = run_mark(conn, PitStore.latest(settings.data_dir))
    counts = Counter(m["status"] for m in marks)
    typer.echo(f"marked {len(marks)}: {dict(sorted(counts.items()))}")


@app.command()
def report(write: Annotated[bool, typer.Option("--write", help="Also write reports/ledger.md.")] = False) -> None:
    """Hit rates and excess returns against the Nifty 500."""
    from ideation.ledger.report import render, summary

    settings = _init()
    with Writer.from_settings(settings).connect() as conn:
        text = render(summary(conn))
    typer.echo(text)
    if write:
        path = settings.data_dir / "reports" / "ledger.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        typer.echo(f"written to {path}")
