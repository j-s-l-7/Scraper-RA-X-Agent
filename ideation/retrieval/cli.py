"""``ideation docs``: index, search and summarise one company's filings."""

from __future__ import annotations

import time
from typing import Annotated, Any

import typer

from ideation.config import get_settings

app = typer.Typer(no_args_is_help=True, help="Search and summaries over one company's filings.")

Symbol = Annotated[str, typer.Argument(help="NSE symbol.")]
_LATEST = {"latest-call": "concall_transcript", "latest-annual": "annual_report"}


def load_catalog(settings: Any, symbol: str) -> tuple[int, list[dict[str, Any]]]:
    """``(company_id, its documents)`` from the lake."""
    from ideation.lake import queries as Q
    from ideation.lake.adapter import LakeMode, LakeReader

    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        ids = [r[0] for r in ses.fetch(Q.COMPANY) if (r[1] or "").upper() == symbol.upper()]
        if not ids:
            raise typer.BadParameter(f"unknown NSE symbol {symbol}")
        names = list(Q.AGENT_DOCUMENTS.sql.split("select ", 1)[1].split(" from ", 1)[0].split(", "))
        rows = ses.fetch(Q.AGENT_DOCUMENTS, {"ids": ids[:1]})
    return ids[0], [dict(zip(names, r, strict=True)) for r in rows]


def _prepare(symbol: str, doc_types: list[str] | None = None, newest: int | None = None):
    from ideation.retrieval.index import reader_for
    from ideation.retrieval.search import Library

    settings = get_settings()
    company_id, docs = load_catalog(settings, symbol)
    library = Library.from_settings(settings)
    start = time.perf_counter()
    report = library.ensure(company_id, docs, reader_for(settings.documents_root), doc_types, newest)
    return library, company_id, docs, report, time.perf_counter() - start


@app.command("index")
def index_cmd(
    symbol: Symbol,
    doc_type: Annotated[list[str] | None, typer.Option("--type", help="Only add these document types.")] = None,
    newest: Annotated[int | None, typer.Option(help="Only add the newest N of each type.")] = None,
) -> None:
    """Build or update the company's index."""
    library, _, _, r, seconds = _prepare(symbol, doc_type, newest)
    typer.echo(
        f"{symbol.upper()}: added {r.added}, removed {r.removed}, unreadable {r.unreadable}; {r.documents} documents, "
        f"{r.chunks} passages, {r.vectors} vectors; {r.path.stat().st_size / 1e6:.0f} MB; {seconds:.1f} s"
    )
    if library.embedder is None:
        typer.echo(f"keywords only: {library.note}")


@app.command("search")
def search_cmd(
    symbol: Symbol,
    query: Annotated[str, typer.Argument(help="Question or words.")],
    k: Annotated[int, typer.Option("--k", "-k", help="Passages to show.")] = 8,
    doc_type: Annotated[list[str] | None, typer.Option("--type", help="Search these document types.")] = None,
    since: Annotated[str | None, typer.Option(help="Documents from this date (YYYY-MM-DD).")] = None,
) -> None:
    """Best passages for a question, with document and page."""
    from datetime import date

    library, company_id, _, _, _ = _prepare(symbol)
    start = time.perf_counter()
    res = library.search(company_id, query, k, doc_type, date.fromisoformat(since) if since else None)
    typer.echo(f"mode={res.mode} {res.note} ({time.perf_counter() - start:.2f} s)")
    for i, hit in enumerate(res.hits, 1):
        typer.echo(f"\n{i}. {hit.quote(query).cite()}  [{', '.join(hit.matched_by)}]  {hit.heading}")
        typer.echo(" ".join(hit.text.split())[:600])


@app.command("summary")
def summary_cmd(
    symbol: Symbol,
    doc: Annotated[str, typer.Option(help="latest-call or latest-annual.")] = "latest-call",
) -> None:
    """Extractive summary of the latest call or annual report."""
    from ideation.retrieval.index import doc_sha, pick
    from ideation.retrieval.raptor import summarize

    if doc not in _LATEST:
        raise typer.BadParameter(f"--doc must be one of {sorted(_LATEST)}")
    library, company_id, docs, _, _ = _prepare(symbol)
    # newest first; a catalog row whose file is missing is not in the index, so the one before it is used
    found = ((d, summarize(library, company_id, doc_sha(d))) for d in pick(docs, [_LATEST[doc]], None))
    latest, nodes = next((f for f in found if f[1]), (None, []))
    if not nodes:
        raise typer.BadParameter(f"no readable {_LATEST[doc]} for {symbol.upper()}")
    newest = pick(docs, [_LATEST[doc]], None)
    skipped = [str(d["period_label"]) for d in newest[: newest.index(latest)]]
    if skipped:
        typer.echo(f"Note: newer catalogued documents have no readable file: {', '.join(skipped)}")
    root = nodes[-1]
    typer.echo(f"{symbol.upper()} {latest['period_label']}, pages {root.page_from}-{root.page_to}\n\n{root.text}")
    for n in [n for n in nodes if n.level == max(1, root.level - 1) and n is not root]:
        typer.echo(f"\n[pp. {n.page_from}-{n.page_to}] {n.text}")
