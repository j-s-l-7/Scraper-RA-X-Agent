# ruff: noqa: E501
"""Company pages for the names on this week's lists, built in a few processes, and what the policy needs from them."""

from __future__ import annotations

import multiprocessing
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from typing import Any

import pandas as pd

from ideation.agents.base import Base
from ideation.agents.facts import Dossier
from ideation.agents.relative import unranked_reason
from ideation.agents.thesis import line_of, scored
from ideation.agents.universe import FLOORS, tradable
from ideation.pit.lags import shp_available_from
from ideation.weekly.policy import Open, View

WORKERS = 3
CHUNK = 6
EVENT_WORDS = {
    "demerger": "a business was separated on {day}",
    "notice": "a bonus or split on {day} was recorded only in part",
    "odd": "a jump of {move:+.0f}% between two trading days, on {day}, has no notice that explains it",
}


def _chunk(ids: list[int], today: date, filings: bool) -> tuple[list[Dossier], list[tuple[int, str]]]:
    """Runs in a worker process."""
    import warnings

    warnings.filterwarnings("ignore")
    from ideation.agents.dossier import build_dossier, open_context
    from ideation.agents.filings import provider
    from ideation.config import get_settings

    settings = get_settings()
    ctx, read = open_context(settings, ids, today), provider(settings) if filings else None
    done, failed = [], []
    for i in ids:
        try:
            done.append(build_dossier(ctx, i, filings=read))
        except Exception as exc:
            failed.append((i, f"{type(exc).__name__}: {exc}"))
    return done, failed


def dossiers(ids: Iterable[int], today: date, *, filings: bool = True, workers: int = WORKERS) -> tuple[dict[int, Dossier], list[tuple[int, str]]]:
    ids = sorted(set(ids))
    parts = [ids[i : i + CHUNK] for i in range(0, len(ids), CHUNK)]
    done: dict[int, Dossier] = {}
    failed: list[tuple[int, str]] = []
    if not parts:
        return done, failed
    with ProcessPoolExecutor(min(workers, len(parts)), mp_context=multiprocessing.get_context("spawn")) as pool:
        for got, bad in pool.map(_chunk, parts, [today] * len(parts), [filings] * len(parts)):
            done |= {d.company_id: d for d in got}
            failed += bad
    return done, failed


def event_words(base: Base, company_id: int) -> str:
    since = base.as_of - timedelta(days=365)
    for kind, words in EVENT_WORDS.items():
        e = base.prices.event(company_id, kind, since)
        if e is not None:
            return words.format(day=f"{e['day'].day} {e['day']:%b %Y}", move=100 * (e["factor"] - 1))
    return ""


def stop_today(base: Base, company_id: int, levels: dict[str, Any]) -> float | None:
    """The stop a call was issued with, on today's share basis (a later split or bonus lowers it)."""
    stop, basis = levels.get("stop"), levels.get("price_basis")
    if not stop or not basis:
        return None
    raw, px = (base.prices.of(company_id, f) for f in ("close_raw", "px"))
    raw, px = raw[raw.index <= pd.Timestamp(basis)], px[px.index <= pd.Timestamp(basis)]
    return float(stop) * float(px.iloc[-1]) / float(raw.iloc[-1]) if len(raw) and len(px) else None


def promoters_public_on(d: Dossier | None) -> str:
    """The day the promoter figure in use was due to be public, by the same lag rule the features use."""
    for f in d.sections["own"].facts if d and "own" in d.sections else ():
        if f.key.split(".")[-1] == "prom_qoq" and f.as_of:
            return shp_available_from(f.as_of).isoformat()
    return ""


def view_of(base: Base, company_id: int, ranks: dict[str, pd.Series], d: Dossier | None, opened: Open | None) -> View:
    row = base.table.loc[company_id]
    ok = bool(tradable(base.table.loc[[company_id]]).iloc[0])
    against = tuple(d.render(line_of(c)) for c in d.checks("bad") if scored(c)) if d else ()
    half = all(float(row[k]) >= f / 2 for k, f in FLOORS.items() if pd.notna(row[k]))
    px = base.prices.of(company_id)
    sold = row["prom_qoq"]
    return View(
        rank={h: float(r[company_id]) if company_id in r.index else None for h, r in ranks.items()},
        tradable=ok,
        still_liquid=half,
        verdict=d.get("thesis.verdict") if d else None,
        score=d.get("thesis.score") if d else None,
        against=against,
        event=event_words(base, company_id),
        close=float(px.iloc[-1]) if len(px) else None,
        stop=stop_today(base, company_id, opened.levels) if opened else None,
        promoter_qoq=float(sold) if pd.notna(sold) else None,
        promoter_known=promoters_public_on(d),
        unranked=unranked_reason(row) if ok else "below the liquidity floor",
    )


def unranked(base: Base, ranks: dict[str, pd.Series], horizon: str = "1Y") -> pd.DataFrame:
    """Liquid companies the model gives no rank, largest first, with the reason."""
    t = base.table[tradable(base.table)]
    t = t[~t.index.isin(ranks[horizon].index)].sort_values("mcap", ascending=False)
    why = [event_words(base, int(i)) or unranked_reason(r) for i, r in t.iterrows()]
    return t[["symbol", "name", "industry_group", "mcap"]].assign(reason=why)
