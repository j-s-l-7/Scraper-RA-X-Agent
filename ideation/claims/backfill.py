"""Read the filings of many companies once, so that a weekly run finds every document in the cache."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from ideation.agents.filings import labels
from ideation.claims.section import build_filings
from ideation.text.reader import read_numbered_pages

Done = tuple[int, float, str]
"""Company, seconds, and what went wrong (empty when nothing did)."""


def warm(root: Path, cache_dir: Path, as_of: date, job: tuple[int, pd.DataFrame, dict[str, Any]]) -> Done:
    """One company that cannot be read does not stop the others."""
    company_id, docs, company = job
    start = time.perf_counter()
    try:
        build_filings(docs, partial(read_numbered_pages, root), as_of, cache_dir=cache_dir, company=company)
        error = ""
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return company_id, time.perf_counter() - start, error


def backfill(docs: pd.DataFrame, table: pd.DataFrame, root: Path, cache_dir: Path, as_of: date, workers: int = 2,
             progress: Callable[[Done], None] = lambda r: None) -> list[Done]:  # fmt: skip
    """``docs``: rows of ``AGENT_DOCUMENTS``; ``table``: the companies' industry labels by company id. The labels are
    part of the cache key, so they must be the ones the dossier uses."""
    jobs = [(int(i), g, labels(table.loc[i])) for i, g in docs.groupby("company_id", sort=False) if i in table.index]
    work = partial(warm, root, cache_dir, as_of)
    out = []
    if workers <= 1:
        for job in jobs:
            out.append(work(job))
            progress(out[-1])
        return out
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(work, jobs):
            out.append(r)
            progress(r)
    return out
