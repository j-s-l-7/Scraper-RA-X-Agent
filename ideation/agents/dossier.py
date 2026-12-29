"""One company's dossier: every section, built the same way for the weekly pack, ``ideation ask`` and the API."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from ideation.agents import fundamentals as F
from ideation.agents import positioning as P
from ideation.agents import relative as R
from ideation.agents import trading as X
from ideation.agents import valuation as V
from ideation.agents.base import Base, load
from ideation.agents.context import Company, Context, load_context
from ideation.agents.facts import Dossier, Section
from ideation.agents.thesis import data_quality, thesis
from ideation.lake.adapter import LakeMode, LakeReader

ORDER = (
    "snap",
    "thesis",
    "gr",
    "qual",
    "bs",
    "bank",
    "expectations",
    "filings",
    "val",
    "model",
    "peers",
    "sector",
    "tech",
    "derivatives",
    "liq",
    "own",
    "insiders",
    "ev",
    "gov",
    "data",
)
PRICES = ("val", "model", "tech", "derivatives", "liq", "sector")
MODES: dict[str, tuple[str, ...]] = {
    "deep_research": ORDER,
    "business": tuple(x for x in ORDER if x not in PRICES),
    "summary": ("snap", "thesis"),
}
Filings = Callable[[Company], Section | None]


def sections(c: Company, prices: bool = True) -> list[Section]:
    val = V.valuation(c)
    V.judge_implied(val, c.number("eps_cagr5"))
    own = X.ownership(c)
    parts = [X.snapshot(c), F.growth(c), F.quality(c), F.lender(c) if c.lender else F.balance(c), val]
    return [
        *parts,
        R.model(c),
        R.peers(c, prices),
        R.sector(c),
        X.technicals(c),
        X.liquidity(c),
        own,
        P.expectations(c, prices),
        P.insiders(c, own),
        P.derivatives(c),
        X.events(c),
        X.governance(c),
    ]


def build_dossier(
    ctx: Context, company_id: int, *, mode: str = "deep_research", filings: Filings | None = None
) -> Dossier:
    """Every section is built whatever the mode, so a sentence can name any fact; ``shown`` picks what is printed."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}: use one of {', '.join(MODES)}")
    c = ctx.company(company_id)
    d = Dossier(c.id, c.symbol, c.name, ctx.as_of)
    for s in sections(c, mode != "business"):
        d.put(s)
    if filings is not None and (s := filings(c)) is not None:
        d.put(s)
    d.put(thesis(c, d, skip=PRICES if mode == "business" else ()))
    d.put(data_quality(c, d))
    d.sections = {k: d.sections[k] for k in ORDER if k in d.sections}
    d.meta = {"mode": mode, "snap_id": ctx.base.snap_id, "predict_run": ctx.predict_run.get("run_id")}
    return d


def shown(d: Dossier) -> list[Section]:
    """The sections of the dossier's mode, in reading order."""
    return [d.sections[k] for k in MODES[d.meta.get("mode", "deep_research")] if k in d.sections]


def open_context(settings: Any, ids: list[int], today: date, base: Base | None = None) -> Context:
    base = base or load(settings)
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        return load_context(ses, settings, base, ids, today)
