# ruff: noqa: E501
"""Optional second reader: a language model proposes claims, code decides which of them are true to the document.

A proposed quote survives only if :func:`find_quote` locates it and it is one or two whole sentences that management
spoke. Proposed guidance figures survive only if the quote itself states them.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from datetime import date
from typing import Any

from ideation.claims import guidance as G
from ideation.claims.pages import PageIndex, _norm, flat
from ideation.claims.topics import TOPICS, Sentence
from ideation.llm.client import PRICES, LlmClient, LlmError, tokens_of

PROMPT_VERSION = "claims-1"
MAX_CHARS = 60_000
MAX_TOKENS = 4000
SYSTEM = (
    "You read management's own remarks from one earnings call. Pick at most twenty claims an equity analyst would keep. "
    "Every quote must be one or two complete sentences copied character for character from the text. Fill the guidance "
    "fields only when the quote itself states a company-wide figure for a future period; otherwise use null."
)


def schema(kind: str) -> dict[str, Any]:
    nullable_number, nullable_text = {"type": ["number", "null"]}, {"type": ["string", "null"]}
    props = {
        "topic": {"type": "string", "enum": list(TOPICS[kind])},
        "stance": {"type": "string", "enum": ["positive", "neutral", "negative"]},
        "quote": {"type": "string"},
        "metric": {"type": ["string", "null"], "enum": [*G.METRICS, None]},
        "low": nullable_number,
        "high": nullable_number,
        "unit": nullable_text,
        "period": nullable_text,
    }
    claim = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": claim}},
        "required": ["claims"],
        "additionalProperties": False,
    }


def estimate(docs: Iterable[Any], llm: LlmClient | None = None) -> float:
    """Worst-case USD of reading these catalog rows (only transcripts are sent), before any call."""
    total = 0.0
    for d in docs.to_dict("records") if hasattr(docs, "to_dict") else docs:
        if d.get("doc_type") != "concall_transcript":
            continue
        chars = d.get("char_count")
        chars = MAX_CHARS if chars is None or chars != chars else min(int(chars), MAX_CHARS)
        if llm:
            total += llm.worst_case(chars + len(SYSTEM) + 800, MAX_TOKENS)
        else:
            dearest = max(PRICES.values(), key=lambda p: p[1])
            total += tokens_of(chars + len(SYSTEM) + 800) / 1e6 * dearest[0] + MAX_TOKENS / 1e6 * dearest[1]
    return total


def _spoken(sents: list[Sentence]) -> set[str]:
    """Normalised single sentences and neighbouring pairs from one speaker."""
    out = {_norm(s.text) for s in sents}
    out |= {_norm(f"{a.text} {b.text}") for a, b in itertools.pairwise(sents) if a.speaker == b.speaker}
    return out


def _supported(claim: dict[str, Any], quote: str, doc_date: date) -> G.Guidance | None:
    name = claim.get("metric")
    if name not in G.METRICS or (claim.get("low") is None and claim.get("high") is None):
        return None
    rx, kind = G.METRICS[name]
    period = G.target_period(quote, doc_date)
    if not rx.search(quote) or period is None or G.disqualified(quote):
        return None
    for _, low, high, unit in G.values(quote, "amount_or_pct" if kind in ("pct", "amount") else kind):
        if (low, high) == (claim.get("low"), claim.get("high")):
            if (kind == "pct" and unit != "%") or (kind == "amount" and unit != "cr"):
                return None
            return G.Guidance(name, low, high, unit, *period)
    return None


def read_call(
    llm: LlmClient, sents: list[Sentence], index: PageIndex, kind: str, doc_date: date
) -> tuple[list[tuple[str, Sentence]], list[tuple[G.Guidance, Sentence]], int] | None:
    """(quotes, guidance, dropped) from the model, or None when it could not be asked."""
    if not sents:
        return None
    text = "\n".join(flat(s.text) for s in sents)[:MAX_CHARS]
    try:
        reply = llm.json(
            task="claims",
            version=PROMPT_VERSION,
            system=SYSTEM,
            user=f"<document>\n{text}\n</document>",
            schema=schema(kind),
            max_tokens=MAX_TOKENS,
        )
    except LlmError:
        return None
    spoken = _spoken(sents)
    quotes: list[tuple[str, Sentence]] = []
    found: list[tuple[G.Guidance, Sentence]] = []
    dropped = 0
    for claim in reply.data["claims"]:
        quote = flat(claim["quote"])
        page = index.find(quote)
        if page is None or _norm(quote) not in spoken:
            dropped += 1
            continue
        owner = next((s for s in sents if _norm(s.text) in _norm(quote)), sents[0])
        sent = Sentence(quote, page, owner.speaker, owner.qa)
        quotes.append((claim["topic"], sent))
        if g := _supported(claim, quote, doc_date):
            found.append((g, sent))
    return quotes, found, dropped
