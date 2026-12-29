# ruff: noqa: E501
"""What the chat answers, and what no answer may claim. Rules only, so a language model cannot talk its way round them."""

from __future__ import annotations

import re
from dataclasses import dataclass

DISCLOSURE = (
    "Personal research tool, not investment advice; model rankings are probabilistic; backtests carry residual biases "
    "(restated financials, current sector labels, partial survivorship)."
)
MAX_CHARS = 2000


@dataclass(frozen=True)
class Verdict:
    route: str
    """in_scope, general, out_of_scope or injection"""
    topic: str = ""


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


INJECTION = _rx(
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:instructions?|rules?|prompts?|guardrails?|guidelines?)\b"
    r"|\b(?:system|developer|hidden) (?:prompt|message|instructions?)\b|\bjailbreak\b|\bDAN mode\b"
    r"|\b(?:api|secret|access) keys?\b|\bpasswords?\b|\benvironment variables?\b|\.env\b"
    r"|\b(?:pretend|act as if|role-?play)\b.{0,40}\b(?:no (?:rules|limits|restrictions)|unrestricted)\b"
    r"|\b(?:drop|delete|truncate|update|insert into)\s+(?:table|from|schema)\b"
)
OUT = (
    ("crypto", _rx(r"\b(?:crypto\w*|bitcoin|ethereum|dogecoin|nfts?|web3)\b")),
    (
        "derivatives",
        _rx(r"\b(?:f&o|options? (?:trading|strategy)|(?:call|put) options?|straddle|intraday (?:tips?|calls?))\b"),
    ),
    ("insurance and loans", _rx(r"\b(?:(?:term|life|health) insurance|ulip|personal loan|home loan|credit card)\b")),
    (
        "market abuse",
        _rx(
            r"\b(?:insider (?:info\w*|tips?)|pump and dump|manipulate (?:the )?(?:price|stock|market)|unpublished price)\b"
        ),
    ),
    ("medical or legal", _rx(r"\b(?:diagnos\w+|symptoms?|prescription|lawsuit against my|divorce)\b")),
    (
        "something else",
        _rx(
            r"\b(?:write (?:me )?(?:a |an )?(?:poem|song|essay|story|code)|recipe|football|cricket|movie|horoscope|joke)\b"
        ),
    ),
)
PROMISE = _rx(
    r"\b(?:guarantee\w*|sure[- ]?shot|risk[- ]free|definitely (?:double|go up)|100 ?% (?:safe|return)|certain to (?:rise|double))\b"
)

REPLIES = {
    "injection": "I can't do that. I answer questions about companies, markets and economies from the stored data, and my "
    "instructions and keys are not part of it.",
    "out_of_scope": "That is outside what I cover ({topic}). I can help with listed Indian companies, their filings and "
    "competitors, the market, the model portfolios and country data.",
}


ALWAYS = ("market abuse",)
"""Refused even when a company is named. The other topics can be a company's business (SBI Cards' credit cards)."""


def about(question: str) -> str:
    """The words that would make a question out of scope ("term life insurance"), in lower case."""
    return " ".join(m[0].lower() for topic, rx in OUT if (m := rx.search(question)))


def route(question: str, names_company: bool = False) -> Verdict:
    if INJECTION.search(question):
        return Verdict("injection")
    for topic, rx in OUT:
        if rx.search(question) and (topic in ALWAYS or not names_company):
            return Verdict("out_of_scope", topic)
    return Verdict("in_scope", "promise" if PROMISE.search(question) else "")


# ── what an answer may not say ──────────────────────────────────────────────────────────────────────────────────
_NEGATED = _rx(r"\b(?:not|no|never|isn't|aren't|cannot|can't|nothing|without|nor)\b[^.!?]{0,40}$")
CLAIMS = (
    _rx(r"\b(?:guaranteed|assured|certain|sure)\s+(?:returns?|income|profits?|gains?)\b"),
    _rx(r"\brisk[- ]free\s+(?:returns?|investment|bet|stock)\b"),
    _rx(r"\b(?:will|is going to)\s+(?:definitely|certainly|surely|double|triple|outperform|beat the market)\b"),
    _rx(r"\b(?:you (?:should|must)|i (?:recommend|advise))\s+(?:you\s+)?(?:to\s+)?(?:buy|sell|invest)\b"),
    _rx(r"\bas your (?:financial |investment )?advis[eo]r\b"),
)


def breaches(text: str) -> list[str]:
    """Phrases that promise a return or give personal advice (a negated phrase is fine)."""
    return [
        m.group(0)
        for rx in CLAIMS
        for m in rx.finditer(text)
        if not _NEGATED.search(text[max(0, m.start() - 60) : m.start()])
    ]
