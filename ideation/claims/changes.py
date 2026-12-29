# ruff: noqa: E501
"""This call against the one before: tone, topics, guidance and whether questions were answered."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ideation.claims.guidance import CUT, RAISED, Guidance
from ideation.claims.pages import flat, is_whole
from ideation.claims.speakers import ANALYST, MANAGEMENT, Turn
from ideation.claims.topics import MAX_CHARS
from ideation.text import clean
from ideation.text.extract import count_tokens, rate_features

DEFLECT = re.compile(
    r"(?i)\b(?:(?:we(?:'ll| will| can)?|i(?:'ll| will)?) (?:come|get|revert) back to you|revert(?:ing)? (?:back )?to you|"
    r"take (?:it|this|that) off-?line|(?:connect|discuss|share) (?:with you |it |this |that )?(?:off-?line|separately)|"
    r"(?:don't|do not|can't|cannot|won't|will not|would not|wouldn't|not) (?:really |be able to |like to |want to )?"
    r"(?:give(?: out| any| a| specific)?|provide|share|disclose|comment(?: on)?|quantify|call out|break ?up|spell out)"
    r"(?! (?:you )?(?:an? )?(?:idea|example|sense|colou?r))|"
    r"(?:difficult|hard|too early|premature) to (?:say|comment|quantify|predict|guide|give|call)|"
    r"not (?:in a position|able) to (?:share|comment|disclose|quantify|say)|not something (?:we|that we) (?:disclose|share)|"
    r"we (?:don't|do not) (?:give|provide) (?:any )?(?:specific )?guidance)\b"
)
TONE_STEP = 0.25
"""A move in net tone (positive minus negative words over their sum) worth reporting; about one call in ten drops this far."""
APPEARED, ABSENT = 2.0, 0.3
"""Sentences per 100: a topic "appeared" when it goes from under ABSENT to over APPEARED."""


@dataclass
class Talk:
    """What one call said, reduced to what a comparison needs."""

    tone_prepared: float | None = None
    tone_qa: float | None = None
    rates: dict[str, float] = field(default_factory=dict)
    questions: int = 0
    deflections: int = 0


@dataclass
class Changes:
    tone_prepared: float | None = None
    tone_qa: float | None = None
    appeared: list[str] = field(default_factory=list)
    disappeared: list[str] = field(default_factory=list)
    raised: list[Guidance] = field(default_factory=list)
    cut: list[Guidance] = field(default_factory=list)


def tone(texts: list[str], minimum: int = 150) -> float | None:
    """Net tone of some speech on the lexicon the feature pipeline uses; None when there is too little to judge."""
    counts = count_tokens(clean.tokenize_sentences(clean.clean_sentences("\n".join(texts))))
    return rate_features(counts)["tone_net"] if counts["n"] >= minimum else None


def deflections(turns: list[Turn]) -> tuple[int, int, tuple[str, int, str] | None]:
    """(analyst turns, answers that put the question off, the first such sentence as (text, page, speaker))."""
    asked = sum(1 for t in turns if t.qa and t.role == ANALYST and "?" in t.text)
    count, example = 0, None
    for t in turns:
        if not (t.qa and t.role == MANAGEMENT):
            continue
        for s in t.whole_sentences():
            if DEFLECT.search(flat(s)):
                count += 1
                if example is None and is_whole(s) and 25 <= len(flat(s)) <= MAX_CHARS:
                    example = (flat(s), t.page, t.speaker)
    return asked, count, example


def _moved(new: float | None, old: float | None) -> float | None:
    return None if new is None or old is None else new - old


def compare_talk(now: Talk, before: Talk, guidance: list[Guidance]) -> Changes:
    """``guidance`` already carries its direction against the earlier call."""
    topics = sorted(set(now.rates) | set(before.rates))
    return Changes(
        _moved(now.tone_prepared, before.tone_prepared),
        _moved(now.tone_qa, before.tone_qa),
        [t for t in topics if now.rates.get(t, 0) >= APPEARED and before.rates.get(t, 0) < ABSENT],
        [t for t in topics if before.rates.get(t, 0) >= APPEARED and now.rates.get(t, 0) < ABSENT],
        [g for g in guidance if g.direction == RAISED],
        [g for g in guidance if g.direction == CUT],
    )
