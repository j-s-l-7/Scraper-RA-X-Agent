# ruff: noqa: E501
"""What management used to stress and no longer speaks of, over years of calls rather than from one to the next."""

from __future__ import annotations

import re
from collections import Counter
from statistics import median
from typing import Any

from ideation.claims.promises import _GENERIC, _NOT_NAMES

RECENT, MIN_EARLIER = 4, 4
ENOUGH = 60
"""Management sentences a call must have to be compared."""
STRESSED, GONE = 1.0, 0.2
"""Sentences per 100. A topic was stressed when the middle one of the earlier calls gave it the first; it has gone when
the last four average under the second as a share of that, and none reaches half of it."""
NAMED, OFTEN = 3, 3
"""A subject counts for a call when at least NAMED sentences name it, and was a theme when OFTEN earlier calls did."""
_PERSON = re.compile(r"\b(?:Mr|Ms|Mrs|Dr|Shri|Smt)\.?\s+((?:[A-Z][\w.]*\s*){1,4})")
_NO_SUBJECT = frozenset("y-o-y q-o-q yoy qoq mnc mncs gen msp binr sir madam".split())  # noqa: SIM905
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][A-Za-z0-9&]*(?:-[A-Za-z0-9]+)*(?:\s+[A-Z][A-Za-z0-9&]*(?:-[A-Za-z0-9]+)*){0,2}\b")


def subjects(sents: list[Any], common: frozenset[str], speakers: set[str]) -> dict[str, int]:
    """Names (places, brands, projects) management used, with the number of sentences; people are left out."""
    people = {w.lower() for n in speakers for w in re.findall(r"[A-Za-z]+", n)}
    for s in sents:
        people |= {w.lower() for m in _PERSON.finditer(s.text) for w in re.findall(r"[A-Za-z]+", m.group(1))}
    n: Counter[str] = Counter()
    for s in sents:
        found = set()
        for m in _NAME.finditer(s.text):
            words = [w for w in m.group(0).split() if len(w) > 2 and w.lower() not in common and w.lower() not in people
                     and w.lower() not in _GENERIC and w.lower() not in _NO_SUBJECT and w.lower() not in _NOT_NAMES and not re.match(r"(?i)(?:fy|q[1-4]|h[12]|inr|rs)\d*", w)]  # fmt: skip
            if words:
                found.add(" ".join(words))
        n.update(found)
    return {k: c for k, c in n.items() if c >= 2}


def dropped_topics(calls: list[dict[str, Any]]) -> list[str]:
    """``calls``: newest first, each with ``kind``, ``n`` and ``rates``. Topics stressed for years and then dropped."""
    calls = [c for c in calls if c["n"] >= ENOUGH and c["kind"] == calls[0]["kind"]]
    recent, earlier = calls[:RECENT], calls[RECENT:]
    if len(recent) < RECENT or len(earlier) < MIN_EARLIER:
        return []
    out = []
    for topic in recent[0]["rates"]:
        usual = median(c["rates"].get(topic, 0.0) for c in earlier)
        new = [c["rates"].get(topic, 0.0) for c in recent]
        if topic != "products" and usual >= STRESSED and sum(new) / len(new) < GONE * usual and max(new) < usual / 2:
            out.append(topic)
    return out


def dropped_subjects(calls: list[dict[str, Any]], limit: int = 4) -> list[str]:
    """Names that were a theme of at least OFTEN earlier calls and occur in none of the recent ones."""
    calls = [c for c in calls if c["n"] >= ENOUGH]
    recent, earlier = calls[:RECENT], calls[RECENT:]
    if len(recent) < RECENT or len(earlier) < MIN_EARLIER:
        return []
    count: Counter[str] = Counter()
    for c in earlier:
        count.update(k for k, n in c["subjects"].items() if n >= NAMED)
    heard = set().union(*(c["words"] for c in recent))
    gone = [(k, n) for k, n in count.items() if n >= OFTEN and not any(_seen(w, heard) for w in k.split())]
    out: list[str] = []
    for k, _ in sorted(gone, key=lambda kv: (-kv[1], -len(kv[0]), kv[0])):
        if not any(k in o or o in k for o in out):
            out.append(k)
    return out[:limit]


def _seen(word: str, heard: set[str]) -> bool:
    w = word.lower()
    return any(p in heard or p.rstrip("s") in heard for p in (w, *w.split("-")))
