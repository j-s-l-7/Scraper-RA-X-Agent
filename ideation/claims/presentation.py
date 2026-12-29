"""Bullet points with a figure from an investor presentation. Tables and chart labels are left out."""

from __future__ import annotations

import re

from ideation.claims.pages import Pages, body_lines, flat, sentences
from ideation.claims.topics import FIGURE

MAX_TOTAL, PER_TOPIC = 10, 2
_TOPICS = {
    "order_book": r"order book|order inflows?|order intake|backlog|\bl1\b|\btcv\b|orders? in hand",
    "capacity": r"capacity|capex|mtpa|\bmw\b|\bgw\b|greenfield|brownfield|commission(?:ed|ing)",
    "segment_mix": r"revenue mix|segment|contribut\w+|share of (?:revenue|sales)|of (?:total )?(?:revenue|sales|aum)",
    "network": r"stores|outlets|branches|dealers|distributors|touch ?points|beds|keys|rooms",
    "guidance": r"guidance|outlook|target(?:s|ing)?|aim(?:s|ing)?|by fy ?'?\d\d",
    "debt_cash": r"net debt|debt[- ]free|net cash|cash flow",
    "market": r"market share|market leader|largest|launch(?:ed|es)?",
}
TOPICS = {k: re.compile(rf"(?i)(?:{v})") for k, v in _TOPICS.items()}
_BULLET = re.compile(r"^\s*(?:[•▪●◦➢➤►■□◆✓✔❖*·\uf000-\uf8ff]|[-–]\s|\d{1,2}[.)]\s|o\s)\s*")
_NUMBER = re.compile(r"\d[\d,.]*")
_DISCLAIM = re.compile(r"(?i)forward[- ]looking|disclaimer|this presentation|safe harbou?r|no representation")
_NOT_OURS = re.compile(
    r"\b(?:GDP|Government|Govt|Hon.ble|[Ss]cheme|[Nn]ational|India (?:is|aims|has)|[Gg]lobal (?:market|industry))\b"
)
_VERB = re.compile(
    r"(?i)\b(?:is|are|was|were|has|have|had|will|to|by|with|from|of|at|in|on|for|and|grew|added|stands?|expected|"
    r"commissioned|launched|increased|reached)\b"
)


def bullets(lines: list[str]) -> list[str]:
    """Lines joined into bullet points: a line that starts in lower case continues the one before."""
    out: list[str] = []
    open_ = False
    for raw in lines:
        marked = bool(_BULLET.match(raw))
        line = _BULLET.sub("", raw).strip()
        if not line:
            open_ = False
            continue
        if open_ and not marked and (line[0].islower() or out[-1].endswith("-")):
            out[-1] = f"{out[-1]}\n{line}"
        else:
            out.append(line)
        open_ = not line.endswith(".")
    return out


def is_statement(s: str) -> bool:
    """A readable claim with a figure, not a row of a table or a set of chart labels."""
    if not (35 <= len(s) <= 250) or _DISCLAIM.search(s) or _NOT_OURS.search(s) or not FIGURE.search(s):
        return False
    words = s.split()
    letters = sum(c.isalpha() for c in s)
    return (
        len(words) >= 6
        and s[0].isalpha()
        and s[0].isupper()
        and len(_NUMBER.findall(s)) <= 6
        and letters / len(s) >= 0.55
        and len(_VERB.findall(s)) >= 1
        and not re.search(r"\b(?:FY ?'?\d\d\s+){2,}|(?:\d[\d,.]*%?\s+){3,}", s)
    )


def highlights(pages: Pages) -> list[tuple[str, str, int]]:
    """(topic, text, page): the text is verbatim apart from line breaks."""
    ranked: list[tuple[float, int, str, str, int]] = []
    seen: set[str] = set()
    for i, (n, lines) in enumerate(body_lines(pages)):
        parts = [s for block in bullets(lines) for s in sentences(flat(block))]
        for j, s in enumerate(parts):
            if s.lower() in seen or not is_statement(s):
                continue
            seen.add(s.lower())
            for topic, rx in TOPICS.items():
                hits = rx.findall(s)
                if hits:
                    value = len(hits) + 0.5 * len(FIGURE.findall(s)) + (0.5 if s.endswith(".") else 0.0)
                    ranked.append((value, i * 1000 + j, topic, s, n))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    used: set[str] = set()
    count: dict[str, int] = {}
    out = []
    for _, _, topic, s, n in ranked:
        if s not in used and count.get(topic, 0) < PER_TOPIC and len(out) < MAX_TOTAL:
            used.add(s)
            count[topic] = count.get(topic, 0) + 1
            out.append((topic, s, n))
    return out
