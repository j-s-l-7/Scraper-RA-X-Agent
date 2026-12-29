"""Pages to passages of about 1,800 characters, cut on paragraph, line or sentence borders.

A passage never crosses a page, and its text is a slice of that page's text, so a citation ``page n`` is always true.
Pages without text or with garbled extraction are skipped; the page numbers of the others are kept.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

VERSION = "1"
"""Change it whenever the output changes: indexes built by another version are rebuilt."""
TARGET = 1800
MIN_PAGE_CHARS = 30

_WORD = re.compile(r"[A-Za-z]{3,}")
_VOWEL = re.compile(r"[aeiouyAEIOUY]")
_BAD = re.compile("[\ufffd\ue000-\uf8ff]|\\(cid:\\d+\\)")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?\s+(?=[A-Z0-9\"'(\u2022])")
_SYMBOLS = re.compile(r"[\W_]+")
_AMOUNT = re.compile(r"\d[,.]\d|%")
_FIVE_DIGITS = re.compile(r"(?:\d\D*){5}")
_NUMBERING = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*|[IVX]{1,5}|[A-Z])[.)]\s+")
_SMALL = frozenset("a an and as at by for from in of on or the to with our its".split())  # noqa: SIM905


@dataclass(frozen=True, slots=True)
class Chunk:
    page_from: int
    page_to: int
    heading: str
    text: str


def is_garbled(page: str) -> bool:
    """True for empty pages and for text a PDF font mapping has turned into noise. Number tables are not garbled."""
    solid = "".join(page.split())
    if len(solid) < MIN_PAGE_CHARS:
        return True
    if sum(map(len, _BAD.findall(solid))) > 0.05 * len(solid):
        return True
    if len(_SYMBOLS.sub("", solid)) < 0.45 * len(solid):
        return True
    words = _WORD.findall(page)
    if len(words) >= 40 and sum(not _VOWEL.search(w) for w in words) > 0.4 * len(words):
        return True
    tokens = page.split()  # "R e v e n u e": letters spaced apart
    return len(tokens) >= 80 and sum(len(t) == 1 and t.isalpha() for t in tokens) > 0.5 * len(tokens)


def is_heading(line: str) -> bool:
    """A short title-like line. Missing one costs little; a sentence or a table row must not pass."""
    s = line.strip()
    if not 4 <= len(s) <= 80 or s[-1] in ".,;-" or _AMOUNT.search(s):  # most lines stop here: keep it cheap
        return False
    title = _NUMBERING.sub("", s).rstrip(":")
    if not title or not title[0].isupper() or _FIVE_DIGITS.search(title):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'&\-]*", title)
    if not words or len(words) > 10 or all(len(w) < 3 for w in words):
        return False
    if title.isupper():
        return len(title) >= 8
    big = [w for w in words if w.lower() not in _SMALL]
    return len(words) >= 2 and all(w[0].isupper() for w in big)


def _cut(text: str, start: int, target: int) -> int:
    """End of the passage that starts at ``start``: the latest good border in its second half, else a space."""
    limit = start + target
    if len(text) <= limit + target // 4:  # no tiny tail
        return len(text)
    floor = start + target // 2
    paragraph = text.rfind("\n\n", floor, limit)
    if paragraph >= 0:
        return paragraph + 2
    ends = [m.end() for m in _SENTENCE_END.finditer(text, floor, limit)]
    if ends:
        return ends[-1]
    for border in ("\n", " "):
        at = text.rfind(border, floor, limit)
        if at >= 0:
            return at + 1
    return limit


def chunk_pages(pages: Iterable[tuple[int, str]], target: int = TARGET) -> list[Chunk]:
    """``pages`` are ``(page number, text)`` in order. The heading is the last one at or above the passage's start."""
    out: list[Chunk] = []
    heading = ""
    for number, page in pages:
        if is_garbled(page):
            continue
        found, pos = [], 0
        for line in page.split("\n"):
            if is_heading(line):
                found.append((pos, " ".join(line.split()).rstrip(" :")))
            pos += len(line) + 1
        start = 0
        while start < len(page):
            end = _cut(page, start, target)
            body = page[start:end].strip()
            if body:
                lead = [h for at, h in found if at <= start + 200 and at < end]  # a title at the top counts
                out.append(Chunk(number, number, lead[-1] if lead else heading, body))
                inside = [h for at, h in found if start <= at < end]
                heading = inside[-1] if inside else heading
            start = end
    return out
