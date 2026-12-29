"""Numbered pages, the one quote check, and sentence splitting.

Quotes are only worth something if a reader can open the PDF at the cited page and find the words, so every quote,
rule-based or from a language model, is located by :func:`find_quote`. Pages are ``(pdf page number, text)``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

Pages = list[tuple[int, str]]

_PUNCT = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‐": "-", "‑": "-", "−": "-", "\u00ad": None}
)
_LINE_HYPHEN = re.compile(r"(?<=[A-Za-z])-[ \t]*\n\s*(?=[A-Za-z])")
_WORD_HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=[A-Za-z])")
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_PUNCT)
    t = _WORD_HYPHEN.sub("", _LINE_HYPHEN.sub("-", t))
    return _WS.sub(" ", t).strip()


def flat(text: str) -> str:
    """The display form of a piece of a page: line breaks and runs of spaces become one space."""
    text = unicodedata.normalize("NFKC", text.replace("\u00ad", ""))  # ligatures: the word "financial" as one glyph
    return _WS.sub(" ", _LINE_HYPHEN.sub("-", text)).strip()


class PageIndex:
    """Normalised pages, built once per document so that many quotes can be checked cheaply."""

    def __init__(self, pages: Pages) -> None:
        self.pages = pages
        self._norm: dict[int, str] = {}

    def _page(self, i: int) -> str:
        """Normalised on first use: an annual report has hundreds of pages and a handful of quotes."""
        if i not in self._norm:
            self._norm[i] = _norm(self.pages[i][1])
        return self._norm[i]

    def find(self, text: str, hint: int | None = None) -> int | None:
        """``hint`` is the page the text was taken from; it wins when the words also occur earlier."""
        needle = _norm(text)
        if not needle:
            return None
        order = range(len(self.pages))
        if hint is not None:
            order = sorted(order, key=lambda i: self.pages[i][0] != hint)
        for i in order:
            number, hay = self.pages[i][0], self._page(i)
            at = hay.find(needle)
            while at >= 0:
                end = at + len(needle)
                # a match that starts or ends inside a word is not the quoted words
                if not (at and hay[at - 1].isalnum() and needle[0].isalnum()) and not (
                    end < len(hay) and hay[end].isalnum() and needle[-1].isalnum()
                ):
                    return number
                at = hay.find(needle, at + 1)
        return None


def find_quote(pages: Pages | PageIndex, text: str) -> int | None:
    """PDF page number on which ``text`` occurs, after whitespace and hyphenation normalisation; None if it does not."""
    return (pages if isinstance(pages, PageIndex) else PageIndex(pages)).find(text)


# ── headers and footers ──────────────────────────────────────────────────────────────────────────────────────
_DIGITS = re.compile(r"\d+")
_PAGE_NO = re.compile(r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d{1,3}(?:\s*\|\s*p\s*a\s*g\s*e)?)\s*$", re.IGNORECASE)
_EDGE = 7


def _key(line: str) -> str:
    return _DIGITS.sub("#", _WS.sub(" ", line).strip().lower())


def body_lines(pages: Pages) -> list[tuple[int, list[str]]]:
    """Lines of each page without running headers, footers and page numbers (they would end up inside sentences)."""
    split = [(n, [ln for ln in t.split("\n") if ln.strip()]) for n, t in pages]
    seen: Counter[str] = Counter()
    for _, lines in split:
        seen.update({_key(ln) for ln in (*lines[:_EDGE], *lines[-_EDGE:]) if not ln.rstrip().endswith(":")})
    need = max(3, int(len(pages) * 0.4))
    running = {k for k, c in seen.items() if c >= need}
    out = []
    for n, lines in split:
        kept = [
            ln
            for i, ln in enumerate(lines)
            if not ((i < _EDGE or i >= len(lines) - _EDGE) and (_key(ln) in running or _PAGE_NO.match(ln)))
        ]
        out.append((n, kept))
    return out


# ── sentences ────────────────────────────────────────────────────────────────────────────────────────────────
_ABBREV = re.compile(
    r"(?:\b(?:Mr|Ms|Mrs|Dr|Rs|No|Nos|vs|St|Ltd|Co|Inc|Pvt|approx|i\.e|e\.g|viz|Sh|Smt|Jr|Sr)|\b[A-Z])\.$"
)
_BOUND = re.compile(r"(?<=[.!?])[\"”']?\s+(?=[\"“'(]?[A-Z0-9₹])")


def sentences(text: str) -> list[str]:
    """Sentences of already flattened text; 'Mr. X', 'Rs. 5' and initials do not end one."""
    out: list[str] = []
    for part in _BOUND.split(text):
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return [s for s in out if s]


def is_whole(sentence: str) -> bool:
    """Starts like a sentence and ends like one (a fragment at a page edge does not)."""
    return bool(sentence) and (sentence[0].isupper() or sentence[0].isdigit()) and sentence.rstrip("\"”'")[-1:] in ".!?"
