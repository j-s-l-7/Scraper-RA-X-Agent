# ruff: noqa: E501
"""The latest annual report: what the auditor concluded, where the notes are, and what management says ahead.

Nothing defaults to clean: the opinion is 'unmodified' only when the auditor's own true-and-fair sentence is found.
Only pages that pass a cheap word test are examined, because reports run to hundreds of pages.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ideation.claims.pages import Pages, flat, is_whole, sentences
from ideation.claims.topics import FIGURE, FORWARD, MAX_CHARS, readable
from ideation.text import annual as ar

UNMODIFIED, QUALIFIED, ADVERSE, DISCLAIMER = "unmodified", "qualified", "adverse", "disclaimer of opinion"
_SEVERITY = [UNMODIFIED, QUALIFIED, ADVERSE, DISCLAIMER]
QUOTE_MAX = 900
"""The statutory opinion sentence is long; it is quoted whole."""
REPORT_PAGES = 7

_ANNEXURE = re.compile(r"(?im)^\s*annexure[^\n]{0,40}(?:auditor|referred to)")
_HEAD = {
    ADVERSE: re.compile(r"(?im)^\s*(?:\d+\.\s*)?(?:basis for )?adverse opinion\s*:?\s*$"),
    DISCLAIMER: re.compile(r"(?im)^\s*(?:\d+\.\s*)?(?:basis for )?disclaimer of (?:an )?opinion\s*:?\s*$"),
    QUALIFIED: re.compile(r"(?im)^\s*(?:\d+\.\s*)?(?:basis (?:for|of) )?qualified opinion\s*:?\s*$"),
}
_EOM = re.compile(r"(?im)^\s*(?:\d+\.\s*)?emphasis of (?:a )?matters?\b[^\n.]{0,60}$")
_GOING = re.compile(r"(?im)^\s*(?:\d+\.\s*)?material uncertainty (?:related|relating) to going concern")
_KAM_HEAD = re.compile(r"(?im)^\s*(?:\d+\.\s*)?key audit matters?\b")
_NO_KAM = re.compile(
    r"(?i)there are no(?: other)? key audit matters|no key audit matters? to (?:be )?(?:communicate|report)"
)
_KAM_END = re.compile(r"(?im)^\s*(?:other information|information other than|management.{0,3}s? (?:and board )?.{0,20}responsibilit|emphasis of matter|other matters?\s*$)")  # fmt: skip
_KAM_SUBJECTS = {
    "revenue": r"revenue",
    "expected credit loss": r"expected credit loss|loan loss|advances|non[- ]performing|impairment of loans",
    "impairment": r"impairment|carrying (?:value|amount)",
    "inventory": r"inventor(?:y|ies)",
    "receivables": r"receivables",
    "litigation": r"litigations?|contingent liabilit",
    "tax": r"tax(?:ation|es)?",
    "IT systems": r"information technology|it systems|it controls",
    "business combination": r"business combination|acquisition|amalgamation|demerger",
    "capital assets": r"property, plant|capital work|capitali[sz]ation|intangible",
    "investments": r"valuation of investments|investments in subsidiar",
    "provisions": r"provisions? (?:for|of)",
    "related parties": r"related part",
    "insurance liabilities": r"actuarial|claims? (?:reserve|liabilit)",
}
_KAM_RX = {k: re.compile(rf"(?i)\b(?:{v})") for k, v in _KAM_SUBJECTS.items()}

_STRATEGY = re.compile(r"(?i)\b(?:strategy|strategic|we (?:aim|plan|intend|will|are focus)|our (?:focus|priority|priorities|roadmap)|the company (?:aims|plans|intends|will|is focus))")  # fmt: skip
_RISK = re.compile(r"(?i)\b(?:risks?|headwinds?|challenges?|threats?)\b")
_OURS = re.compile(r"(?i)\b(?:we|our|the company)\b")
_BOILER = re.compile(r"(?i)\b(?:csr|esg|brsr|sustainab\w+|environment\w*|employees?|culture|values|children|communit\w+|cyber\w*|information security|education|forward[- ]looking|actual results|risk management (?:committee|policy|framework|process)|board of directors|companies act|regulations?, 2015|cautionary|audit committee|internal (?:financial )?controls?)\b")  # fmt: skip


def _window(pages: Pages, at: int) -> str:
    """The text of one auditor's report: from its first page to its annexure."""
    text = "\n".join(t for _, t in pages[at : at + REPORT_PAGES])
    end = _ANNEXURE.search(text, 150)
    return text[: end.start()] if end else text


def report_starts(pages: Pages, lows: list[str]) -> list[int]:
    """Positions of the pages where a statutory auditor's report on financial statements begins."""
    out: list[int] = []
    for i, low in enumerate(lows):
        if "audited" not in low or "members" not in low:
            continue
        one = flat(low)
        if (
            re.search(r"to\s*,?\s*(?:the )?members\b", one)
            and re.search(r"(?:we have|were engaged to) audit(?:ed)? the", one)
            and not re.search(r"we have audited the internal (?:financial )?control", one)
            and (not out or i - out[-1] > 2)
        ):
            out.append(i)
    return out[:4]


_OTHER = re.compile(r"(?i)in respect of|joint venture|subsidiar|associate compan|\bstep[- ]down")
_THIS_JV = re.compile(r"(?i)\b(?:this|the|said) (?:joint venture|subsidiary|associate)\b")
_DUTIES = re.compile(r"(?i)\b(?:none|no|not|nor|if|shall|in case|in the event|any|consider\w*|recommend\w*|review\w*|etc|terms of reference|role of)\b|appointment,")


def own_going_concern(text: str) -> bool:
    """A going-concern paragraph about the company itself, not one repeated from a joint venture or subsidiary."""
    return any(not _OTHER.search(text[max(0, m.start() - 250) : m.start()]) and not _THIS_JV.search(text[m.end() : m.end() + 700]) for m in _GOING.finditer(text))  # fmt: skip


def _sentence_with(pages: Pages, at: int, pattern: str) -> tuple[str, int] | None:
    """(sentence, page) of the first sentence matching ``pattern`` within one report."""
    rx = re.compile(pattern, re.IGNORECASE)
    for n, text in pages[at : at + REPORT_PAGES]:
        for s in sentences(flat(text)):
            m = rx.search(s)
            if not m:
                continue
            start = max(s.rfind("In our opinion", 0, m.end()), s.rfind("We draw", 0, m.end()), 0)  # drop a heading
            s = s[start:]
            if 40 <= len(s) <= QUOTE_MAX and s.rstrip("\"”'")[-1:] == ".":
                return s, n
    return None


def opinion(pages: Pages, lows: list[str]) -> dict[str, Any]:
    """Opinion type, emphasis of matter, going concern and key audit matters across the reports found."""
    starts = report_starts(pages, lows)
    out: dict[str, Any] = {"reports": len(starts), "opinion": None, "eom": None, "going_concern": None,
                           "kam": None, "kam_titles": [], "quote": None, "eom_quote": None, "gc_quote": None}  # fmt: skip
    if not starts:
        return out
    worst, eom, going = None, False, False
    for at in starts:
        text = _window(pages, at)
        kind = next((k for k in (DISCLAIMER, ADVERSE, QUALIFIED) if _HEAD[k].search(text)), None)
        quote = None
        if kind:
            quote = _sentence_with(
                pages, at, r"except for|do not give a true and fair|we do not express|in our opinion"
            )
        else:
            found = _sentence_with(pages, at, r"in our opinion.*give[s]? a true and fair view")
            if found and not re.search(r"(?i)except for|do(?:es)? not give", found[0]):
                kind, quote = UNMODIFIED, found
        if kind and (worst is None or _SEVERITY.index(kind) > _SEVERITY.index(worst)):
            worst, out["quote"] = kind, quote
        if _EOM.search(text):
            eom, out["eom_quote"] = True, out["eom_quote"] or _sentence_with(pages, at, r"we draw (?:your )?attention")
        if own_going_concern(text):
            going = True
            out["gc_quote"] = out["gc_quote"] or _sentence_with(pages, at, r"going concern.*(?:doubt|uncertaint)|uncertaint\w+.*going concern")  # fmt: skip
    out.update(opinion=worst, eom=eom, going_concern=going)
    out["kam"], out["kam_titles"] = key_audit_matters(_window(pages, starts[0]))
    return out


def key_audit_matters(report: str) -> tuple[int | None, list[str]]:
    """(count, heading lines) of the matters whose subject is recognised; (None, []) when none can be told."""
    head = _KAM_HEAD.search(report)
    if not head:
        return None, []
    end = _KAM_END.search(report, head.end() + 200)
    body = report[head.end() : end.start() if end else head.end() + 20_000]
    if _NO_KAM.search(flat(body[:1500])):
        return 0, []
    titles: dict[str, str] = {}
    for line in body.split("\n"):
        line = line.strip()
        clean_line = re.sub(r"^(?:[(\[]?\w{1,2}[.)\]]\s*|[•▪●]\s*)", "", line)
        if not (8 <= len(clean_line) <= 90) or not clean_line[0].isupper() or clean_line.endswith((".", ",", ";")):
            continue
        if re.search(
            r"(?i)key audit|auditor|our audit|addressed|response|procedure|refer|note \d|^we |^the |^\w+ed\b|^(?:read|test|assess|evaluat|obtain|perform)",
            clean_line,
        ):
            continue
        if re.search(r"(?i)\b(?:is|are|was|were|has|have)\b|\b(?:of|on|and|the|to|for|in|a)$", clean_line):
            continue
        if clean_line.count("“") != clean_line.count("”"):
            continue  # half of a wrapped sentence
        for subject, rx in _KAM_RX.items():
            if subject not in titles and rx.search(clean_line):
                titles[subject] = clean_line
                break
    return (len(titles) or None), list(titles.values())


def notes(pages: Pages, lows: list[str]) -> dict[str, list[int]]:
    """Pages that carry a numbered note heading for related parties or contingent liabilities."""
    out: dict[str, list[int]] = {}
    for key, word, rx in (("related_party", "related part", ar.RPT_NOTE), ("contingent", "contingent liabilit", ar.CL_NOTE)):  # fmt: skip
        out[key] = [n for (n, _), low in zip(pages, lows, strict=True) if word in low and rx.search(low)][:4]
    return out


def auditor_resignation(pages: Pages, lows: list[str], year: int | None = None) -> tuple[str, int] | None:
    """A sentence saying a statutory auditor resigned or left a casual vacancy. Rotation at term end is not this."""
    for (n, text), low in zip(pages, lows, strict=True):
        if "auditor" not in low or "resign" not in low:
            continue
        for s in sentences(flat(text)):
            sl = s.lower()
            if (
                "statutory auditor" in sl
                and re.search(r"resign(?:ed|ation)\b", sl)
                and not (year and any(int(y) < year - 1 for y in re.findall(r"\b20\d\d\b", s)))  # history
                and not _DUTIES.search(s)
                and not re.search(r"\bmay\b", s)  # "may resign", not the month of May
                and 40 <= len(s) <= MAX_CHARS + 150
                and is_whole(s)
            ):
                return s, n
    return None


def management_view(pages: Pages, lows: list[str], per_topic: int = 3) -> list[tuple[str, str, int]]:
    """(topic, sentence, page) on strategy and risks from the Management Discussion and Analysis."""
    low = "\n".join(lows)
    span = ar.mda_span(low)
    if not span:
        return []
    ranked: list[tuple[float, int, str, str, int]] = []
    offset = 0
    for i, ((n, text), one) in enumerate(zip(pages, lows, strict=True)):
        start, offset = offset, offset + len(one) + 1
        if offset <= span[0] or start >= span[1]:
            continue
        for j, s in enumerate(sentences(flat(text))):
            if not readable(s) or _BOILER.search(s) or not _OURS.search(s):
                continue
            for topic, rx in (("strategy", _STRATEGY), ("risks", _RISK)):
                hits = rx.findall(s)
                if hits:
                    value = len(hits) + 2.0 * bool(FORWARD.search(s)) + bool(FIGURE.search(s)) - len(s) / 700
                    ranked.append((value, i * 1000 + j, topic, s, n))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    used: set[str] = set()
    count: dict[str, int] = {}
    out = []
    for _, _, topic, s, n in ranked:
        if s not in used and count.get(topic, 0) < per_topic:
            used.add(s)
            count[topic] = count.get(topic, 0) + 1
            out.append((topic, s, n))
    return out


def read_report(pages: Pages, year: int | None = None) -> dict[str, Any]:
    pages = [(n, unicodedata.normalize("NFKC", t)) for n, t in pages]
    lows = [t.lower() for _, t in pages]
    return {
        **opinion(pages, lows),
        "notes": notes(pages, lows),
        "resigned": auditor_resignation(pages, lows, year),
        "view": management_view(pages, lows),
    }
