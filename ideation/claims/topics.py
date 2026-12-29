# ruff: noqa: E501
"""The few sentences of management's own words worth keeping for each topic.

A sentence is kept when it names the topic, says something checkable (a figure or what will happen) and reads on its
own. Scores only order candidates of one document; they are not a measure of anything.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from ideation.claims.pages import flat, is_whole
from ideation.claims.speakers import MANAGEMENT, Turn

GENERAL, LENDER, INSURER = "general", "lender", "insurer"
MIN_CHARS, MAX_CHARS = 40, 350
PER_TOPIC = 2
MIN_SCORE = 5.0


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?i)\b(?:{pattern})\b")


_SHARED = {
    "guidance": _rx(r"guidance|guiding|guided|outlook|going forward|we (?:are )?(?:expect|target|aim)(?:s|ing)?"),
    "competition": _rx(r"competition|competitors?|competitive intensity|market share|new entrants?"),
    "regulation": _rx(
        r"regulator(?:y)?|regulations?|regulated|rbi|sebi|irdai|trai|cerc|anti-dumping|pli scheme|government policy|"
        r"gst rate|price control|nppa|usfda|warning letter"
    ),
    "products": _rx(r"launch(?:es|ed|ing)?|new products?|new platform|new brands?|product pipeline"),
    "acquisitions": _rx(r"acquisitions?|acquir(?:e|ed|ing)|merger|demerger|joint venture|stake in"),
    "management_change": _rx(
        r"appoint(?:ed|ment)|stepp(?:ed|ing) down|joined us as|new (?:ceo|cfo|chairman|managing director)|succession|resign(?:ed|ation)"
    ),
    "risks": _rx(
        r"headwinds?|risks?|challeng(?:e|es|ing)|slowdown|disruptions?|uncertaint(?:y|ies)|under pressure|delays?"
    ),
}
_GENERAL = {
    "demand": _rx(r"demand|volume growth|sales volumes?|volumes|offtake|footfalls?|occupancy|customer additions"),
    "pricing": _rx(r"prices?|pricing|realisations?|realizations?|price (?:hikes?|increases?|cuts?)|arpu|asps?"),
    "margins": _rx(r"margins?|raw material|input costs?|cost (?:reduction|savings?|pressures?)|operating leverage|gross margin"),
    "capex": _rx(r"capex|capital expenditure|capacit(?:y|ies)|greenfield|brownfield|new plant|commission(?:ed|ing)"),
    "order_book": _rx(r"order book|orders? in ?hand|order inflows?|order intake|backlog|pipeline of orders|bid pipeline|deal pipeline|tcv|order pipeline"),
    "debt_cash": _rx(r"net debt|gross debt|long[- ]term debt|debt[- ]free|debt|borrowings|cash flows?|cash balance|net cash|deleverag\w+|interest costs?"),
    "working_capital": _rx(r"working capital|receivables?|inventory days|debtor days|payable days"),
    "exports": _rx(r"exports?|export market|tariffs?|customs duty|import duty|free trade agreement|fta|us market|geopolitic\w+"),
}  # fmt: skip
_LENDER = {
    "loan_growth": _rx(r"loan growth|loan book|advances|aum|disbursements?|credit growth"),
    "deposits": _rx(r"deposits?|casa|liability franchise"),
    "nim": _rx(r"nims?|net interest margins?|spreads?|cost of (?:funds|borrowing|deposits)|yields?"),
    "asset_quality": _rx(
        r"asset quality|gnpa|nnpa|npas?|slippages?|stage[- ](?:2|3|two|three)|collection efficiency|delinquenc\w+"
    ),
    "credit_cost": _rx(r"credit costs?|provision(?:s|ing)?|provision coverage"),
}
_INSURER = {
    "premium_growth": _rx(r"premiums?|gdpi|gwp|ape|new business growth"),
    "combined_ratio": _rx(r"combined ratio|loss ratio|claims ratio|expense ratio|solvency"),
    "new_business_margin": _rx(r"vnb|value of new business|embedded value"),
}
TOPICS: dict[str, dict[str, re.Pattern[str]]] = {
    GENERAL: {**_GENERAL, **_SHARED},
    LENDER: {**_LENDER, **_SHARED},
    INSURER: {**_INSURER, **_SHARED},
}

_RESULT_WORD = _rx(
    r"revenues?|top ?line|growth|grow|margins?|ebitda|profit\w*|sales|volumes?|demand|capex|debt|order\w*|aum|loan\w*|premium\w*|credit cost"
)
_INSURER_MARK = _rx(r"combined ratio|gross direct premium|gdpi|vnb|solvency ratio")
_LENDER_MARK = _rx(r"net interest margins?|nims?|gnpa|gross npas?|stage[- ]3|casa")


def sector_kind(text: str, label: str = "") -> str:
    """'lender', 'insurer' or 'general', from the industry label if it says so, else from the words of the call."""
    low = label.lower()
    if "insur" in low:
        return INSURER
    if re.search(r"\bbank|nbfc|housing finance|microfinance", low):
        return LENDER
    if len(_INSURER_MARK.findall(text)) >= 6:
        return INSURER
    return LENDER if len(_LENDER_MARK.findall(text)) >= 8 else GENERAL


FORWARD = _rx(
    r"expect(?:s|ed|ing)?|will|shall|plan(?:s|ned|ning)?|target(?:s|ing)?|aim(?:s|ing)?|going to|guidance|guiding|outlook|"
    r"confident|anticipat\w+|likely|intend\w*|should be able|on track|looking (?:at|to|forward)|going forward"
)
FIGURE = re.compile(
    r"(?i)\d[\d,.]*\s*(?:%|percent|per cent|crores?|cr\b|lakhs?|million|billion|bps|basis points|mw|gw|mtpa|tonnes?|x\b)"
    r"|(?:inr|rs\.?|₹|usd|\$)\s*\d"
)
_REJECT = re.compile(
    r"(?i)thank(?:s| you)|good (?:morning|afternoon|evening|day)|welcome|forward[- ]looking|safe harbou?r|your question|"
    r"the question|next question|\bslide\b|presentation (?:has been|is) (?:uploaded|available)|earnings (?:conference )?call|"
    r"risks and uncertainties|actual results|hand (?:it |the call )?over|over to you|opening remarks|press release|"
    r"ladies and gentlemen|take (?:your |the )?questions|can you hear|sorry|you(?:'re| are) right|as i (?:said|mentioned)|"
    r"like i (?:said|mentioned)|as mentioned|answer(?:ed|ing)? (?:this|that)|\?"
)
_WEAK_START = re.compile(r"(?i)^(?:and|so|but|yes|yeah|no|okay|ok|sure|see|also|now|well|sir|correct|right|look)\b")
_POINTS_BACK = re.compile(
    r"(?i)^(?:(?:and|so|but|also),?\s+)?(?:this|that|it|these|those|they|he|she|which|similarly|there|one was|out of that|"
    r"balance|another|other thing|second(?:ly)?|third(?:ly)?)\b|^[^,]{0,25},\s+(?:this|that|it)\b"
)
_LEANS = re.compile(
    r"(?i)^(?:(?:and|so|but),?\s+)?(?:because|again|having said|generally|then|therefore|hence|thus|if (?:this|these|that))\b|\b(?:these|those) (?:\d+ )?(?:parameters|things|numbers|factors|challenging)\b"
)
_MACRO = re.compile(
    r"(?i)\b(?:gdp|inflation|imf|world bank|indian economy|global (?:economy|growth|headwinds)|monsoon forecast)\b"
)
_FILLER = re.compile(
    r"(?i)\b(?:i think|you know|kind of|sort of|i mean|let's say|if you see|you see|if you ask me|hold me to)\b"
)
_STUTTER = re.compile(r"(?i)\b(\w+)[,\s]+\1\b")


@dataclass(frozen=True, slots=True)
class Sentence:
    text: str
    page: int
    speaker: str
    qa: bool


def management_sentences(turns: Iterable[Turn]) -> list[Sentence]:
    """Every whole sentence management spoke, in order."""
    return [
        Sentence(s, t.page, t.speaker, t.qa)
        for t in turns
        if t.role == MANAGEMENT
        for s in t.whole_sentences()
        if is_whole(s)
    ]


def readable(s: str) -> bool:
    """Right length, whole, not ceremony, not a piece of a table."""
    if not (MIN_CHARS <= len(s) <= MAX_CHARS) or not is_whole(s) or _REJECT.search(s):
        return False
    words = s.split()
    return len(words) >= 8 and sum(c.isdigit() for c in s) / len(s) < 0.18


def score(s: str, hits: int, qa: bool) -> float:
    total = 3.0 + min(hits - 1, 2)
    total += 2.0 * bool(FORWARD.search(s)) + 2.0 * bool(FIGURE.search(s)) + (0.0 if qa else 1.0)
    total -= 1.5 * bool(_WEAK_START.search(s)) + 3.0 * bool(_POINTS_BACK.search(s))
    total -= 1.0 * len(_FILLER.findall(s)) + 2.0 * bool(_STUTTER.search(s))
    total -= 0.5 * max(len(s) - 260, 0) / 45
    total -= 3.0 * bool(_LEANS.search(s)) + 3.0 * bool(_MACRO.search(s))
    return total


def pick(sents: list[Sentence], kind: str = GENERAL, per_topic: int = PER_TOPIC) -> list[tuple[str, Sentence]]:
    """(topic, sentence): at most ``per_topic`` each, no sentence under two topics. Deterministic."""
    ranked: list[tuple[float, int, str, Sentence]] = []
    for i, sent in enumerate(sents):
        text = flat(sent.text)
        if not readable(text):
            continue
        for topic, rx in TOPICS[kind].items():
            found = rx.findall(text)
            if topic == "guidance" and not (FIGURE.search(text) or _RESULT_WORD.search(text)):
                continue  # "we expect" alone also announces the agenda or hopes about someone else
            if found and (value := score(text, len(found), sent.qa)) >= MIN_SCORE:
                # the topic whose words come first is what the sentence is about
                value += 1.0 - rx.search(text).start() / len(text)
                ranked.append((value, i, topic, sent))
    ranked.sort(key=lambda r: (-r[0], r[1], r[2]))
    used: set[str] = set()
    count: dict[str, int] = {}
    out: list[tuple[float, str, Sentence]] = []
    for value, _, topic, sent in ranked:
        if sent.text in used or count.get(topic, 0) >= per_topic:
            continue
        used.add(sent.text)
        count[topic] = count.get(topic, 0) + 1
        out.append((value, topic, sent))
    order = list(TOPICS[kind])
    out.sort(key=lambda r: (order.index(r[1]), -r[0]))
    return [(topic, sent) for _, topic, sent in out]


def mention_rates(sents: list[Sentence], kind: str = GENERAL) -> dict[str, float]:
    """Sentences naming each topic, per 100 management sentences (for what appeared or disappeared)."""
    if not sents:
        return {}
    return {t: 100.0 * sum(1 for s in sents if rx.search(s.text)) / len(sents) for t, rx in TOPICS[kind].items()}
