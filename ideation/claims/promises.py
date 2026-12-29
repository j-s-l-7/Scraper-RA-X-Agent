# ruff: noqa: E501, SIM905
"""Dated promises that are not figures ("the Dahej line will be commissioned by Q3"), and what later filings say of them.

Two steps. ``read_promises`` and ``read_events`` reduce one document to sentences that promise or report a milestone,
each with the words that identify what it is about; both are cached per document. ``follow`` then compares documents of
one company. It says "delivered" or "delayed" only on a later verbatim sentence about the same thing; silence is
reported as silence and is never called a broken promise.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import date

from ideation.claims import when as W
from ideation.claims.pages import flat

COMMISSION, COMPLETE, LAUNCH, DEAL, DEBT, ORDER = "commissioning", "completion", "launch", "corporate action", "debt", "order"


@dataclass(frozen=True, slots=True)
class Thing:
    """What a sentence is about: names (lower case), quantities ("15000 ton"), other nouns, and part numbers."""

    names: tuple[str, ...] = ()
    amounts: tuple[str, ...] = ()
    nouns: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()
    """'phase 2', 'unit 1': two sentences with different ones are about different things."""


@dataclass(frozen=True, slots=True)
class Promise:
    topic: str
    text: str
    page: int
    speaker: str
    due: str
    first: date
    last: date
    thing: Thing
    label: str
    """The object in the speaker's own words."""


@dataclass(frozen=True, slots=True)
class Event:
    topic: str
    kind: str
    """'done' or 'late'."""
    text: str
    page: int
    speaker: str
    thing: Thing
    first: date | None = None
    last: date | None = None


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(rf"(?i){p}")


# ── what is promised ─────────────────────────────────────────────────────────────────────────────────────────
_ASSET = (
    r"(?:plants?|lines?|facilit(?:y|ies)|units?|projects?|expansions?|capacit(?:y|ies)|refiner(?:y|ies)|mines?|terminals?|pipelines?|smelters?|"
    r"mills?|kilns?|furnaces?|warehouses?|hospitals?|hotels?|resorts?|campus(?:es)?|data cent(?:er|re)s?|debottlenecking|blocks?|towers?|airports?|"
    r"factor(?:y|ies)|substations?|parks?|corridors?|metros?|roads?|highways?|bridges?|tunnels?|cracker|grinding|greenfield|brownfield|modernisation|modernization)"
)
_FUT = (
    r"(?:will|shall|should|'ll|going to|expect(?:s|ed|ing)?|plan(?:s|ned|ning)?|target(?:s|ed|ing)?|aim(?:s|ed|ing)?|scheduled|slated|likely|set to|"
    r"intend(?:s|ing)?|on (?:track|schedule|course)|anticipat(?:e|es|ed|ing)|envisag(?:e|es|ed|ing)|proposed|to be)"
)
_ACTS: dict[str, str] = {
    COMMISSION: r"(?:(?-i:commission(?:ed|ing))|(?-i:Commissioning)|(?<=\bto )(?-i:commission)(?= )|(?<=\bwill )(?-i:commission)(?= )|(?<=\bshould )(?-i:commission)(?= )|(?:start|commenc|begin|beginn)(?:e|ed|ing)?\s+(?:its\s+|the\s+|our\s+|full\s+|full-scale\s+)?(?:commercial\s+)?(?:production|operations?|manufacturing)|"
                r"(?:be(?:come)?|go|come|going|coming)\s+(?:fully\s+)?(?:operational|live|on[- ]?stream|functional)|operationali[sz](?:e|ed|ing)|(?:commencement|start) of (?:commercial )?(?:production|operations))",
    COMPLETE: r"(?:complet(?:e|ed|ing|ion))",
    LAUNCH: r"(?:launch(?:ed|ing)?|roll(?:ed|ing)?[- ]out)",
}  # fmt: skip
_DEAL = r"(?:demerger|de-merger|merger|amalgamation|listing|ipo|qip|rights issue|preferential issue|acquisition|divestment|stake sale|slump sale|scheme of arrangement)"
_CLOSE = r"(?:complet(?:e|ed|ing|ion)|conclud(?:e|ed|ing)|conclusion|clos(?:e|ed|ing|ure)|consummat(?:e|ed|ing|ion)|(?:become |be )?effective|(?:get |be )?listed)"
_GAP = r"(?:(?!\b(?:once|after|when|if|until|unless|which was|who|because|already|has been|have been|was|were|we have)\b)[^;:?]){0,90}?"
FORWARD = {
    **{k: _rx(rf"\b(?P<fut>{_FUT})\b{_GAP}\b(?P<act>{a})\b|\b(?P<act2>{a})\b(?:(?!\b(?:once|after|when|if|until)\b)[^;:?,]){{0,60}}?\b(?:is|are|will|should|remains?)\s+(?:be\s+|also\s+|now\s+)?(?P<fut2>expected|planned|scheduled|targeted|slated|likely|on (?:track|schedule)|happen|take place|start|begin|be)\b") for k, a in _ACTS.items()},
    DEAL: _rx(rf"\b(?P<fut>{_FUT})\b{_GAP}\b(?P<act>{_CLOSE})\b|\b(?P<act2>{_CLOSE})\b[^;:?,]{{0,60}}?\b(?:is|are|will)\s+(?P<fut2>expected|scheduled|likely|be|happen)\b"),
    DEBT: _rx(rf"\b(?P<fut>{_FUT}|be|become|becoming)\b{_GAP}\b(?P<act>debt[- ]free|zero[- ](?:net[- ])?debt|net[- ]debt[- ](?:zero|free)|net cash (?:positive|company))\b(?P<act2>)(?P<fut2>)"),
}  # fmt: skip
_DEAL_RX = _rx(rf"\b{_DEAL}\b")
_ASSET_RX = _rx(rf"\b{_ASSET}\b")

# ── what disqualifies a promise ──────────────────────────────────────────────────────────────────────────────
_HEDGE = _rx(
    r"\b(?:not|no|never|cannot|may|might|could|would|hope|hopefully|maybe|perhaps|probably|possibl[ey]|if|unless|provided|assuming|subject to|depend(?:s|ing)|"
    r"was|were|had|originally|earlier|previously|delayed|ideally|try|trying|wish)\b|n't\b|\?"
)
_OTHERS = _rx(
    r"\b(?:they|he|she|you (?:will|can|should|have)|you'll|government|govt|customers?|clients?|competitors?|competition|industry|regulators?|ministry|nhai|railways|vendors?|suppliers?|developers?|"
    r"discoms?|state)\b"
)
_TRIAL = _rx(r"\b(?:trials?|pilot|mechanical(?:ly)?|ramp(?:ed|ing)?[- ]?up|stabili[sz]\w+|clinical|stud(?:y|ies)|audit|validation|qualification|testing|commissioning activit\w+|quarter[- ]on[- ]quarter)\b")
_AFTER = _rx(r"\b(?:once|after|when|until|till|since|post|following|as soon as|before|nearing)\b[^,;]{0,60}$|\bwith (?:the )?$")
_SAID_BY = _rx(r"\?\s*$|\byou (?:said|mentioned|have said|had said|guided|indicated|told)\b")

# ── the thing ────────────────────────────────────────────────────────────────────────────────────────────────
_UNIT = (
    r"(?P<u>mtpa|mmtpa|mmscmd|ktpa|kta|cbm|cubic met(?:er|re)s?|kilolit(?:er|re)s?|kl|mld|tpa|tpd|klpd|kld|mva|mwh|gwh|mwp|gwp|mw|gw|megawatts?|gigawatts?|million (?:metric )?ton(?:ne)?s?|metric ton(?:ne)?s?|mt|ton(?:ne)?s?|kilomet(?:er|re)s?|kms?|"
    r"beds?|keys?|rooms?|spindles?|looms?|million square f(?:ee|oo)t|square f(?:ee|oo)t|lakh lit(?:er|re)s?|kv|acres?)"
)
_AMOUNT = _rx(rf"(?<![\d.,])(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?:-\s*)?{_UNIT}\b")
_CANON = {"kta": "ktpa", "cubic meter": "cbm", "cubic metre": "cbm", "kilolitre": "cbm", "kiloliter": "cbm", "kl": "cbm", "megawatt": "mw", "gigawatt": "gw", "metric ton": "ton", "metric tonne": "ton", "tonne": "ton", "mt": "ton", "tpa": "ton", "kilometer": "km", "kilometre": "km",
          "million metric tonne": "mtpa", "million tonne": "mtpa", "million ton": "mtpa", "mmtpa": "mtpa", "million metric ton": "mtpa", "mwp": "mw", "gwp": "gw"}  # fmt: skip
_PARTS = _rx(r"\b(?P<w>phase|unit|line|train|stage|plant|kiln|package|block|tower|tranche)s?[\s-]*(?:no\.?\s*)?(?P<n>\d{1,2}|i{1,3}|iv|v|vi|one|two|three|four)\b|\b(?P<n2>first|second|third|fourth|1st|2nd|3rd|4th)\s+(?P<w2>phase|unit|line|train|stage|plant|kiln|package|block|tower|tranche)\b")
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "one": "1", "two": "2", "three": "3", "four": "4",
          "first": "1", "second": "2", "third": "3", "fourth": "4", "1st": "1", "2nd": "2", "3rd": "3", "4th": "4"}  # fmt: skip
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'&]*(?:-[A-Za-z0-9]+)*")
_NOT_NAMES = frozenset(
    "q1 q2 q3 q4 h1 h2 fy cy inr rs usd eur cr crore crores january february march april may june july august september october november december jan feb mar apr jun jul aug sep "
    "sept oct nov dec ebitda ebit pat pbt capex opex roce roe india indian company limited ltd group i we the a our and so but sir madam mr ms md ceo cfo coo mw gw mt mtpa ktpa tpa tpd mva kv km "
    "kms mmscmd mmtpa klpd ev api apis lng cng png r&d it ai cod ppa ppas epc ipo qip nclt sebi rbi bse nse esg ok yes no phase unit line train stage plant kiln package block tower tranche "
    "wto b2b b2c oem oems gst gdp yoy qoq usa us uk eu europe asia middle east africa north south west central".split()
)
_GENERIC = frozenset(
    "the and for with from that this these those which will shall should expect expected expecting plan planned planning target targeted targeting aim aiming also our have has been being would new "
    "next year years month months quarter quarters half end financial fiscal calendar first second third fourth last current ongoing coming early late mid by commercial production operation operations operational "
    "commission commissioned commissioning complete completed completing completion launch launched launching start started starting commence commenced commencing commencement track schedule likely going "
    "about around approximately total another additional balance remaining rest all both some more most now currently already further such other same very well work works progress under process time timeline "
    "crore crores lakh million billion percent capex capital expenditure investment company business think see believe continue remain within over during into before after while where what when well "
    "project projects plant plants facility facilities unit units line lines capacity capacities expansion phase stage product products market markets range set get getting done fully full entire "
    "today then there here they their its you your are was were can could may might one two three four five six seven eight nine ten per annum revenue growth sales margin margins just only much many "
    "existing large big small major key good great strong happy pleased successfully successful recently begin beginning go live stream functional take place happen january february march april june july august "
    "september october november december announced mentioned said says know mean right sir really look looking forward date various several certain particular different respective important key main core possible "
    "construction installation work under these those related associated further upcoming proposed planned particular own part parts side area areas number numbers term terms total addition additional incremental "
    "comprehensive exclusive entire whole complete balance remaining final last sort kind type types level levels first few couple coming customer customers order orders contract contracts process site sites location locations "
    "state time lot lots basis again metric cubic meter metre annual captive manufacturing along especially having taking touch upon inform majority running approximate licensed excluding including sometime both "
    "foot than overall able bring brought give given using used under through between around advanced progressing ahead right ready".split()
)  # fmt: skip


def _stem(w: str) -> str:
    w = w.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _amount(m: re.Match[str]) -> str:
    unit = re.sub(r"\s+", " ", m.group("u").lower())
    unit = unit if unit in ("kms",) else unit.rstrip("s") if not unit.endswith("ss") else unit
    unit = {"kms": "km"}.get(unit, unit)
    n = float(m.group("n").replace(",", "").rstrip("."))
    unit = _CANON.get(unit, unit)
    if unit == "gw":
        unit, n = "mw", n * 1000
    return f"{n:g} {unit}"


_KIND = _rx(rf"((?:[a-z][\w-]*\s+){{1,4}})(?={_ASSET}\b)|\b(?:launch(?:ed|ing)?|roll(?:ed|ing)?[- ]out|introduc\w+)\s+((?:[\w-]+\s*){{1,7}})|((?:[\w-]+\s+){{1,4}})(?:products?|solutions?|platforms?|brands?|models?|variants?|programs?|programmes?)\b")


def thing_of(s: str, common: frozenset[str] | set[str]) -> Thing:
    """``common``: words the document also writes in lower case, so that a capital at a sentence start is no name.
    ``nouns`` are the words that say which kind of plant or product it is ("caustic soda" in "caustic soda line")."""
    kind = {_stem(x) for m in _KIND.finditer(s) for w in _WORD.findall(m.group(1) or m.group(2) or m.group(3)) for x in (w, *w.split("-"))}
    names, nouns = [], []
    for m in _WORD.finditer(s):
        w = m.group(0)
        low = _stem(w)
        if low in _NOT_NAMES or w.lower() in _NOT_NAMES or low in _GENERIC or w.lower() in _GENERIC or re.search(r"(?i)^inr|^rs", w) or re.fullmatch(r"(?i)(?:q[1-4]|fy|cy|h[12])\d*'?\d*", w):
            continue
        if any(c.isupper() for c in w) and w.lower() not in common and low not in common and len(w) > 2 and "'" not in low:
            names += [x for x in low.split("-") if len(x) > 2 and x not in _NOT_NAMES and x not in common] or [low]
        elif len(low) > 3 and low in kind:
            nouns.append(low)
    parts = [f"{(m.group('w') or m.group('w2')).lower()} {_ROMAN.get((m.group('n') or m.group('n2')).lower(), (m.group('n') or m.group('n2')).lower())}" for m in _PARTS.finditer(s)]
    uniq = lambda x: tuple(dict.fromkeys(x))  # noqa: E731
    return Thing(uniq(names), uniq(_amount(m) for m in _AMOUNT.finditer(s)), uniq(nouns), uniq(parts))


# ── clauses ──────────────────────────────────────────────────────────────────────────────────────────────────
_CUT = _rx(
    r"\s*;\s*|\s+-\s+|,?\s+(?:but|while|whereas|because|so that|which means|and then|as well as we|along with)\s+|,\s+(?:and\s+)?(?:so|we|which|where|with|this|that|it|the|our|post|after|once|thereby|leading|resulting|enabling|taking)\b|"
    r",?\s+and\s+(?=(?:we|it|this|that|the|our|i|post|with)\b)"
)


def clause(s: str, at: int, to: int) -> tuple[int, int]:
    """The stretch of the sentence around ``at``..``to`` between the nearest breaks."""
    left, right = 0, len(s)
    for m in _CUT.finditer(s):
        if m.end() <= at:
            left = m.end()
        elif m.start() >= to:
            right = m.start()
            break
    return left, right


def _topic(s: str, topic: str) -> str | None:
    if topic == COMPLETE and not _ASSET_RX.search(s):
        return None
    if topic == DEAL and not _DEAL_RX.search(s):
        return None
    return topic


def common_words(texts: Iterable[str]) -> frozenset[str]:
    return frozenset(w for t in texts for w in re.findall(r"(?<![A-Za-z'&-])[a-z][a-z0-9'-]+", t))


def read_promises(sents: list, said: date, common: frozenset[str] | None = None) -> list[Promise]:
    """Promises of a dated milestone among one call's management sentences (``topics.Sentence``)."""
    common = common_words(s.text for s in sents) if common is None else common
    out: list[Promise] = []
    for sent in sents:
        s = flat(sent.text)
        if not 40 <= len(s) <= 420:
            continue
        for topic, rx in FORWARD.items():
            p = _promise(s, sent, topic, rx, said, common)
            if p:
                out.append(p)
                break
    return out


def _act(m: re.Match[str]) -> tuple[int, int]:
    return m.span("act") if m.group("act") else m.span("act2")


def _due(dates: list[W.When], act: re.Match[str]) -> W.When | None:
    """The one date of a clause; of several, the first after the milestone's own word."""
    if len(dates) > 1:
        at, to = _act(act)
        dates = [w for w in dates if w.start >= at and w.start - to < 60][:1]
    return dates[0] if dates else None


def _promise(s: str, sent, topic: str, rx: re.Pattern[str], said: date, common: frozenset[str]) -> Promise | None:
    m = rx.search(s)
    if m is None or _topic(s, topic) is None:
        return None
    a, b = clause(s, m.start(), m.end())
    part = s[a:b]
    if _HEDGE.search(part.replace("May ", "")) or _OTHERS.search(s[a : m.end()]) or _TRIAL.search(s) or _AFTER.search(s[a : _act(m)[0]]) or _SAID_BY.search(s):
        return None
    due = _due([w for w in W.find(s, said) if a <= w.start < b], m)
    if due is None:
        return None
    if due.last < said or due.last.year > said.year + 8:
        return None
    if _topic(part, topic) is None:
        return None
    thing = thing_of(s[a : due.start] + " " + s[due.end : b], common)
    if not (thing.names or thing.amounts or thing.nouns) and topic != DEBT:
        return None
    return Promise(topic, s, sent.page, sent.speaker, due.label, due.first, due.last, thing, part)


# ── what later filings report ────────────────────────────────────────────────────────────────────────────────
_ADV = r"(?:(?:now|also|already|successfully|recently|just|since|fully|finally|got|been|then|even|formally|officially|in fact)\s+){0,3}"
_DID = {
    COMMISSION: r"commissioned|completed\s+(?:[\w-]+\s+){0,5}?commissioning|(?:started|commenced|begun|began)\s+(?:its\s+|the\s+|our\s+|full\s+|full-scale\s+)?(?:commercial\s+)?(?:production|operations?|manufacturing|supplies)|operationali[sz]ed|gone live|went live|come on[- ]?stream|came on[- ]?stream|inaugurated",
    COMPLETE: r"completed?",
    LAUNCH: r"launched|rolled out",
    DEAL: r"completed|concluded|closed|consummated|become effective|became effective|listed",
    DEBT: r"(?:become|became|turned|achieved|are|is|remain)\s+(?:a\s+|now\s+)?(?:net\s+)?(?:long[- ]term\s+)?(?:debt[- ]free|zero[- ]debt|net cash)",
}  # fmt: skip
DONE = {
    k: _rx(
        rf"\b(?:(?:has|have|had|was|were|is|are|got|stands?)\s+{_ADV}|(?:we|company|we've|we have)\s+{_ADV}|successfully\s+)(?P<act>{a})\b"
        + (r"|\b(?:is|are)\s+(?:now\s+|already\s+|fully\s+)+(?P<act2>operational|live|on[- ]?stream|functional)\b" if k == COMMISSION else r"|(?P<act2>\b\B)")
    )
    for k, a in _DID.items() if k != DEBT
} | {DEBT: _rx(rf"\b(?P<act>{_DID[DEBT]})\b(?P<act2>)")}  # fmt: skip
_NOT_DONE = _rx(
    rf"\b(?:not|no|never|yet to|{_FUT}|would|could|may|might|must|if|once|after|when|until|till|unless|whenever|as soon as|before|since|assuming|suppose|to be|being|about to|by the time|wish|want|goal|plan to|"
    r"nearly|almost|substantially|largely|mostly|majority|partial(?:ly)?|partly|most of|part of|some of|half of|few of|out of|remaining|balance|rest|trial|pilot|mechanical(?:ly)?|"
    r"\d+(?:\.\d+)?\s*(?:%|percent|per cent)|physical progress|foundation|civil|engineering|design|stud(?:y|ies)|clinical|due diligence|board|approval|"
    r"customers?|competitors?|industry|government|they|he|she)\b|n't\b|\?"
)
_LATE = _rx(
    r"\b(?:delay(?:ed|s)?|postponed|pushed (?:out|back|to|by)|deferred|slipp(?:ed|age)|behind schedule|spill(?:ed|ing|s)?[- ]?over|spilled|taking (?:\w+ )?longer|taken (?:\w+ )?longer|rescheduled|(?:revised|new) (?:timeline|date|completion|schedule))\b"
)
_NOT_LATE = _rx(r"\b(?:no|not|without|avoid|any|if|despite|never|minimi[sz]e|should|might|may|could|would|monsoon|customers?|clients?|payments?|receivables?|orders?|dispatch\w*|tariff)\b|n't\b|\?")
_MILESTONE = _rx(rf"\b(?:{_ACTS[COMMISSION]}|{_ACTS[COMPLETE]}|{_ACTS[LAUNCH]}|{_ASSET}|{_DEAL})\b")


def read_events(sents: list, said: date, common: frozenset[str] | None = None) -> list[Event]:
    """Sentences that say a milestone was reached, or is late."""
    common = common_words(s.text for s in sents) if common is None else common
    out: list[Event] = []
    for sent in sents:
        s = flat(sent.text)
        if 25 <= len(s) <= 420:
            out += _event(s, sent, said, common)
    return out


def _whole_clause(s: str, m: re.Match[str]) -> tuple[int, int]:
    """The clause of a match; "..., which was commissioned in June" belongs to what stands before it."""
    a, b = clause(s, m.start(), m.end())
    if a and re.search(r"(?i)\b(?:which|that|and|it|this)\W*$", s[:m.start()]) and m.start() - a < 8:
        a, _ = clause(s, max(0, a - 12), max(0, a - 12))
    return a, b


def _event(s: str, sent, said: date, common: frozenset[str]) -> list[Event]:
    for topic, rx in DONE.items():
        for m in rx.finditer(s):
            a, b = _whole_clause(s, m)
            if _topic(s[a:b], topic) is None or _NOT_DONE.search(s[a : m.end()]) or _TRIAL.search(s[a:b]):
                continue
            if _FUTURE_AFTER.search(s[m.end() : b]):
                continue
            thing = thing_of(s[a:b], common)
            if not (thing.names or thing.amounts or thing.nouns) and topic != DEBT:
                continue
            dates = [w for w in W.find(s, said) if a <= w.start < b]
            one = dates[0] if len(dates) == 1 else None
            return [Event(topic, "done", s, sent.page, sent.speaker, thing, one and one.first, one and one.last)]
    if (m := _LATE.search(s)) is not None:
        a, b = clause(s, m.start(), m.end())
        if not _NOT_LATE.search(s[a:b]) and _MILESTONE.search(s[a:b]):
            thing = thing_of(s[a:b], common)
            if thing.names or thing.amounts:
                return [Event("", "late", s, sent.page, sent.speaker, thing)]
    return []


_FUTURE_AFTER = _rx(r"^\W*(?:(?:its|the|our|a|an)\s+)?(?:first|full|one|two|\d+)\s+(?:\w+\s+){0,2}(?:quarter|year|month)|\b(?:nearly|almost|partial\w*|substantially|will|expected|scheduled|remaining|balance|rest|under (?:construction|progress))\b")


def vocabulary(sents: list) -> dict[str, int]:
    """Sentences per word stem: how distinctive a word is at this company, and whether a thing is mentioned at all."""
    n: Counter[str] = Counter()
    for sent in sents:
        words = {_stem(p) for w in _WORD.findall(sent.text) for p in (w, *w.split("-")) if len(p) > 2}
        n.update(w for w in words if w not in _GENERIC and w not in _NOT_NAMES)
        n.update({_amount(m) for m in _AMOUNT.finditer(sent.text)})
    return dict(n)


# ── following one promise through later filings ─────────────────────────────────────────────────────────────
DELIVERED, LATE, UNTIMED, DELAYED, NOT_DUE = "delivered", "delivered late", "delivered, date not stated", "delayed", "not due"
SILENT, MENTIONED, NO_CALL, UNCLEAR = "no later mention", "mentioned, result not stated", "no later filing read", "not checkable"
RARE, KNOWN = 0.015, 0.08
"""Share of management's sentences above which a word does not single a project out: ordinary words, and names."""
SLACK = 31
"""Days a new date must lie beyond the old one before it counts as a delay."""
SOON = 125
"""A report this many days after the due date is from the first call that could carry it."""
ENOUGH = 30
"""Management sentences a call must have before its silence about something means anything."""
_DONE = (DELIVERED, LATE, UNTIMED)


@dataclass
class Source:
    """One document of the company's history, reduced."""

    said: date
    period: str
    doc_type: str
    n: int = 0
    promises: list[Promise] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    words: dict[str, int] = field(default_factory=dict)
    ref: object = None


@dataclass
class Trail:
    """One promise and what followed."""

    promise: Promise
    source: Source
    status: str = SILENT
    revised: list[tuple[Source, Promise]] = field(default_factory=list)
    """Later restatements, oldest first."""
    proof: tuple[Source, Event | Promise] | None = None
    reason: str = ""
    unsure: bool = False


class Rarity:
    """How telling each word is at this company."""

    def __init__(self, sources: list[Source]) -> None:
        self.words: Counter[str] = Counter()
        for x in sources:
            self.words.update(x.words)
        self.total = max(1, sum(x.n for x in sources if x.words))
        self.at: dict[str, set[str]] = {}
        for x in sources:
            for t in (*(p.thing for p in x.promises), *(e.thing for e in x.events)):
                for name in t.names:
                    self.at.setdefault(name, set()).update(t.nouns)

    def share(self, w: str) -> float:
        return self.words[w] / self.total

    def names(self, t: Thing) -> set[str]:
        return {w for w in t.names if self.share(w) <= KNOWN}

    def nouns(self, t: Thing) -> set[str]:
        return {w for w in t.nouns if self.share(w) <= KNOWN}

    def busy(self, name: str) -> bool:
        """Several kinds of plant or product are spoken of under this name, so the name alone does not say which."""
        return len(self.at.get(name, ())) > 1


def _parts(t: Thing) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p in t.parts:
        kind, _, n = p.partition(" ")
        out.setdefault(kind, set()).add(n)
    return out


def _clash(a: Thing, b: Thing) -> bool:
    """Different phases, or different quantities in the same unit."""
    pa, pb = _parts(a), _parts(b)
    if bool(pa) != bool(pb) or any(pa[k].isdisjoint(pb[k]) for k in pa.keys() & pb.keys()) or (pa and not pa.keys() & pb.keys()):
        return True
    ua, ub = ({x.split(" ", 1)[1]: x for x in t.amounts} for t in (a, b))
    return any(ua[u] not in b.amounts and ub[u] not in a.amounts for u in ua.keys() & ub.keys())


def same_thing(a: Thing, b: Thing, rarity: Rarity) -> bool:
    """Whether two sentences are about one project or product. Doubt counts as no."""
    if _clash(a, b):
        return False
    na, nb, ka, kb = rarity.names(a), rarity.names(b), rarity.nouns(a), rarity.nouns(b)
    names = na & (nb | kb) | nb & ka
    nouns = ka & kb
    amounts = set(a.amounts) & set(b.amounts)
    if na and nb and len(na & nb) * 2 <= min(len(na), len(nb)):
        return False  # different places or brands, or lists that share only one
    if len(na) > 1 and nb and len(na & nb) * 2 <= len(na):
        return False
    if amounts and (names or nouns):
        return True
    if ka and kb and not nouns:
        return False  # the same site, another product
    if names:
        return bool(nouns) or not all(rarity.busy(w) for w in names)
    return len(nouns) >= 2 and any(rarity.share(w) <= RARE for w in nouns)


_PROVES = {COMMISSION: (COMMISSION,), COMPLETE: (COMPLETE, COMMISSION), LAUNCH: (LAUNCH,), DEAL: (DEAL,), DEBT: (DEBT,)}


def _reports(p: Promise, e: Event, rarity: Rarity) -> bool:
    if p.topic == DEBT:
        return e.topic == DEBT
    if e.kind == "done" and e.topic not in _PROVES[p.topic]:
        return False
    return same_thing(p.thing, e.thing, rarity)


_HEADLINE = _rx(
    r"\b(?:(?P<c>commissioning|commissions|commissioned|(?:commencement|start) of (?:\w+ ){0,2}(?:production|operations?)|(?:commences|commenced|starts|started) (?:\w+ ){0,2}(?:production|operations?)|inaugurat\w+)|"
    r"(?P<l>launch of|launches|launched)|(?P<d>completion of (?:\w+ ){0,3}(?:acquisition|merger|demerger|divestment|amalgamation)|completes (?:\w+ ){0,3}(?:acquisition|merger|demerger)))\b"
)
_NOT_NEWS = _rx(r"\b(?:propos\w+|expected|will|to be|delay\w*|update|shut ?down|cessation|clarification|newspaper|trial|postpone\w*|partial\w*|agreement|approv\w+|to commence|to commission|to launch|qip|issue|offer|bidding)\b")


def headline(title: str, day: date) -> Event | None:
    """An exchange announcement whose headline says that something started, was launched or was closed."""
    title = re.sub(r"(?i)^\s*(?:announcement|compliances?|disclosure)\s+under\s+reg[^-]*-\s*", "", flat(title))
    m = _HEADLINE.search(title)
    if m is None or _NOT_NEWS.search(title):
        return None
    words = tuple(dict.fromkeys(x for w in _WORD.findall(title) for x in (_stem(w), *(_stem(p) for p in w.split("-"))) if len(x) > 2 and x not in _GENERIC and x not in _NOT_NAMES))
    if not words:
        return None
    topic = COMMISSION if m.group("c") else LAUNCH if m.group("l") else DEAL
    return Event(topic, "done", title, 0, "", Thing((), tuple(_amount(x) for x in _AMOUNT.finditer(title)), words, thing_of(title, frozenset()).parts))


def follow(sources: Iterable[Source], as_of: date) -> list[Trail]:
    """Every distinct promise, oldest first, with its latest known state on ``as_of``."""
    sources = sorted((x for x in sources if x.said <= as_of), key=lambda x: (x.said, x.doc_type))
    rarity = Rarity(sources)
    trails: list[Trail] = []
    for i, src in enumerate(sources):
        fresh: list[Trail] = []
        for p in src.promises:
            twin = next((t for t in fresh if t.promise.topic == p.topic and same_thing(t.promise.thing, p.thing, rarity)), None)
            if twin is not None:  # said twice on one call; two dates for what reads as one thing settle nothing
                twin.unsure |= p.first > twin.promise.last or twin.promise.first > p.last
                continue
            fresh.append(Trail(p, src))
        for t in fresh:
            old = next((o for o in reversed(trails) if o.promise.topic == t.promise.topic and o.status not in _DONE and same_thing(o.promise.thing, t.promise.thing, rarity)), None)
            if old is None:
                t.unsure |= any(e.kind == "done" and _reports(t.promise, e, rarity) for x in sources[: i + 1] for e in x.events)
                trails.append(t)
                continue
            old.unsure |= t.unsure
            old.revised.append((src, t.promise))
            if not old.unsure and (t.promise.first - old.promise.last).days > SLACK:
                old.status, old.proof = DELAYED, (src, t.promise)
        for e in src.events:
            for t in trails:
                if t.source.said >= src.said or t.unsure or t.status in _DONE or not _reports(t.promise, e, rarity):
                    continue
                if e.kind == "late":
                    if t.status != DELAYED:
                        t.status, t.proof = DELAYED, (src, e)
                elif e.last is None or (e.last >= t.source.said and (e.first is None or e.first <= src.said)):
                    late = t.status == DELAYED or (e.first is not None and (e.first - t.promise.last).days > SLACK)
                    dated = (e.first is not None and e.first <= t.promise.last) or (src.said - t.promise.last).days <= SOON
                    t.status, t.proof = (LATE if late else DELIVERED if dated else UNTIMED), (src, e)
    for t in trails:
        _settle(t, sources, rarity, as_of)
    return trails


def _settle(t: Trail, sources: list[Source], rarity: Rarity, as_of: date) -> None:
    if t.status != SILENT:
        return
    due = max([t.promise.last, *(p.last for _, p in t.revised)])
    if t.unsure:
        t.status, t.reason = UNCLEAR, "the calls give two dates, or an earlier completion, for what reads as the same thing"
    elif due >= as_of:
        t.status = NOT_DUE
    else:
        later = [x for x in sources if x.said > due and x.n >= ENOUGH]
        keys = rarity.names(t.promise.thing) | rarity.nouns(t.promise.thing) | set(t.promise.thing.amounts)
        if not later:
            t.status = NO_CALL
        elif any(w in x.words for x in later for w in keys):
            t.status = MENTIONED


# ── to and from the cache ────────────────────────────────────────────────────────────────────────────────────
def pack(x: Promise | Event) -> dict:
    return {**asdict(x), "first": x.first and x.first.isoformat(), "last": x.last and x.last.isoformat()}


def _thing(raw: dict) -> Thing:
    return Thing(**{k: tuple(v) for k, v in raw.items()})


def unpack(kind: type, raw: dict) -> Promise | Event:
    days = {k: raw[k] and date.fromisoformat(raw[k]) for k in ("first", "last")}
    return kind(**{**raw, **days, "thing": _thing(raw["thing"])})
