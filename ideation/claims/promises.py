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
from dataclasses import asdict, dataclass, field, replace
from datetime import date

from ideation.claims import when as W
from ideation.claims.pages import flat

COMMISSION, COMPLETE, DEBT = "commissioning", "completion", "debt"
"""The kinds of promise that are read. Product launches and corporate actions were tried and left out: 11 of 15 launches
were right on companies the rules had not seen, and there were too few corporate actions to tell."""


@dataclass(frozen=True, slots=True)
class Thing:
    """What a sentence is about: names (lower case), quantities ("15000 ton"), other nouns, and part numbers."""

    names: tuple[str, ...] = ()
    amounts: tuple[str, ...] = ()
    nouns: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()
    """'phase 2', 'unit 1': two sentences with different ones are about different things."""
    words: tuple[str, ...] = ()
    """Every other telling word of the clause; it can support a match, never cause one."""
    core: tuple[str, ...] = ()
    """What was built or launched, in a report: the words next to its verb. In a promise: all telling words."""
    portion: bool = False
    """Only a stretch or the remainder of it."""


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
}  # fmt: skip
_DEAL = r"(?:demerger|de-merger|merger|amalgamation|listing|ipo|qip|rights issue|preferential issue|acquisition|divestment|stake sale|slump sale|scheme of arrangement)"
_GAP = r"(?:(?!\b(?:once|after|when|if|until|unless|which was|who|because|already|has been|have been|was|were|we have)\b)[^;:?]){0,90}?"
FORWARD = {
    **{k: _rx(rf"\b(?P<fut>{_FUT})\b{_GAP}\b(?P<act>{a})\b|\b(?P<act2>{a})\b(?:(?!\b(?:once|after|when|if|until)\b)[^;:?,]){{0,60}}?\b(?:is|are|will|should|remains?)\s+(?:be\s+|also\s+|now\s+)?(?P<fut2>expected|planned|scheduled|targeted|slated|likely|on (?:track|schedule)|happen|take place|start|begin|be)\b") for k, a in _ACTS.items()},
    DEBT: _rx(rf"\b(?P<fut>{_FUT}|become|becoming)\b(?:(?!\b(?:keep|remain|continue|stay|maintain|once|after|when|if|until|already)\w*\b)[^;:?]){{0,60}}?\b(?P<act>debt[- ]free|zero[- ](?:net[- ])?debt|net[- ]debt[- ](?:zero|free)|net cash (?:positive|company))\b(?P<act2>)(?P<fut2>)"),
}  # fmt: skip
_ASSET_RX = _rx(rf"\b{_ASSET}\b")

# ── what disqualifies a promise ──────────────────────────────────────────────────────────────────────────────
_HEDGE = _rx(
    r"\b(?:not|no|never|cannot|may|might|could|would|hope|hopefully|maybe|perhaps|probably|possibl[ey]|if|unless|provided|assuming|subject to|depend(?:s|ing)|"
    r"was|were|had|originally|earlier|previously|delayed|ideally|try|trying|wish)\b|n't\b|\?"
)
_OTHERS = _rx(
    r"\b(?:they|he|she|you (?:will|can|should|have)|you'll|government|govt|customers?|clients?|competitors?|competition|industry|regulators?|ministry|nhai|railways|vendors?|suppliers?|developers?|"
    r"discoms?|state|tenders?|bids?|regulations?|guidelines?|polic(?:y|ies)|npci|rbi|sebi|trai|globally|worldwide|regime|officers|dfc|freight corridor|industry's|country|nation(?:al)?|installed capacity)\b"
)
_TRIAL = _rx(r"\b(?:trials?|pilot|mechanical(?:ly)?|ramp(?:ed|ing)?[- ]?up|stabili[sz]\w+|clinical|stud(?:y|ies)|audit|validation|qualification|testing|commissioning activit\w+|quarter[- ]on[- ]quarter)\b")
_AFTER = _rx(r"\b(?:once|after|when|until|till|since|post|following|as soon as|before|nearing)\b[^,;]{0,60}$|\bwith (?:the )?$|\b(?:years?|months?|quarters?) of $")
_CONDITION = _rx(r"^\W*(?:(?:so|and|but),?\s+)?(?:if|unless|assuming|provided|subject to|depending)\b")
_COUNTED = _rx(r"\b\d+[\w\s,-]{0,40}?\b(?:stores|branches|outlets|restaurants|cent(?:er|re)s|showrooms|products|launches|sites|cities|towns)\b")
"""So many outlets or products: "launched" would not say how many of them."""
_SAID_BY = _rx(r"\?\s*$|\b(?:asked me|interview|news|demand (?:is|will|to)|ambassador)\b|\byou (?:said|mentioned|have said|had said|guided|indicated|told)\b")

# ── the thing ────────────────────────────────────────────────────────────────────────────────────────────────
_UNIT = (
    r"(?P<u>mtpa|mmtpa|mmscmd|ktpa|kta|cbm|cubic met(?:er|re)s?|kilolit(?:er|re)s?|kl|mld|tpa|tpd|klpd|kld|mva|mwh|gwh|mwp|gwp|mw|gw|megawatts?|gigawatts?|million (?:metric )?ton(?:ne)?s?|metric ton(?:ne)?s?|mt|ton(?:ne)?s?|kilomet(?:er|re)s?|kms?|"
    r"beds?|keys?|rooms?|spindles?|looms?|million square f(?:ee|oo)t|square f(?:ee|oo)t|lakh lit(?:er|re)s?|kv|acres?)"
)
_AMOUNT = _rx(rf"(?<![\d.,])(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?:-\s*)?{_UNIT}\b")
_CANON = {"kta": "ktpa", "cubic meter": "cbm", "cubic metre": "cbm", "kilolitre": "cbm", "kiloliter": "cbm", "kl": "cbm", "megawatt": "mw", "gigawatt": "gw", "metric ton": "ton", "metric tonne": "ton", "tonne": "ton", "mt": "ton", "tpa": "ton", "kilometer": "km", "kilometre": "km",
          "million metric tonne": "mtpa", "million tonne": "mtpa", "million ton": "mtpa", "mmtpa": "mtpa", "million metric ton": "mtpa", "mwp": "mw", "gwp": "gw"}  # fmt: skip
_PARTS = _rx(r"\b(?P<w>phase|unit|line|train|stage|plant|kiln|package|block|tower|tranche)s?[\s-]*(?:no\.?\s*)?(?P<n>\d{1,2}|i{1,3}|iv|v|vi|one|two|three|four)\b|\b(?P<n2>first|second|third|fourth|1st|2nd|3rd|4th)\s+(?P<w2>phase|unit|line|train|stage|plant|kiln|package|block|tower|tranche)\b")
_PORTION = _rx(r"\b(?:portions?|sections?|stretch|remaining|remainder|balance|rest of|part of|partial\w*|some|first \d+|initial|one of|few)\b")
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "one": "1", "two": "2", "three": "3", "four": "4",
          "first": "1", "second": "2", "third": "3", "fourth": "4", "1st": "1", "2nd": "2", "3rd": "3", "4th": "4"}  # fmt: skip
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'&]*(?:-[A-Za-z0-9]+)*")
_NOT_NAMES = frozenset(
    "additionally furthermore moreover similarly meanwhile further currently overall importantly q1 q2 q3 q4 h1 h2 fy cy inr rs usd eur cr crore crores january february march april may june july august september october november december jan feb mar apr jun jul aug sep "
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
    "almost nearly four-five two-three three-four face faced facing slight slightly slippage satisfactory progressing smoothly happy glad share further upgrade upgradation expanded newly brand expect "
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


_QUOTING = re.compile(r"\b(?:[Aa]s\s+)?(?:Mr\.?\s+|Ms\.?\s+|Dr\.?\s+)?[A-Z][A-Za-z]+(?:\s+[A-Z][a-z]+)?(?:\s*(?:ji|sir|Ji|Sir))?\s+(?:said|mentioned|told|explained|says)\b|\b(?:Mr|Ms|Mrs|Dr|Shri)\.?\s+[A-Z][A-Za-z.]+(?:\s+[A-Z][A-Za-z]+)?|^(?:And\s+|So,?\s+)?[A-Z][a-z]+ing\b")
"""A colleague named as the source is not what the promise is about."""
_KIND = _rx(rf"((?:[a-z][\w-]*\s+){{1,4}})(?={_ASSET}\b)|\b(?:launch(?:ed|ing)?|roll(?:ed|ing)?[- ]out|introduc\w+)\s+((?:(?!(?:in|by|from|during|this|next|that|which|will|to|on|at|for|and)\b)[\w-]+\s*){{1,6}})|((?:[\w-]+\s+){{1,4}})(?:products?|solutions?|platforms?|brands?|models?|variants?|programs?|programmes?)\b")


def thing_of(s: str, common: frozenset[str] | set[str]) -> Thing:
    """``common``: words the document also writes in lower case, so that a capital at a sentence start is no name.
    ``nouns`` are the words that say which kind of plant or product it is ("caustic soda" in "caustic soda line")."""
    s = _QUOTING.sub(" ", s)
    kind = {_stem(x) for m in _KIND.finditer(s) for w in _WORD.findall(m.group(1) or m.group(2) or m.group(3)) for x in (w, *w.split("-"))}
    names, nouns, words = [], [], []
    for m in _WORD.finditer(s):
        w = m.group(0)
        low = _stem(w)
        if low in _NOT_NAMES or w.lower() in _NOT_NAMES or low in _GENERIC or w.lower() in _GENERIC or re.search(r"(?i)^inr|^rs", w) or re.fullmatch(r"(?i)(?:q[1-4]|fy|cy|h[12])\d*'?\d*", w):
            continue
        if any(c.isupper() for c in w) and w.lower() not in common and low not in common and len(w) > 2 and "'" not in low:
            names += [x for x in low.split("-") if len(x) > 2 and x not in _NOT_NAMES and x not in common] or [low]
        elif len(low) > 3 and not low.endswith("ly"):
            (nouns if low in kind and not low.endswith("ing") else words).append(low)
    parts = [f"{(m.group('w') or m.group('w2')).lower()} {_ROMAN.get((m.group('n') or m.group('n2')).lower(), (m.group('n') or m.group('n2')).lower())}" for m in _PARTS.finditer(s)]
    uniq = lambda x: tuple(dict.fromkeys(x))  # noqa: E731
    return Thing(uniq(names), uniq(_amount(m) for m in _AMOUNT.finditer(s)), uniq(nouns), uniq(parts), uniq(words), uniq((*names, *nouns, *words)), bool(_PORTION.search(s)))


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
            found = [p for m in rx.finditer(s) if (p := _promise(s, sent, topic, m, said, common))]
            if found:
                out += [x for p in found for x in _each(p, common)]
                break
    return out


_NAMED = rf"[A-Z][\w&]*(?:[- ][A-Z][\w&]*)*(?:\s+(?i:{_ASSET}))?"
_LIST = re.compile(rf"\b{_NAMED}(?:,\s*{_NAMED})*,?\s+(?:and|&)\s+(?:in\s+|the\s+)?{_NAMED}(?=\s*(?:$|[.,]|(?i:{_ASSET}|is|are|will|projects?|sites?|locations?|by|in|expected|scheduled|to)\b))")
_FOR_THEM = _rx(r"\b(?:support|supply|serve|cater|for|with|of|from|between)\b[\w\s]{0,20}$")
_BETWEEN = re.compile(r",\s*(?:and\s+)?|\s+(?:and|&)\s+")


def _each(p: Promise, common: frozenset[str]) -> list[Promise]:
    """"The Dahej and Vizag plants will be commissioned" makes two promises, each with its own fate."""
    if len(p.thing.names) < 2 or p.thing.amounts or p.thing.parts:
        return [p]
    m = _LIST.search(p.label)
    if m is None or _FOR_THEM.search(p.label[: m.start()]):
        return [p]
    items = [x for part in _BETWEEN.split(m.group(0)) if (x := thing_of(part, common).names)]
    if not 2 <= len(items) <= 6 or {w for x in items for w in x} != set(p.thing.names):
        return [p]
    return [replace(p, thing=replace(p.thing, names=x, core=tuple(w for w in p.thing.core if w not in p.thing.names or w in x))) for x in items]


def _act(m: re.Match[str]) -> tuple[int, int]:
    return m.span("act") if m.group("act") else m.span("act2")


_YEARLY = _rx(r"\b(?:every year|each year|annual(?:ly)?|per year|per annum|yearly)\b")
_THEN = _rx(r"\s+(?:and|with|while|which|but|including)\s+|[,;(]")


def _about(s: str, a: int, b: int, due: W.When, dates: list[W.When]) -> str:
    """The words a date belongs to: from the date before it, and after it only up to the next break."""
    a = max([a, *(w.end for w in dates if w.end <= due.start)])
    after = s[due.end : b]
    cut = _THEN.search(after)
    return f"{s[a : due.start]} {after[: cut.start()] if cut else after}"


def _due(dates: list[W.When], act: re.Match[str]) -> W.When | None:
    """The one date of a clause; of several, the first after the milestone's own word."""
    dates = [w for w in dates if not _YEARLY.search(act.string[max(0, w.start - 40) : w.start])]
    if len(dates) > 1:
        at, to = _act(act)
        dates = [w for w in dates if w.start >= at and w.start - to < 60][:1]
    return dates[0] if dates else None


def _promise(s: str, sent, topic: str, m: re.Match[str], said: date, common: frozenset[str]) -> Promise | None:
    if _topic(s, topic) is None:
        return None
    a, b = _whole_clause(s, m)
    part = s[a:b]
    if _CONDITION.search(s) or _HEDGE.search(part.replace("May ", "")) or _OTHERS.search(s[a : m.end()]) or _TRIAL.search(s) or _AFTER.search(s[a : _act(m)[0]]) or _SAID_BY.search(s) or _COUNTED.search(part):
        return None
    dates = [w for w in W.find(s, said) if a <= w.start < b]
    due = _due(dates, m)
    if due is None:
        return None
    if due.last < said or due.last.year > said.year + 8:
        return None
    if _topic(part, topic) is None:
        return None
    about = _about(s, a, b, due, dates)
    thing = thing_of(s if topic == DEBT else about, common)
    if not (thing.names or thing.amounts or len(thing.nouns) > 1) and topic != DEBT:
        return None
    return Promise(topic, s, sent.page, sent.speaker, due.label, due.first, due.last, thing, about)


# ── what later filings report ────────────────────────────────────────────────────────────────────────────────
_ADV = r"(?:(?:now|also|already|successfully|recently|just|since|fully|finally|got|been|then|even|formally|officially|in fact)\s+){0,3}"
_DID = {
    COMMISSION: r"commissioned|completed\s+(?:[\w-]+\s+){0,5}?commissioning|(?:started|commenced|begun|began)\s+(?:its\s+|the\s+|our\s+|full\s+|full-scale\s+)?(?:commercial\s+)?(?:production|operations?|manufacturing|supplies)|operationali[sz]ed|gone live|went live|come on[- ]?stream|came on[- ]?stream|inaugurated",
    COMPLETE: r"completed?",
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
_MILESTONE = _rx(rf"\b(?:{_ACTS[COMMISSION]}|{_ACTS[COMPLETE]}|launch(?:ed|ing)?|{_ASSET}|{_DEAL})\b")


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


_STARTED = _rx(r"\b(?:commission\w*|commercial (?:operations?|production)|cod|inaugurat\w+|operational)\b")


def _when_done(s: str, said: date, a: int, b: int) -> W.When | None:
    """The one date given for what was done, in its clause or in a later one that also speaks of the start. "This
    quarter" on a call is the quarter reported or the one in hand, so a date not wholly before the call is none."""
    found = W.find(s, said)
    dates = [w for w in found if a <= w.start < b]
    if not dates and len(found) == 1 and _STARTED.search(s[slice(*clause(s, found[0].start, found[0].end))]):
        dates = found
    if len(dates) != 1:
        return None
    w = dates[0]
    if w.first >= said and not re.search(r"\d\d|(?i:fy|year|this|current)", w.label):  # "in Q1", "in September": the last one
        w = replace(w, first=W.month_end(w.first.year - 1, w.first.month).replace(day=1), last=W.month_end(w.last.year - 1, w.last.month))
    return w if w.first < said else None


def _event(s: str, sent, said: date, common: frozenset[str]) -> list[Event]:
    for topic, rx in DONE.items():
        for m in rx.finditer(s):
            a, b = _whole_clause(s, m)
            if _topic(s[a:b], topic) is None or _NOT_DONE.search(s[a : m.end()]) or _TRIAL.search(s[a:b]):
                continue
            if _FUTURE_AFTER.search(s[m.end() : b]):
                continue
            thing = replace(thing_of(s[a:b], common), core=_core(s, a, b, m, common))
            if not (thing.names or thing.amounts or thing.nouns) and topic != DEBT:
                continue
            one = _when_done(s, said, a, b)
            return [Event(topic, "done", s, sent.page, sent.speaker, thing, one and one.first, one and one.last)]
    if (m := _LATE.search(s)) is not None:
        a, b = clause(s, m.start(), m.end())
        if not _NOT_LATE.search(s[a:b]) and _MILESTONE.search(s[a:b]):
            thing = replace(thing_of(s[a:b], common), core=_core(s, a, b, m, common))
            if thing.names or thing.amounts:
                return [Event("", "late", s, sent.page, sent.speaker, thing)]
    return []


_PREPOSITION = _rx(r"\b(?:in|on|at|with|from|by|during|for|last|this|within|as|to|of|under|over|and|which|that)\b|[,;.]")


def _core(s: str, a: int, b: int, m: re.Match[str], common: frozenset[str]) -> tuple[str, ...]:
    """Subject and direct object of a report: "commissioned two tanks | in Dahej" is about tanks."""
    after = s[m.end() : b]
    cut = next((c.start() for c in _PREPOSITION.finditer(after) if after[: c.start()].strip()), len(after))
    t = thing_of(f"{s[a : m.start()]} {after[:cut]}", common)
    return t.core


_FUTURE_AFTER = _rx(r"^\W*(?:(?:its|the|our|a|an)\s+)?(?:first|full|one|two|\d+)\s+(?:\w+\s+){0,2}(?:quarter|year|month)|\b(?:nearly|almost|partial\w*|substantially|will|expected|scheduled|remaining|balance|rest|under (?:construction|progress))\b")


def every_word(texts: Iterable[str]) -> list[str]:
    return sorted({_stem(p) for t in texts for w in _WORD.findall(t) for p in (w, *w.split("-")) if len(p) > 2})


def vocabulary(sents: list) -> dict[str, int]:
    """Sentences per word stem: how distinctive a word is at this company, and whether a thing is mentioned at all."""
    n: Counter[str] = Counter()
    for sent in sents:
        words = {_stem(p) for w in _WORD.findall(sent.text) for p in (w, *w.split("-")) if len(p) > 2}
        n.update(w for w in words if w not in _GENERIC and w not in _NOT_NAMES)
        n.update({_amount(m) for m in _AMOUNT.finditer(sent.text)})
    return dict(n)


# ── following one promise through later filings ─────────────────────────────────────────────────────────────
DELIVERED, LATE, UNTIMED, DELAYED, NOT_DUE = "delivered", "delivered late", "delivered, timing unclear", "delayed", "not due"
SILENT, MENTIONED, NO_CALL, UNCLEAR = "no later mention", "mentioned, result not stated", "no later filing read", "not checkable"
RARE, KNOWN = 0.015, 0.08
"""Share of management's sentences above which a word does not single a project out: ordinary words, and names."""
SOON = 125
"""Days after the due date within which the first call held after it still counts as on time."""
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
    heard: frozenset[str] = frozenset()
    """Every word of the whole document, tables and questions included: only to tell silence from a mention."""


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


def _telling(amount: str) -> bool:
    """A figure like 0.45 or 850 identifies a project; 5,000 does not."""
    return len(amount.split()[0].replace(".", "").strip("0")) >= 2


def same_thing(a: Thing, b: Thing, rarity: Rarity, both: bool = False) -> bool:
    """Whether ``b``, said later, is about the project or product of ``a``. Doubt counts as no. The remainder of a
    pipeline speaks for the pipeline; the pipeline does not speak for one section of it. ``both``: two promises, so neither may name something the other lacks."""
    if _clash(a, b) or (a.portion and not b.portion):
        return False
    na, nb, ka, kb = rarity.names(a), rarity.names(b), rarity.nouns(a), rarity.nouns(b)
    names = na & (nb | kb) | nb & ka
    nouns = ka & kb | ka & set(b.words) | kb & set(a.words)
    amounts = set(a.amounts) & set(b.amounts)
    if na and nb and len(na & nb) * 2 <= min(len(na), len(nb)):
        return False  # different places or brands, or lists that share only one
    if len(na) > 1 and nb and len(na & nb) * 2 <= len(na):
        return False
    if ka and kb and not nouns:
        return False  # the same site, another product
    if amounts and (names or nouns or any(_telling(x) for x in amounts)):
        return True
    if names and nouns:
        return True
    if names:  # only the place or brand in common: nothing else may be named as the object
        extra = set(b.core) - set(a.core) - set(a.names)
        if both:
            extra |= set(a.core) - set(b.core) - set(b.names)
        return not extra and (not (ka or kb) or not all(rarity.busy(w) for w in names))
    return len(nouns) >= 2 and any(rarity.share(w) <= RARE for w in nouns)


_PROVES = {COMMISSION: (COMMISSION,), COMPLETE: (COMPLETE, COMMISSION), DEBT: (DEBT,)}


def _same_debt(a: Thing, b: Thing) -> bool:
    """The company's own debt, or the same subsidiary's."""
    return set(b.names) <= set(a.names)


def _again(old: Promise, new: Promise, rarity: Rarity) -> bool:
    """The same promise made once more, perhaps with another date."""
    if old.topic != new.topic:
        return False
    return _same_debt(old.thing, new.thing) if old.topic == DEBT else same_thing(old.thing, new.thing, rarity, True)


def _reports(p: Promise, e: Event, rarity: Rarity) -> bool:
    if p.topic == DEBT:
        return e.topic == DEBT and _same_debt(p.thing, e.thing)
    if e.kind == "late" and not (set(p.thing.names) & set(e.thing.names) or set(p.thing.nouns) & set(e.thing.nouns)):
        return False
    if e.kind == "done" and e.topic not in _PROVES[p.topic]:
        return False
    told = {_stem(w) for w in _WORD.findall(e.text)}
    if any(w in told and w not in (*e.thing.names, *e.thing.nouns) for w in rarity.names(p.thing)):
        return False  # its name stands in another part of the sentence: "commissioned one, while work at Svaksha goes on"
    return same_thing(p.thing, e.thing, rarity)


_HEADLINE = _rx(
    r"\b(?:commissioning|commissions|commissioned|(?:commencement|start) of (?:\w+ ){0,2}(?:production|operations?)|(?:commences|commenced|starts|started|achieves|achieved|declaration of|declares) (?:\w+ ){0,2}(?:production|operations?|cod)|inaugurat\w+)\b"
)
_NOT_NEWS = _rx(r"\b(?:propos\w+|expected|will|to be|delay\w*|update|shut ?down|cessation|clarification|newspaper|trial|postpone\w*|partial\w*|out of|agreement|approv\w+|to commence|to commission|to launch|qip|issue|offer|bidding)\b")


def headline(title: str, day: date) -> Event | None:
    """An exchange announcement whose headline says that something started."""
    title = re.sub(r"(?i)^\s*(?:announcement|compliances?|disclosure)\s+under\s+reg[^-]*-\s*", "", flat(title))
    if not _HEADLINE.search(title) or _NOT_NEWS.search(title):
        return None
    words = tuple(dict.fromkeys(x for w in _WORD.findall(title) for x in (_stem(w), *(_stem(p) for p in w.split("-"))) if len(x) > 2 and x not in _GENERIC and x not in _NOT_NAMES))
    if not words:
        return None
    return Event(COMMISSION, "done", title, 0, "", Thing((), tuple(_amount(x) for x in _AMOUNT.finditer(title)), words, thing_of(title, frozenset()).parts))


def follow(sources: Iterable[Source], as_of: date) -> list[Trail]:
    """Every distinct promise, oldest first, with its latest known state on ``as_of``."""
    sources = sorted((x for x in sources if x.said <= as_of), key=lambda x: (x.said, x.doc_type))
    rarity = Rarity(sources)
    trails: list[Trail] = []
    for i, src in enumerate(sources):
        fresh: list[Trail] = []
        for p in src.promises:
            twin = next((t for t in fresh if _again(t.promise, p, rarity)), None)
            if twin is not None:  # said twice on one call; two dates for what reads as one thing settle nothing
                twin.unsure |= p.first > twin.promise.last or twin.promise.first > p.last
                continue
            fresh.append(Trail(p, src))
        for t in fresh:
            old = next((o for o in reversed(trails) if o.status not in _DONE and _again(o.promise, t.promise, rarity)), None)
            if old is None:
                t.unsure |= any(e.kind == "done" and _reports(t.promise, e, rarity) for x in sources[: i + 1] for e in x.events)
                trails.append(t)
                continue
            old.unsure |= t.unsure
            old.revised.append((src, t.promise))
            if not old.unsure and t.promise.first > old.promise.last:
                old.status, old.proof = DELAYED, (src, t.promise)
        for e in src.events:
            for t in trails:
                if t.source.said >= src.said or t.unsure or t.status in _DONE or not _reports(t.promise, e, rarity):
                    continue
                if e.kind == "late":
                    if t.status != DELAYED:
                        t.status, t.proof = DELAYED, (src, e)
                elif e.last is None or (e.last >= t.source.said and (e.first is None or e.first <= src.said)):
                    late = t.status == DELAYED or (e.first is not None and e.first > t.promise.last)
                    heard = any(t.promise.last < x.said < src.said and x.n >= ENOUGH for x in sources)
                    dated = (e.first is not None and e.last <= t.promise.last) or (not heard and (src.said - t.promise.last).days <= SOON)
                    t.status, t.proof = (LATE if late else DELIVERED if dated else UNTIMED), (src, e)
    for t in trails:
        _settle(t, sources, rarity, as_of)
    return _once(trails)


def _once(trails: list[Trail]) -> list[Trail]:
    """Two wordings of one promise, given away by one sentence settling both, count once."""
    seen: set[tuple] = set()
    out = []
    for t in trails:
        key = (t.promise.topic, t.promise.last, t.proof[0].said, t.proof[1].text) if t.proof else None
        if key is None or key not in seen:
            out.append(t)
        seen.add(key)
    return out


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
        elif t.promise.topic == DEBT or any(w in x.words or w in x.heard for x in sources if x.said > due for w in keys):
            t.status = MENTIONED


# ── to and from the cache ────────────────────────────────────────────────────────────────────────────────────
def pack(x: Promise | Event) -> dict:
    return {**asdict(x), "first": x.first and x.first.isoformat(), "last": x.last and x.last.isoformat()}


def _thing(raw: dict) -> Thing:
    return Thing(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def unpack(kind: type, raw: dict) -> Promise | Event:
    days = {k: raw[k] and date.fromisoformat(raw[k]) for k in ("first", "last")}
    return kind(**{**raw, **days, "thing": _thing(raw["thing"])})
