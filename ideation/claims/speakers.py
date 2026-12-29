# ruff: noqa: E501, SIM905
"""A transcript as speaker turns with a role, so that only management's own words are quoted as management's.

Roles come from the participant list on the front pages, from the moderator's introductions of analysts and from cues
in what a speaker says. A speaker nothing identifies stays ``unknown`` and is never used as management.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ideation.claims.pages import Pages, body_lines, flat, sentences
from ideation.text import clean

MANAGEMENT, ANALYST, OPERATOR, UNKNOWN = "management", "analyst", "operator", "unknown"


@dataclass(frozen=True, slots=True)
class Turn:
    """One speaker's words on one page (a turn that runs over a page break is two turns)."""

    speaker: str
    role: str
    page: int
    text: str
    qa: bool = False
    continued: bool = False
    """The first sentence is the tail of one begun on the previous page."""
    broken: bool = False
    """The last sentence runs on to the next page."""

    def whole_sentences(self) -> list[str]:
        out = sentences(flat(self.text))
        return out[(1 if self.continued else 0) : (len(out) - 1 if self.broken else len(out))]


_TITLE = r"(?:(?:Mr|Ms|Mrs|Dr|Shri|Smt|CA)\.?[ \t]+)"
_LABEL = re.compile(
    rf"^[ \t]*({_TITLE}?[A-Z][A-Za-z.'’\-]*(?:[ \t]+[A-Z(][A-Za-z.'’\-()]*){{0,5}})[ \t]*:(?=\s|$)[ \t]*(.*)$"
)
_GENERIC = {
    "moderator": OPERATOR,
    "operator": OPERATOR,
    "comparer": OPERATOR,
    "coordinator": OPERATOR,
    "management": MANAGEMENT,
    "participant": ANALYST,
    "analyst": ANALYST,
}
_NOT_NAMES = frozenset(
    "sub ref re date email e-mail tel phone fax cin website venue time encl note source subject dear to from scrip symbol "
    "code isin address office the and so now but management's first second third fourth fifth question answer q a "
    "revenue ebitda margin margins outlook highlights overall total key update updates business segment also next "
    "moderators disclaimer safe participants speakers analysts host place page annexure nse bse corporate registered "
    "cc our we i in on for of with segments financials guidance conclusion summary".split()
)


def name_tokens(name: str) -> tuple[str, ...]:
    """'MR. K.C. Jhanwar' -> ('k', 'c', 'jhanwar'), for matching a label against the participant list."""
    name = re.sub(rf"^{_TITLE}", "", name.strip(), flags=re.IGNORECASE)
    return tuple(t for t in re.split(r"[.\s\-]+", name.lower()) if t and t.isalpha())


def _same_person(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    if not a or not b:
        return False
    short, long = sorted((a, b), key=len)
    if set(short) <= set(long):
        return True
    return a[-1] == b[-1] and a[0][0] == b[0][0] and len(a[-1]) > 2


def _label(line: str) -> tuple[str, str] | None:
    m = _LABEL.match(line)
    if not m:
        return None
    name = re.sub(rf"^{_TITLE}", "", m.group(1).strip(), flags=re.IGNORECASE).strip()
    name = re.sub(r"\s*\([^)]*\)$", "", name)  # "A Person (Executive Director)"
    words = name.lower().split()
    if not words or words[0].strip(".") in _NOT_NAMES or len(name) < 3:
        return None
    return name, m.group(2)


# ── who is who ───────────────────────────────────────────────────────────────────────────────────────────────
_MGMT_HEAD = re.compile(
    r"(?im)^[ \t]*(?:senior\s+)?(?:management(?:\s+(?:team|participants?|representatives?))?|speakers\s+from\s+the\s+company|"
    r"(?:company|corporate)\s+participants?)\s*[:\-–]?[ \t]*"
)
_LIST_END = re.compile(r"(?i)\b(?:moderators?|analysts?|hosted\s+by|host)\b\s*[:\-–]|ladies\s+and\s+gentlemen")
_LISTED = re.compile(
    r"(?:\b(?:MR|MS|MRS|DR|SHRI|SMT|Mr|Ms|Mrs|Dr|Shri|Smt)\b\.?)\s*([A-Z][A-Za-z.'’ ]{2,40}?)\s*(?=[-–,(:]|\n|$)"
)
_ROLE_AFTER = (
    r"[^.]{0,60}?\b(?:chairman|managing director|director|ceo|cfo|coo|chief|president|founder|promoter|head|"
    r"vice president|company secretary|investor relations|md)\b"
)
_HONOUR = re.compile(
    rf"\b(?:Mr|Ms|Mrs|Dr|Shri|Smt)\.?\s+([A-Z][A-Za-z.'’]*(?:\s+[A-Z][A-Za-z.'’]*){{0,3}})(?={_ROLE_AFTER})"
)
_INTRODUCED = re.compile(
    r"(?i:question[^.]{0,60}?\b(?:from|of)\b(?:\s+the\s+line\s+of)?|\bline\s+of)\s+"
    r"(?:(?:Mr|Ms|Mrs|Dr)\.?\s+)?([A-Z][A-Za-z.'’]*(?:\s+[A-Z][A-Za-z.'’]*){0,3})"
)
_ASKS = re.compile(
    r"(?i)\b(?:my (?:first |second |next |last )?question|congratulations|congrats|(?:thanks?|thank you)(?: you)? for "
    r"(?:taking my|the opportunity)|i (?:have|had) (?:a|two|three|a couple of) questions?|just wanted to (?:check|"
    r"understand|ask)|could you (?:please )?(?:help|share|throw|give|quantify))\b"
)
_HOSTS = re.compile(r"(?i)\bon behalf of\b.{0,200}?\bwelcome|\bwelcome\b.{0,200}?\bon behalf of\b")
_WE = re.compile(r"(?i)\b(?:we|our|us)\b")
_FIRST_Q = re.compile(r"(?i)(?:first|next) question|question[^.]{0,40}from|line of")


def listed_management(pages: Pages) -> list[tuple[str, ...]]:
    """Names under a 'Management:' heading on the first pages."""
    front = "\n".join(t for _, t in pages[:4])
    out: list[tuple[str, ...]] = []
    for head in _MGMT_HEAD.finditer(front):
        block = front[head.end() : head.end() + 1800]
        end = _LIST_END.search(block)
        block = block[: end.start()] if end else block
        out += [name_tokens(m.group(1)) for m in _LISTED.finditer(block)]
    return [n for n in out if n]


_DASHED = re.compile(
    rf"^[ \t]*({_TITLE}?[A-Z][A-Za-z.'’]*(?:[ \t]+[A-Z][A-Za-z.'’]*){{0,3}})[ \t]+[-–—][ \t]+([A-Z][^.?!]{{1,90}}?)[ \t]*$"
)
_OFFICE = re.compile(
    r"(?i)\b(?:chief|chairman|chairperson|director|officer|president|ceo|cfo|coo|head|investor relations)\b"
)


def _dashed(line: str) -> tuple[str, str] | None:
    """A 'Name - Moderator' / 'Name - Firm' heading line, the style of webinar transcripts."""
    m = _DASHED.match(line)
    if not m:
        return None
    name = re.sub(rf"^{_TITLE}", "", m.group(1).strip(), flags=re.IGNORECASE)
    if name.lower().split()[0] in _NOT_NAMES or len(name_tokens(name)) < 1:
        return None
    return name, m.group(2).strip()


_BARE = re.compile(r"^[ \t]*([A-Z][A-Za-z.'’]*(?:[ \t]+[A-Z][A-Za-z.'’]*){1,2})[ \t]*$")


def _bare_names(pages: Pages) -> set[str]:
    """Names standing alone on their own line, again and again: transcripts that use no colon at all."""
    lines = [ln for _, ls in body_lines(pages) for ln in ls]
    if sum(1 for ln in lines if _label(ln)) >= 8:
        return set()
    hits = Counter(m.group(1) for ln in lines if (m := _BARE.match(ln)))
    names = {n for n, c in hits.items() if c >= 3 and n.split()[0].lower() not in _NOT_NAMES}
    return names if sum(hits[n] for n in names) >= 12 else set()


def _dashed_roles(pages: Pages) -> dict[str, str]:
    """Speakers headed 'Name - Role', used only when a document has almost no 'Name:' labels."""
    lines = [ln for _, ls in body_lines(pages) for ln in ls]
    if sum(1 for ln in lines if _label(ln)) >= 8:
        return {}
    hits = [h for ln in lines if (h := _dashed(ln))]
    if len(hits) < 8:
        return {}
    out: dict[str, str] = {}
    for name, role in hits:
        low = role.lower()
        out[name] = OPERATOR if "moderator" in low else MANAGEMENT if _OFFICE.search(low) else ANALYST
    return out


def _raw_turns(pages: Pages) -> list[tuple[str, int, list[str]]]:
    rows = body_lines(pages)
    counts: Counter[str] = Counter()
    for _, lines in rows:
        counts.update(hit[0] for ln in lines if (hit := _label(ln)))
    listed = listed_management(pages)
    text = "\n".join(t for _, t in pages)
    known = [name_tokens(m.group(1)) for m in _INTRODUCED.finditer(flat(text))] + listed

    def speaks(name: str) -> bool:
        if name.lower() in _GENERIC or counts[name] >= 2:
            return True
        toks = name_tokens(name)
        return any(_same_person(toks, k) for k in known)

    dashed = _dashed_roles(pages)
    bare = _bare_names(pages)
    out: list[tuple[str, int, list[str]]] = []
    speaker = ""
    for page, lines in rows:
        if speaker:
            out.append((speaker, page, []))
        for line in lines:
            head = _dashed(line) if dashed else None
            if bare and line.strip() in bare:
                head = (line.strip(), "")
            if head and (head[0] in dashed or head[0] in bare):
                speaker = head[0]
                out.append((speaker, page, []))
                continue
            hit = _label(line)
            if hit and speaks(hit[0]):
                speaker = hit[0]
                out.append((speaker, page, [hit[1]] if hit[1] else []))
            elif speaker:
                out[-1][2].append(line)
    return [t for t in out if t[2]]


def _roles(raw: list[tuple[str, int, list[str]]], pages: Pages) -> dict[str, str]:
    said: dict[str, list[str]] = {}
    for name, _, lines in raw:
        said.setdefault(name, []).append(flat("\n".join(lines)))
    moderated = " ".join(t for n, ts in said.items() if _GENERIC.get(n.lower()) == OPERATOR for t in ts)
    everything = " ".join(t for ts in said.values() for t in ts)
    asked = [name_tokens(m.group(1)) for m in _INTRODUCED.finditer(moderated or everything)]
    listed = listed_management(pages)
    titled = [name_tokens(m.group(1)) for m in _HONOUR.finditer(everything[:12000])]
    dashed = _dashed_roles(pages)
    total = sum(len(t.split()) for ts in said.values() for t in ts) or 1
    order = [n for n, _, _ in raw]
    roles: dict[str, str] = {}
    for name, texts in said.items():
        toks, joined = name_tokens(name), " ".join(texts)
        if name.lower() in _GENERIC:
            roles[name] = _GENERIC[name.lower()]
        elif name in dashed:
            roles[name] = dashed[name]
        elif any(_same_person(toks, k) for k in listed) or (
            len(joined.split()) / total >= 0.25 and not any(_same_person(toks, k) for k in asked)
        ):
            roles[name] = MANAGEMENT
        elif any(_same_person(toks, k) for k in asked) or _HOSTS.search(joined) or len(_ASKS.findall(joined)) >= 1:
            roles[name] = ANALYST
        elif any(_same_person(toks, k) for k in titled):
            roles[name] = MANAGEMENT
        else:
            roles[name] = UNKNOWN
    _place_unknown(roles, said, order)
    return roles


def _place_unknown(roles: dict[str, str], said: dict[str, list[str]], order: list[str]) -> None:
    """A speaker no list names is management when he speaks before any analyst does, or keeps answering them."""
    first_analyst = next((i for i, n in enumerate(order) if roles[n] == ANALYST), len(order))
    for name, role in list(roles.items()):
        if role != UNKNOWN:
            continue
        joined = " ".join(said[name])
        words = len(joined.split()) or 1
        answers = sum(
            1 for i, n in enumerate(order) if n == name and i and roles[order[i - 1]] == ANALYST
        )  # fmt: skip
        plural = len(_WE.findall(joined)) / words
        prepared = name in order[:first_analyst] and words >= 150 and plural >= 0.02
        answering = answers >= 2 and plural >= 0.015 and joined.count("?") / words < 0.01
        if prepared or answering:
            roles[name] = MANAGEMENT


def _ends(text: str) -> bool:
    return text.rstrip().rstrip("\"”'")[-1:] in ".!?:"


def split_turns(pages: Pages) -> list[Turn]:
    """Speaker turns in order, page by page, after the exchange cover letter is dropped."""
    body = pages[len(pages) - len(clean.strip_cover([t for _, t in pages])) :]
    raw = _raw_turns(body)
    if not raw:
        return []
    roles = _roles(raw, body)
    out: list[Turn] = []
    qa = False
    for i, (name, page, lines) in enumerate(raw):
        text = "\n".join(lines).strip()
        role = roles[name]
        if not qa:
            analyst_before = any(t.role == MANAGEMENT for t in out)
            if (role == OPERATOR and analyst_before and _FIRST_Q.search(flat(text))) or (
                role == ANALYST and analyst_before and "?" in text
            ):
                qa = True
        prev = raw[i - 1] if i else None
        nxt = raw[i + 1] if i + 1 < len(raw) else None
        continued = bool(prev and prev[0] == name and prev[1] != page and not _ends("\n".join(prev[2])))
        broken = bool(nxt and nxt[0] == name and nxt[1] != page and not _ends(text))
        out.append(Turn(name, role, page, text, qa, continued, broken or (nxt is None and not _ends(text))))
    return out


def participants(turns: list[Turn]) -> dict[str, str]:
    return {t.speaker: t.role for t in turns}
