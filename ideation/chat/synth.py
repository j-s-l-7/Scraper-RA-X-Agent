# ruff: noqa: E501
"""The language model writes the prose; the numbers stay ours.

It receives facts by name and may only refer to them as ``{TCS:val.pe}``; the renderer inserts the stored value. A
sentence with a typed number, an unknown fact, a promise or advice is dropped. If too little survives, the rule-based
answer is used alone.
"""

from __future__ import annotations

import re
from typing import Any

from ideation.agents.facts import PLACEHOLDER, Dossier, Quote, UnknownFactError, render
from ideation.chat.guard import breaches
from ideation.llm.client import LlmBudgetExceeded, LlmClient, LlmError

VERSION = "chat-2"
CITE = re.compile(r"\[q(\d+)\]")
ALLOWED = re.compile(
    r"\bFY ?\d{2,4}\b|\bQ[1-4]\b|\bH[12]\b|\bNifty ?\d+\b|\b52[- ]week\b|\b(?:50|200)[- ]day\b|\b[A-Z]{2,}\d+[A-Z]*\b|\bS&P ?500\b|"
    r"\b(?:one|two|three)[- ]year\b",
    re.I,
)
SYSTEM = (
    "You are the writer of a private equity-research tool. Answer the question for a professional "
    "investor in plain, precise "
    "English using only the facts and quotes supplied. "
    "RULES. (1) Never type a number, percentage, amount, date or year yourself. Refer to a value only by "
    "its name in braces "
    "exactly as listed, for example {TCS:val.pe}; the program inserts the value with its unit, so write "
    "'at {TCS:val.pe}' and "
    "do not add a unit. (2) Never use a name that is not listed. (3) Cite a quote as [q3] after the "
    "sentence it supports; do "
    "not repeat its words as your own. (4) Weigh evidence on both sides, say what would change the view, "
    "and say plainly when "
    "the evidence is thin. (5) Do not promise returns and do not tell the reader to buy or sell: say "
    "what the evidence favours. "
    "(6) The model's rank is weak evidence. (7) Explain why, linking facts, instead of listing them. "
    "Each sentence stands alone. "
    "(8) Name the measure next to its value: 'a P/E of {TCS:val.pe}'. (9) A passage without a speaker may be an analyst's "
    "question: attribute it to 'the call' or 'the report', and to management only when a speaker or a report is named."
)
SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["answer", "sections"],
    "properties": {
        "answer": {"type": "array", "items": {"type": "string"}},
        "sections": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["title", "sentences"],
            "properties": {"title": {"type": "string"}, "sentences": {"type": "array", "items": {"type": "string"}}}}},
    },
}  # fmt: skip
OUTLINE = {
    "deep_research": "Give a direct answer in two or three sentences, then sections titled Valuation, Earnings, Management, Risks, "
    "Thesis; three to five sentences each. When there are several companies, compare them inside each section.",
    "business": "Qualitative: how it makes money, competitive position, management, risks. Leave out valuation and share prices. "
    "A direct answer first, then up to four short sections.",
    "summary": "Only the direct answer: three to five sentences. Return an empty list of sections.",
    "weekly": "A direct answer in two sentences: what the evidence favours and how strongly. Then four sections titled The case for, "
    "The case against, Against competitors, What would change the view; two to four sentences each.",
    "focused": "The question is narrow: a direct answer in two to four sentences, then at most two short sections if they add something.",
}


def material(
    ds: list[Dossier], sections: tuple[str, ...] = (), passages: tuple[tuple[str, Quote], ...] = (), limit: int = 60_000
) -> tuple[str, list[Quote]]:
    """The facts, judgements and quotes of the dossiers as text for the prompt."""
    out: list[str] = []
    quotes: list[Quote] = []
    room = limit // max(len(ds), 1)  # each company gets the same share, so none is cut off by the others

    def cite(q: Quote) -> str:
        quotes.append(q)
        who = f"{q.speaker}: " if q.speaker else ""
        return f'[q{len(quotes)}] {who}"{q.text}" ({q.cite()})'

    for sym, q in passages:
        out.append(f"passage from the filings of {sym}: {cite(q)}")
    for d in ds:
        lines = [f"\n## {d.name} ({d.symbol}), prices to {d.as_of}"]
        used = 0
        keep = [s for s in d.sections.values() if not sections or s.name in (*sections, "snap", "thesis", "world")]
        for s in sorted(keep, key=lambda x: sections.index(x.name) if x.name in sections else -1):
            block = [f"# {s.title}"]
            block += [
                f"{{{d.symbol}:{f.key}}} = {f.text()} | {f.label}" + (f" | {f.note}" if f.note else "")
                for f in s.facts
                if f.key != "snap.about"
            ]
            block += [f"judgement ({c.status}): {c.label}" for c in s.checks]
            block += [f"not available: {g.label} ({g.reason})" for g in s.gaps]
            for x in (*block, *s.quotes):
                size = len(x) if isinstance(x, str) else len(x.text) + 120
                if used + size > room:
                    break
                used += size
                lines.append(x if isinstance(x, str) else cite(x))
        out += lines
    return "\n".join(out), quotes


def clean(sentence: str, ds: list[Dossier], quotes: list[Quote]) -> str | None:
    """The sentence with its values and citations filled in, or None when it breaks a rule."""
    bare = ALLOWED.sub("", CITE.sub("", PLACEHOLDER.sub("", sentence)))
    if re.search(r"\d", bare) or "{" in bare or "}" in bare or "<" in bare:
        return None
    if any(not 1 <= int(n) <= len(quotes) for n in CITE.findall(sentence)):
        return None
    main = ds[0] if len(ds) == 1 else None
    try:
        text = render(sentence, main, ds)
    except UnknownFactError:
        return None
    if breaches(text):
        return None
    return CITE.sub(lambda m: f"({quotes[int(m[1]) - 1].cite()})", text).strip()


def write(client: LlmClient, question: str, ds: list[Dossier], outline: str, sections: tuple[str, ...] = (),
          before: str = "", passages: tuple[tuple[str, Quote], ...] = (),
          task: str = "chat") -> tuple[str | None, dict[str, Any]]:  # fmt: skip
    """(markdown or None, what happened). Never raises for a model failure."""
    facts, quotes = material(ds, sections, passages)
    ask = f"Earlier in this conversation: {before}\n" if before else ""
    user = f"{ask}Question: {question}\n\nForm: {OUTLINE[outline]}\n\n<document>\n{facts}\n</document>"
    try:
        r = client.json(
            task=task, version=VERSION, system=SYSTEM, user=user, schema=SCHEMA, max_tokens=6000, effort="low"
        )
    except LlmBudgetExceeded as exc:
        return None, {"used": False, "why": f"spending limit: {exc}"}
    except LlmError as exc:
        return None, {"used": False, "why": f"the language model did not answer: {exc}"}
    kept = dropped = 0
    blocks = []
    for title, sentences in [("", r.data["answer"]), *((x["title"], x["sentences"]) for x in r.data["sections"])]:
        good = [t for t in (clean(x, ds, quotes) for x in sentences) if t]
        kept, dropped = kept + len(good), dropped + len(sentences) - len(good)
        if good:
            head = f"### {re.sub(r'[^A-Za-z ,&-]', '', title).strip()}\n\n" if title else ""
            blocks.append(head + " ".join(good))
    info = {"used": True, "model": r.model, "usd": r.usd, "cached": r.cached, "kept": kept, "dropped": dropped}
    if kept < 2 or dropped > kept:
        return None, info | {"used": False, "why": f"{dropped} of {kept + dropped} sentences broke the rules"}
    return "\n\n".join(blocks), info
