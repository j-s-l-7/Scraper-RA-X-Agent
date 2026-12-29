# ruff: noqa: E501
"""One place that answers questions. ``ideation ask``, the API and the viewer's chat all call :meth:`Engine.ask`.

A question is routed by rules (never by the language model), the evidence is gathered from stored facts, and the
answer is written by rules or, when a key is set and the budget allows, by a language model whose every sentence is
checked (``chat/synth.py``).
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from typing import Any

from ideation.agents import base as research
from ideation.agents.dossier import MODES, build_dossier
from ideation.agents.facts import Dossier, fmt
from ideation.agents.filings import provider
from ideation.agents.names import Match, Names
from ideation.agents.render import dossier_md, quote_md, section_md, table_md
from ideation.chat import guard, memo, screen, synth
from ideation.chat.world import CONCEPTS, World, WorldUnavailable
from ideation.lake import queries as Q
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.llm.client import LlmClient

MAX_COMPANIES = 4
SESSIONS = 100
ROUTES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((k, re.compile(p, re.I)) for k, p in (
    ("hours", r"\b(?:is|when does|when will)\b.*\bmarket\b.*\b(?:open|clos\w+|trading)\b|\btrading holidays?\b|\bmarket holidays?\b"),
    ("tax", r"\bcapital gains?\b|\bstcg\b|\bltcg\b|\btax(?:es|ed)?\b"),
    ("record", r"\btrack record\b|\bhit rate\b|\bhow (?:have|did) (?:the|your|our|past) .*\b(?:recommendations?|calls?|ideas|picks)\b|\bpast (?:calls|picks|recommendations)\b"),
    ("risk", r"\b(?:portfolio|book|value at risk|stress test|drawdown|allocation)\b"),
    ("ideas", r"\b(?:what|which|anything|should i|do i)\b[^?]{0,40}\b(?:buy|sell|hold|trim|exit)\b[^?]{0,30}\b(?:today|now|tonight|tomorrow|this week)\b"
              r"|\b(?:today'?s|daily|this evening'?s) (?:decisions?|trades?|orders?|calls?|picks?)\b"),
    ("ideas", r"\b(?:top|best|new|this week'?s|weekly|current|your)\b.*\b(?:ideas?|picks?|recommendations?|buys?|stocks? to (?:buy|avoid))\b"
              r"|\bwhat (?:should|can) i (?:buy|avoid|invest in)\b|\bavoid list\b|\brecommend\b"),
))  # fmt: skip
MARKET = re.compile(
    r"\b(?:market|nifty|sensex|breadth|regime|fiis?|foreign (?:flows?|investors?)|sectors?|vix|rotation|midcaps?|smallcaps?)\b",
    re.I,
)
SEARCH = re.compile(
    r"\b(?:sa(?:y|id|ys|ying)|mention\w*|discuss\w*|comment\w*|explain\w*|told|guid\w+|outlook|plans?|strategy|capacity|order book|"
    r"concall|earnings call|annual report|presentation|filings?|management|why)\b", re.I)  # fmt: skip


THEM = re.compile(r"\b(?:it|them|both|that one)\b")
AGAINST = re.compile(r"\b(?:compare\w*|versus|vs|against|than)\b", re.I)


@dataclass
class Session:
    ids: list[int] = field(default_factory=list)
    last: str = ""


DOCUMENTS = {"concall_transcript": "Earnings call", "annual_report": "Annual report", "concall_ppt": "Investor presentation"}
SUMMARISE = re.compile(r"\bsummar(?:y|ies|i[sz]e[ds]?)\b", re.I)
WHICH = (("annual_report", re.compile(r"\bannual reports?\b", re.I)), ("concall_ppt", re.compile(r"\bpresentations?\b", re.I)),
         ("concall_transcript", re.compile(r"\b(?:calls?|concalls?|transcripts?)\b", re.I)))  # fmt: skip


def wanted_documents(question: str) -> list[str]:
    """The filings a question asks to have summarised; empty when it asks something else."""
    return [k for k, rx in WHICH if rx.search(question)] if SUMMARISE.search(question) else []


ASKING = frozenset(
    [
        "a",
        "an",
        "the",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "why",
        "when",
        "where",
        "did",
        "do",
        "does",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "will",
        "would",
        "should",
        "can",
        "could",
        "i",
        "me",
        "my",
        "we",
        "you",
        "your",
        "it",
        "its",
        "they",
        "their",
        "them",
        "this",
        "that",
        "these",
        "those",
        "about",
        "on",
        "in",
        "at",
        "of",
        "for",
        "to",
        "and",
        "or",
        "with",
        "from",
        "by",
        "as",
        "be",
        "been",
        "management",
        "company",
        "say",
        "says",
        "said",
        "saying",
        "tell",
        "told",
        "mention",
        "mentioned",
        "discuss",
        "discussed",
        "comment",
        "commented",
        "explain",
        "explained",
        "talk",
        "talked",
        "latest",
        "last",
        "recent",
        "recently",
        "concall",
        "call",
        "calls",
        "earnings",
        "annual",
        "report",
        "reports",
        "presentation",
        "filing",
        "filings",
        "please",
        "any",
        "anything",
        "give",
        "show",
        "think",
        "compare",
        "versus",
        "vs",
    ]
)
UNITS = {"lakh": 1e5, "lac": 1e5, "crore": 1e7, "cr": 1e7, "k": 1e3, "thousand": 1e3}


def capital_in(question: str, default: float = 1_000_000.0) -> float:
    """An amount of money in the question: it needs a unit, a currency sign or at least five digits."""
    for m in re.finditer(
        r"(rs\.?|₹|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore|cr|k|thousand)?s?\b", question, re.I
    ):
        n = float(m[2].replace(",", "")) * UNITS.get((m[3] or "").lower(), 1.0)
        if (m[1] or m[3] or len(m[2].replace(",", "").split(".")[0]) >= 5) and n >= 5_000:
            return n
    return default


ANALYST = re.compile(r"\b(?:sir|madam|ma'am|congratulations|my (?:first |next |second )?question)\b", re.I)


def passage(text: str, topic: str, limit: int = 420) -> str:
    """The run of whole sentences in a page extract that says most about the topic, word for word; "" when none does."""
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+(?=[A-Z\"“])", " ".join(text.split()))]
    want = {w.lower().rstrip("s") for w in re.findall(r"[A-Za-z]{3,}", topic)}
    score = [
        len({w for w in want if re.search(rf"\b{re.escape(w)}", p, re.I)})
        if len(p.split()) >= 6 and len(p) <= limit and not p.endswith("?") and not ANALYST.search(p)
        else 0
        for p in parts
    ]
    if not score or not max(score):
        return ""
    i = score.index(max(score))
    out = parts[i]
    for p in parts[i + 1 : i + 3]:
        if len(out) + len(p) + 1 > limit or len(p.split()) < 4 or p.endswith("?"):
            break
        out += " " + p
    return out


def md_text(x: Any) -> str:
    return "\n\n".join(p for p in x if p)


def digest_parts(nodes: list[Any]) -> tuple[Any, list[Any]]:
    """The summary of the whole document and of its parts, one level down."""
    root = nodes[-1]
    return root, [n for n in nodes if n.level == root.level - 1]


def pages(n: Any) -> str:
    return f"Page {n.page_from}" if n.page_from == n.page_to else f"Pages {n.page_from}-{n.page_to}"


def digest_md(symbol: str, label: str, nodes: list[Any]) -> str:
    root, parts = digest_parts(nodes)
    out = [f"## {symbol}: {label}", "Sentences are taken word for word from the document.", root.text]
    return "\n\n".join([*out, *(f"**{pages(n)}.** {n.text}" for n in parts)])


class Engine:
    def __init__(self, settings: Any, *, use_llm: bool = True, today: date | None = None) -> None:
        self.settings = settings
        self.base = research.load(settings)
        self.today = today or datetime.now().date()
        self.reader = LakeReader.from_settings(settings, LakeMode.LIVE)
        with self.reader.session() as ses:
            changes = ses.copy_arrow(Q.AGENT_SYMBOL_CHANGES).to_pandas()
            renamed = ses.copy_arrow(Q.AGENT_NAME_CHANGES).to_pandas()
        self.names = Names(self.base.table, changes, renamed)
        self.llm = LlmClient.from_settings(settings) if use_llm else None
        self.world = World(settings.world_api)
        self.filings = provider(settings)
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self._dossiers: OrderedDict[tuple[int, str], Dossier] = OrderedDict()
        self._market: Dossier | None = None
        self._library: Any = None
        self._lock = threading.RLock()

    # ── evidence ────────────────────────────────────────────────────────────────────────────────────────────────
    def dossiers(self, ids: list[int], mode: str = "deep_research") -> list[Dossier]:
        kind = "business" if mode == "business" else "deep_research"
        with self._lock:
            missing = [i for i in ids if (i, kind) not in self._dossiers]
            if missing:
                from ideation.agents.context import load_context

                with self.reader.session() as ses:
                    ctx = load_context(ses, self.settings, self.base, missing, self.today)
                for i in missing:
                    self._dossiers[(i, kind)] = build_dossier(ctx, i, mode=kind, filings=self.filings)
                while len(self._dossiers) > 60:
                    self._dossiers.popitem(last=False)
            return [self._dossiers[(i, kind)] for i in ids]

    def market(self) -> Dossier:
        with self._lock:
            if self._market is None:
                from ideation.market.build import build_market
                from ideation.market.data import load_market

                with self.reader.session() as ses:
                    self._market = build_market(self.base, load_market(ses, self.settings, self.base))
            return self._market

    def risk(self, capital: float = 1_000_000) -> Dossier:
        from ideation.portfolio.config import load_costs, load_profiles
        from ideation.risk.cli import load_bench, stored_book
        from ideation.risk.section import limits, risk_section

        cfg = load_profiles()
        with self.reader.session() as ses:
            book, bench = stored_book(ses, capital, cfg["default_profile"]), load_bench(ses)
        d = Dossier(0, "BOOK", book.name, self.base.as_of)
        d.put(risk_section(book, self.base, bench, limits(cfg), load_costs()))
        return d

    def ideas(self) -> Any:
        with self.reader.session() as ses:
            return ses.copy_arrow(Q.AGENT_IDEAS).to_pandas()

    def pack(self) -> dict[str, Any] | None:
        """The weekly pack that belongs to the prices in use."""
        return self._report("weekly", "pack.json")

    def daily(self) -> dict[str, Any] | None:
        """The evening decisions that belong to the prices in use."""
        return self._report("daily", "daily.json")

    def _report(self, name: str, file: str) -> dict[str, Any] | None:
        import json

        for kind in (name, f"{name}_draft"):
            f = self.settings.data_dir / "reports" / str(self.base.as_of) / kind / file
            if f.is_file():
                return dict(json.loads(f.read_text(encoding="utf-8")))
        return None

    def desk(self, question: str, sid: str | None = None) -> str:
        """Which project's chat should answer: "country" for other countries only, "research" for everything else."""
        if self.find(question, self.sessions.get(sid or "", Session())) or guard.route(question, False).route in guard.REPLIES:
            return "research"
        fixed = any(rx.search(question) for _, rx in ROUTES)
        return "country" if self.countries_other_than_india(question) and not fixed else "research"

    def record(self) -> str:
        from ideation.db.writer import Writer
        from ideation.ledger.report import render, summary

        with Writer.from_settings(self.settings).connect() as conn:
            return render(summary(conn))

    def search(self, company_id: int, query: str, k: int = 6) -> list[Any]:
        """Passages of the company's filings; the first question about a company builds its index."""
        self._indexed(company_id)
        return self._library.search(company_id, query, k=k).hits

    def _indexed(self, company_id: int) -> list[dict[str, Any]]:
        """The company's catalogue, with its newest filings in the index."""
        from ideation.retrieval.index import reader_for
        from ideation.retrieval.search import Library

        with self._lock:
            if self._library is None:
                self._library = Library.from_settings(self.settings)
            with self.reader.session() as ses:
                docs = ses.copy_arrow(Q.AGENT_DOCUMENTS, {"ids": [company_id]}).to_pandas()
            rows = docs.astype(object).where(docs.notna(), None).to_dict("records")
            self._library.ensure(company_id, rows, reader_for(self.settings.documents_root), newest=4)
        return rows

    def digest(self, company_id: int, doc_type: str) -> tuple[str, list[Any]]:
        """``(label, nodes)`` of the newest readable document of a type: its summary in levels, root last."""
        from ideation.retrieval.index import doc_sha, pick
        from ideation.retrieval.raptor import summarize

        for d in pick(self._indexed(company_id), [doc_type], 4):
            if nodes := summarize(self._library, company_id, doc_sha(d)):
                root = nodes[-1]
                return f"{DOCUMENTS[doc_type]}, {d['period_label']}, pages {root.page_from}-{root.page_to}", nodes
        raise LookupError(f"no readable {DOCUMENTS[doc_type].lower()} is on file for this company")

    # ── the answer ──────────────────────────────────────────────────────────────────────────────────────────────
    def session(self, sid: str | None) -> tuple[str, Session]:
        with self._lock:
            sid = sid if sid and sid in self.sessions else uuid.uuid4().hex[:16]
            s = self.sessions.setdefault(sid, Session())
            self.sessions.move_to_end(sid)
            while len(self.sessions) > SESSIONS:
                self.sessions.popitem(last=False)
            return sid, s

    def find(self, question: str, s: Session) -> list[Match]:
        """Companies named in the question, or those of the previous question when it is a follow-up."""
        found = self.names.find(question)
        if found and s.ids and THEM.search(question) and AGAINST.search(question):  # "compare it with ICICI Bank"
            new = {m.company_id for m in found}
            before = (self.names.one(self.names.symbol[i]) for i in s.ids)
            found = [*(m for m in before if m and m.company_id not in new), *found]
        if found or not s.ids:
            return found[:MAX_COMPANIES]
        follow = re.search(
            r"\b(?:its?|they|their|them|this|that|these|both|the company|he|she|compare|also|and)\b|^\W*(?:why|how|what about)\b",
            question,
            re.I,
        )
        about = memo.focus(question) or len(question.split()) <= 6
        if follow and about and not self.world_countries(question) and not MARKET.search(question):
            return [self.names.one(self.names.symbol[i]) for i in s.ids]
        return []

    def world_countries(self, question: str) -> list[str]:
        try:
            return self.world.countries(question)
        except WorldUnavailable:
            return []

    def countries_other_than_india(self, question: str) -> list[str]:
        return [c for c in self.world_countries(question) if c != "IND"]

    def _screen(self, found: screen.Screen, question: str, s: Session) -> Iterator[dict[str, Any]]:
        yield from self._tool("screen_companies", f"{found.title}: {len(found.ids)} companies")
        yield {"type": "text", "text": table_md(found.table)}
        s.ids, s.last = found.ids[:MAX_COMPANIES], question

    def ask(self, question: str, mode: str = "deep_research", sid: str | None = None) -> Iterator[dict[str, Any]]:
        """Events in order: session, status, tool_start and tool_result per lookup, text blocks, sources, done, timing."""
        start = time.perf_counter()
        sid, s = self.session(sid)
        yield {"type": "session", "id": sid}
        question = question.strip()[: guard.MAX_CHARS]
        try:
            yield from self._answer(question, mode if mode in MODES else "deep_research", s)
        except (LookupError, FileNotFoundError, WorldUnavailable) as exc:
            yield {"type": "error", "message": str(exc)}
        yield {"type": "done", "stop_reason": "end_turn"}
        yield {"type": "timing", "seconds": round(time.perf_counter() - start, 1)}

    def _answer(self, question: str, mode: str, s: Session) -> Iterator[dict[str, Any]]:
        outside = guard.about(question)  # "life insurance" is a product here, not Life Insurance Corporation
        named = [m for m in self.names.find(question) if m.phrase.lower() not in outside]
        v = guard.route(question, bool(named))
        if not question or v.route in guard.REPLIES:
            reply = (
                guard.REPLIES[v.route].format(topic=v.topic)
                if question
                else "Ask a question about a company, the market or a country."
            )
            yield {"type": "text", "text": reply}
            return
        if v.topic == "promise":
            yield {
                "type": "text",
                "text": "No stock is certain to rise, and nothing here can promise a return. What the evidence shows:",
            }
        follow_up = bool(s.ids and re.search(r"\b(?:its?|their|them)\b", question, re.I))
        listed = None if named or follow_up else screen.run(question, self.base.table, self.base.as_of)
        if listed and not self.countries_other_than_india(question):
            yield from self._screen(listed, question, s)
            yield {"type": "text", "text": f"_{guard.DISCLOSURE}_"}
            return
        found = self.find(question, s)
        kind = "company" if found else next((k for k, rx in ROUTES if rx.search(question)), None)
        if kind == "company":
            yield from self._companies(question, mode, s, found)
        elif kind:
            yield from getattr(self, f"_{kind}")(question)
        else:
            yield from self._open(question, s)
        yield {"type": "text", "text": f"_{guard.DISCLOSURE}_"}

    def _tool(self, name: str, summary: str, ok: bool = True) -> list[dict[str, Any]]:
        i = uuid.uuid4().hex[:8]
        return [
            {"type": "tool_start", "id": i, "name": name},
            {"type": "tool_result", "id": i, "name": name, "summary": summary, "ok": ok},
        ]

    def _companies(self, question: str, mode: str, s: Session, found: list[Match]) -> Iterator[dict[str, Any]]:
        unsure = [m for m in found if m.others]
        if unsure:
            also = "; ".join(
                f"“{m.phrase}” read as {m.name} ({m.symbol}), could also be {', '.join(m.others)}" for m in unsure
            )
            yield {"type": "status", "text": also}
        ids = list(dict.fromkeys(m.company_id for m in found))
        if wanted := wanted_documents(question):
            for i in ids[:2]:
                for kind in wanted:
                    try:
                        label, nodes = self.digest(i, kind)
                    except LookupError as exc:
                        yield {"type": "text", "text": f"{self.names.symbol[i]}: {exc}."}
                        continue
                    yield from self._tool("summarise_filing", f"{self.names.symbol[i]}: {label}")
                    yield {"type": "text", "text": digest_md(self.names.symbol[i], label, nodes)}
            yield {"type": "sources", "items": [{"kind": "company", "symbol": self.names.symbol[i], "name": self.names.name[i]} for i in ids[:2]]}
            s.ids, s.last = ids, question
            return
        yield {"type": "status", "text": f"Reading {', '.join(self.names.symbol[i] for i in ids)}"}
        ds = self.dossiers(ids, mode)
        for d in ds:
            n = sum(1 for _ in d.facts())
            yield from self._tool(
                "company_dossier",
                f"{d.symbol}: {n} facts, {len(d.quotes())} quotes, accounts to {fmt(d.get('data.quarter'))}",
            )
        about = memo.focus(question)
        passages: list[tuple[str, Any]] = []
        spoken = bool(SEARCH.search(question)) and mode != "summary"
        if spoken:
            for d in ds[:2]:
                topic = self.topic_of(question, found)
                got = [h for h in self.search(d.company_id, topic) if h.matched_by]
                quotes = [h.quote("") for h in got]
                quotes = [replace(q, text=t) for q in quotes if (t := passage(q.text, topic))][:4]
                passages += [(d.symbol, q) for q in quotes]
                yield from self._tool("search_filings", f"{d.symbol}: {len(quotes)} passages for “{topic}”")
        countries = self.countries_other_than_india(question) if any(rx.search(question) for rx, _ in CONCEPTS) else []
        extra = [self.world.dossier(question, countries, self.today)] if countries else []
        outline = mode if mode != "deep_research" else "focused" if about else "deep_research"
        yield from self._write(question, [*ds, *extra], outline, about, s, tuple(passages))
        if passages:
            by = [
                f"**{sym}**\n\n" + "\n\n".join(quote_md(q) for x, q in passages if x == sym)
                for sym in dict.fromkeys(x for x, _ in passages)
            ]
            yield {"type": "text", "text": "## From the filings\n\n" + "\n\n".join(by)}
        for block in memo.answer(ds, question, mode):
            yield {"type": "text", "text": block}
        for d in extra:
            yield {"type": "text", "text": self._sections(d)}
        yield {"type": "sources", "items": [{"kind": "company", "symbol": d.symbol, "name": d.name} for d in ds]}
        s.ids, s.last = ids, question

    def topic_of(self, question: str, found: list[Match]) -> str:
        """What to look for in the filings: the question without the company and the asking words."""
        for m in found:
            question = re.sub(rf"\b{re.escape(m.phrase)}\b(?:'s)?", " ", question, flags=re.I)
        words = [w for w in re.findall(r"[A-Za-z0-9&%-]+", question) if w.lower() not in ASKING]
        return " ".join(words) or "outlook"

    def _write(
        self,
        question: str,
        ds: list[Dossier],
        outline: str,
        about: tuple[str, ...],
        s: Session,
        passages: tuple[Any, ...] = (),
    ) -> Iterator[dict[str, Any]]:
        """Prose by the language model when it is available, affordable and keeps to the facts."""
        if self.llm is None:
            return
        spent = self.llm.spent_month("chat")
        if spent >= self.settings.llm_chat_usd_month:
            yield {
                "type": "status",
                "text": f"This month's chat budget (${self.settings.llm_chat_usd_month:.0f}) is used; answering by rules",
            }
            return
        yield {"type": "status", "text": "Writing the answer"}
        self.llm.spent_run = 0.0  # the run cap is meant for one question here
        text, info = synth.write(self.llm, question, ds, outline, about, s.last, passages)
        if text:
            yield {"type": "text", "text": text}
            left = f"{info['dropped']} sentence(s) removed by the checks; " if info["dropped"] else ""
            yield {"type": "status", "text": f"Written by {info['model']}; {left}every number comes from the database"}
        else:
            yield {"type": "status", "text": f"Answering by rules: {info['why']}"}

    def _sections(self, d: Dossier, names: list[str] | None = None) -> str:
        return md_text(section_md(x, d) for x in d.sections.values() if names is None or x.name in names)

    def _open(self, question: str, s: Session) -> Iterator[dict[str, Any]]:
        """No company and no fixed topic: a screen, country data or the market."""
        macro = any(rx.search(question) for rx, _ in CONCEPTS)
        countries = self.world_countries(question)
        if countries and (macro or not MARKET.search(question)):
            d = self.world.dossier(question, countries, self.today)
            yield from self._tool("country_data", f"{len(d.sections['world'].facts)} values for {', '.join(countries)}")
            yield from self._write(question, [d], "focused", (), s)
            yield {"type": "text", "text": self._sections(d)}
        elif MARKET.search(question):
            yield from self._markets(question, s)
        elif macro:
            d = self.world.dossier(question, ["IND"], self.today)
            yield from self._tool("country_data", f"{len(d.sections['world'].facts)} values for India")
            yield from self._write(question, [d], "focused", (), s)
            yield {"type": "text", "text": self._sections(d)}
        else:
            unknown = self.names.unknown(question)
            miss = f"I don't have a listed company called {', '.join(unknown)}. " if unknown else ""
            yield {
                "type": "text",
                "text": miss + "You can ask about a listed Indian company or compare several, ask for a list by a "
                "measure (“lowest P/E in cement”), the market, this week's ideas, a portfolio's risk, the track record, or a country's data.",
            }

    def _markets(self, question: str, s: Session) -> Iterator[dict[str, Any]]:
        yield {"type": "status", "text": "Reading the market"}
        d = self.market()
        yield from self._tool("market", f"{sum(1 for _ in d.facts())} facts, prices to {fmt(d.as_of)}")
        pick = {"sector": ["sectors", "breadth"], "flow": ["flows"], "fii": ["flows"], "foreign": ["flows"], "breadth": ["breadth"],
                "regime": ["regime", "breadth"], "valuation": ["valuation"], "vix": ["indices", "regime"], "result": ["results"]}  # fmt: skip
        names = [n for w, ns in pick.items() if re.search(w, question, re.I) for n in ns] or [
            "summary",
            "indices",
            "breadth",
            "flows",
        ]
        yield from self._write(question, [d], "focused", (), s)
        yield {"type": "text", "text": self._sections(d, names)}

    def _ideas(self, question: str) -> Iterator[dict[str, Any]]:
        from ideation.agents.facts import Table

        lists = re.search(r"\bavoid|\bworst\b|\blists?\b|\bone year|\b1 ?y|long[- ]term|\bweekly\b", question, re.I)
        if not lists and (today := self.daily()):
            yield from self._today(today)
            return
        pack = self.pack()
        if pack:
            yield from self._week(question, pack)
            return
        x = self.ideas()
        yield from self._tool(
            "ideas", f"{len(x)} names on the lists of {fmt(x['as_of'].iloc[0]) if len(x) else 'no run'}"
        )
        short = bool(re.search(r"tactical|short[- ]term|3 ?m|three months?|quarter", question, re.I))
        avoid = bool(re.search(r"\bavoid|\bsell\b|\bworst\b", question, re.I))
        t = self.base.table
        for h in ("3M", "1Y") if short else ("1Y", "3M"):
            r = x[(x["horizon"] == h) & (x["side"] == ("avoid" if avoid else "long"))].head(15)
            rows = [
                [
                    int(i.rank),
                    i.symbol,
                    t["name"].get(i.company_id),
                    t["industry_group"].get(i.company_id),
                    i.conviction,
                    i.continuity,
                ]
                for i in r.itertuples()
            ]
            title = f"{'Avoid' if avoid else 'Buy'} list, {'one year' if h == '1Y' else 'three months'}"
            yield {"type": "text", "text": table_md(Table("ideas", title, ["Rank", "Symbol", "Company", "Industry group", "Conviction", "Since the last list"], rows,
                   ["n", "text", "text", "text", "text", "text"], x["as_of"].iloc[0] if len(x) else None, "ranking model"))}  # fmt: skip
        yield {
            "type": "text",
            "text": "No tested model has passed the promotion test, so this order is a weak tilt. Ask about any name for its full case.",
        }

    def _today(self, d: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The evening's decisions on the paper book, in the words of the report."""
        from ideation.agents.facts import Table

        rows = d["decisions"]
        yield from self._tool("daily_decisions", f"{len(rows)} decisions as of {d['as_of']}" + (" (draft)" if d["draft"] else ""))
        day = date.fromisoformat(d["as_of"])
        titles = {"EXIT": "Sell all", "TRIM": "Sell some", "ADD": "Buy more", "NEW": "Buy (* the five strongest)", "HOLD": "Hold"}
        for action, title in titles.items():
            t = [[r["symbol"] + (" *" if r["top"] else ""), r["name"], r["group"], r["target"], r["stop"], " ".join(r["reasons"])] for r in rows if r["action"] == action]
            if t:
                yield {"type": "text", "text": table_md(Table("today", title, ["Symbol", "Company", "Industry group", "Part of the book", "Stop", "Why"], t, ["text"] * 6, day, "evening run of the agents"))}
        passed = sum(r["action"] == "WATCH" for r in rows)
        yield {"type": "text", "text": f"{passed} more names rank high but were not bought; the Today page gives each reason. {d['note']} Ask about any name for its full case."}

    def _week(self, question: str, pack: dict[str, Any]) -> Iterator[dict[str, Any]]:
        from ideation.agents.facts import Table

        ds = pack["decisions"]
        yield from self._tool("weekly_pack", f"{len(ds)} decisions as of {pack['as_of']}" + (" (draft)" if pack["draft"] else ""))
        short = bool(re.search(r"tactical|short[- ]term|3 ?m|three months?|quarter", question, re.I))
        want = ("AVOID",) if re.search(r"\bavoid|\bsell\b|\bworst\b", question, re.I) else ("NEW", "HOLD", "WATCH")
        day = date.fromisoformat(pack["as_of"])
        for h in ("3M", "1Y") if short else ("1Y", "3M"):
            for action in want:
                rows = [[d["symbol"], d["name"], d["cells"][3], d["cells"][4], " ".join(d["reasons"])] for d in ds if d["horizon"] == h and d.get("list", d["action"]) == action]
                if rows:
                    title = f"{ {'NEW': 'New', 'HOLD': 'Kept', 'WATCH': 'Watched', 'AVOID': 'Avoid'}[action] }, {'one year' if h == '1Y' else 'three months'}"
                    yield {"type": "text", "text": table_md(Table("week", title, ["Symbol", "Company", "Industry group", "Evidence", "Why"], rows, ["text"] * 5, day, "weekly pack"))}
        yield {"type": "text", "text": pack["model_note"] + " Ask about any name for its full case."}

    def _risk(self, question: str) -> Iterator[dict[str, Any]]:
        capital = capital_in(question)
        d = self.risk(capital)
        yield from self._tool("portfolio_risk", d.name)
        yield {"type": "text", "text": self._sections(d)}

    def _record(self, question: str) -> Iterator[dict[str, Any]]:
        yield from self._tool("track_record", "the append-only ledger")
        yield {"type": "text", "text": self.record()}

    def _hours(self, question: str) -> Iterator[dict[str, Any]]:
        from zoneinfo import ZoneInfo

        from ideation.tools.market_hours import status

        yield {"type": "text", "text": describe(status(datetime.now(UTC).astimezone(ZoneInfo("Asia/Kolkata"))))}

    def _tax(self, question: str) -> Iterator[dict[str, Any]]:
        yield {"type": "text", "text": "Tax on listed shares depends on each purchase: its date, cost and quantity. Use the tax calculator "
               "(`ideation tax lots.json`, or the Portfolio page of the viewer), which applies the current rates, the yearly exemption, the 2018 "
               "cost rule and set-off of losses."}  # fmt: skip

    def dossier_md(self, symbol: str, mode: str = "deep_research") -> str:
        m = self.names.one(symbol)
        if m is None:
            raise LookupError(f"no listed company matches {symbol!r}")
        return dossier_md(self.dossiers([m.company_id], mode)[0])


def describe(st: Any) -> str:
    when = f" Next open: {st.next_open:%a %d %b %Y, %H:%M} India time." if st.next_open else ""
    return f"{st.reason}.{when}".replace("..", ".")
