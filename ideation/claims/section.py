# ruff: noqa: E501
"""The ``filings`` section of a company's dossier, built from its latest calls, presentations and annual reports.

``read(text_path)`` returns numbered pages ``(pdf page, text)``. Per-document results are cached by file hash and
extractor version, so a weekly run reads only new files; nothing that depends on ``as_of`` or on reported results is
cached.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ideation.agents.facts import Gap, Quote, Section, Table, is_missing
from ideation.claims import annual, presentation, storyline
from ideation.claims import changes as C
from ideation.claims import guidance as G
from ideation.claims import llm as L
from ideation.claims import promises as P
from ideation.claims import record as R
from ideation.claims import topics as T
from ideation.claims.pages import PageIndex, Pages
from ideation.claims.speakers import split_turns
from ideation.text import clean

EXTRACT_VERSION = "claims-2"
"""Bump when any extraction rule changes: it is part of the cache key."""
CALLS, DECKS, REPORTS = 4, 2, 2
STALE_DAYS = 275
REPORT_STALE_DAYS = 640
DEFLECTIONS_HIGH, DEFLECTION_SHARE = 3, 0.15
Read = Callable[[str], Pages]


@dataclass(frozen=True)
class Doc:
    doc_type: str
    path: str
    sha: str
    doc_date: date | None
    fiscal_year: int | None
    label: str
    chars: int

    @property
    def period(self) -> str:
        return self.label or (f"FY{self.fiscal_year % 100:02d}" if self.fiscal_year else "undated")


def _date(v: Any) -> date | None:
    if is_missing(v):
        return None
    return v.date() if hasattr(v, "date") else v


def select(docs: Any, doc_type: str, as_of: date) -> list[Doc]:
    """This company's documents of one type that existed on ``as_of``, newest first, one per file and per month
    (annual reports: per fiscal year), the fullest copy winning."""
    rows = docs.to_dict("records") if hasattr(docs, "to_dict") else list(docs)
    out: list[Doc] = []
    for r in rows:
        if r.get("doc_type") != doc_type or is_missing(r.get("text_path")):
            continue
        day, fy = _date(r.get("doc_date")), r.get("fiscal_year")
        fy = None if is_missing(fy) else int(fy)
        if doc_type == "annual_report":
            # the catalog gives no date; a report cannot exist before the month after its year ends
            if fy is None or date(fy, 5, 1) > as_of:
                continue
        elif day is None or day > as_of:
            continue
        chars = r.get("char_count")
        out.append(
            Doc(
                doc_type,
                str(r["text_path"]),
                "" if is_missing(r.get("pdf_sha256")) else str(r["pdf_sha256"]),
                day,
                fy,
                "" if is_missing(r.get("period_label")) else str(r["period_label"]),
                0 if is_missing(chars) else int(chars),
            )
        )

    def when(d: Doc) -> tuple[int, int]:
        return (d.fiscal_year, 0) if doc_type == "annual_report" else (d.doc_date.year, d.doc_date.month)

    out.sort(key=lambda d: (when(d), d.chars, d.sha, d.path), reverse=True)
    seen: set[Any] = set()
    keep = []
    for d in out:
        if when(d) not in seen and (not d.sha or d.sha not in seen):
            seen |= {when(d), d.sha}
            keep.append(d)
    return keep


# ── cache ────────────────────────────────────────────────────────────────────────────────────────────────────
def _cached(cache_dir: Path | None, doc: Doc, variant: str, make: Callable[[], tuple[dict, bool]]) -> dict[str, Any]:
    if cache_dir is None:
        return json.loads(json.dumps(make()[0]))
    ident = "|".join([doc.sha or doc.path, doc.doc_type, str(doc.doc_date), EXTRACT_VERSION, variant])
    path = Path(cache_dir) / "claims" / f"{hashlib.sha256(ident.encode()).hexdigest()[:32]}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    data, keep = make()
    text = json.dumps(data, ensure_ascii=False)
    if keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return json.loads(text)


# ── one document ─────────────────────────────────────────────────────────────────────────────────────────────
class _Verifier:
    """Every quote goes through the page index; one that is not found is dropped and counted."""

    def __init__(self, pages: Pages) -> None:
        self.index = PageIndex(pages)
        self.dropped = 0

    def __call__(self, topic: str, text: str, page: int, speaker: str = "") -> dict[str, Any] | None:
        found = self.index.find(text, page)
        if found is None:
            self.dropped += 1
            return None
        return {"topic": topic, "text": text, "page": found, "speaker": speaker}


def _call_period(pages: Pages, doc: Doc) -> tuple[str, date]:
    end, _ = clean.parse_q_end("\n".join(t for _, t in pages[:3]), doc.label, doc.doc_date)
    fy = G.current_fy(end)
    return f"Q{((end.month - 4) % 12) // 3 + 1} FY{fy % 100:02d}", end


def read_call(pages: Pages, doc: Doc, label: str = "", llm: Any = None) -> tuple[dict[str, Any], bool]:
    """One transcript reduced to quotes, guidance and what a comparison needs. The flag says whether to cache."""
    period, q_end = _call_period(pages, doc)
    turns = split_turns(pages)
    sents = T.management_sentences(turns)
    kind = T.sector_kind("\n".join(t.text for t in turns), label)
    check = _Verifier(pages)
    picked = T.pick(sents, kind)
    found = G.extract(sents, doc.doc_date, lambda s, topic: (s, topic))
    records = [(g, g.quote[0]) for g in found]
    keep = True
    if llm is not None and sents:
        extra = L.read_call(llm, sents, check.index, kind, doc.doc_date)
        if extra is None:
            keep = False  # ask again next time
        else:
            have = {s.text for _, s in picked}
            picked += [(t, s) for t, s in extra[0] if s.text not in have]
            keys = {g.key for g, _ in records}
            records += [(g, s) for g, s in extra[1] if g.key not in keys]
            check.dropped += extra[2]
    quotes = [q for topic, s in picked if (q := check(topic, s.text, s.page, s.speaker))]
    guidance = []
    for g, s in records:
        if q := check(f"guidance_{g.metric}", s.text, s.page, s.speaker):
            row = asdict(g)
            row["quote"] = q
            guidance.append(row)
    asked, put_off, example = C.deflections(turns)
    data = {
        "period": period,
        "q_end": q_end.isoformat(),
        "kind": kind,
        "n_management": len(sents),
        "quotes": quotes,
        "guidance": guidance,
        "talk": asdict(
            C.Talk(
                C.tone([t.text for t in turns if t.role == "management" and not t.qa]),
                C.tone([t.text for t in turns if t.role == "management" and t.qa]),
                T.mention_rates(sents, kind),
                asked,
                put_off,
            )
        ),
        "deflection": check("deflection", *example) if example else None,
        "dropped": check.dropped,
    }
    return data, keep


def _read_deck(pages: Pages) -> tuple[dict[str, Any], bool]:
    check = _Verifier(pages)
    quotes = [q for topic, text, n in presentation.highlights(pages) if (q := check(topic, text, n))]
    return {"quotes": quotes, "dropped": check.dropped}, True


def _read_report(pages: Pages, year: int | None) -> tuple[dict[str, Any], bool]:
    data = annual.read_report(pages, year)
    check = _Verifier(pages)
    for key, topic in (("quote", "auditor_opinion"), ("eom_quote", "emphasis_of_matter"), ("gc_quote", "going_concern"), ("resigned", "auditor_resignation")):  # fmt: skip
        data[key] = check(topic, *data[key]) if data[key] else None
    data["view"] = [q for topic, text, n in data["view"] if (q := check(topic, text, n))]
    data["dropped"] = check.dropped
    return data, True


def _quote(raw: dict[str, Any], doc: Doc, period: str) -> Quote:
    return Quote(raw["topic"], raw["text"], doc.doc_type, period, raw["page"], doc.doc_date, doc.path, doc.sha, raw["speaker"])  # fmt: skip


def _load(docs: list[Doc], want: int, read: Read, make: Callable, cache_dir: Path | None, variant: str,
          gaps: list[Gap], same: Callable[[dict], Any] | None = None) -> list[tuple[Doc, dict[str, Any]]]:  # fmt: skip
    """Read the newest ``want`` documents; an unreadable file becomes a Gap, a second copy of one quarter is skipped."""
    out: list[tuple[Doc, dict[str, Any]]] = []
    seen: set[Any] = set()
    failed: list[Doc] = []
    for doc in docs:
        if len(out) >= want:
            break
        try:
            data = _cached(cache_dir, doc, variant, lambda d=doc: make(read(d.path), d))
        except (OSError, ValueError):
            failed.append(doc)
            continue
        mark = same(data) if same else None
        if mark is not None and mark in seen:
            continue
        seen.add(mark)
        out.append((doc, data))
    if failed:
        kind = failed[0].doc_type
        names = ", ".join(d.period for d in failed[:3])
        gaps.append(Gap(f"filings.unreadable_{kind}", f"Unreadable {kind.replace('_', ' ')} files", f"{len(failed)} could not be read ({names})"))  # fmt: skip
    return out


def _guidance(data: dict[str, Any], doc: Doc) -> list[G.Guidance]:
    return [G.Guidance(**{**r, "quote": _quote(r["quote"], doc, data["period"])}) for r in data["guidance"]]


def _calls(docs: Any, read: Read, as_of: date, cache_dir: Path | None, label: str, llm: Any,
           gaps: list[Gap], want: int = CALLS) -> list[tuple[Doc, dict[str, Any]]]:  # fmt: skip
    variant = f"call|{label}|{'+'.join(p.model for p in llm.providers) if llm else 'rules'}"
    return _load(
        select(docs, "concall_transcript", as_of), want, read, lambda p, d: read_call(p, d, label, llm), cache_dir,
        variant, gaps, same=lambda d: d["q_end"],
    )  # fmt: skip


def _label_of(company: Any) -> str:
    if company is None or isinstance(company, str):
        return company or ""
    get = company.get if hasattr(company, "get") else lambda k: getattr(company, k, None)
    return " ".join(str(v) for k in ("industry", "sub_industry", "industry_group") if (v := get(k)) and not is_missing(v))  # fmt: skip


# ── the section ──────────────────────────────────────────────────────────────────────────────────────────────
def _history(docs: Any, read: Read, as_of: date, cache_dir: Path | None, label: str, gaps: list[Gap]) -> tuple[list, list]:
    """About three years of calls and presentations, reduced to promises and to what was reported done. Rules only: a
    language model's reading would cost money for each old call."""
    since = as_of - timedelta(days=int(R.MONTHS * 30.5))

    def newest(kind: str) -> list[Doc]:
        return [d for d in select(docs, kind, as_of) if d.doc_date >= since]

    def call(pages: Pages, d: Doc) -> tuple[dict[str, Any], bool]:
        period, end = _call_period(pages, d)
        check = _Verifier(pages)
        data = R.read_call(pages, d.doc_date, label, check)
        return {"period": period, "q_end": end.isoformat(), **data, "dropped": check.dropped}, True

    def deck(pages: Pages, d: Doc) -> tuple[dict[str, Any], bool]:
        return R.read_deck(pages, d.doc_date, _Verifier(pages)), True

    calls = _load(newest("concall_transcript"), R.CALLS, read, call, cache_dir, f"{R.VERSION}|call|{label}", gaps, same=lambda d: d["q_end"])  # fmt: skip
    decks = _load(newest("concall_ppt"), R.DECKS, read, deck, cache_dir, f"{R.VERSION}|deck", gaps)
    return calls, decks


def _transcripts(s: Section, calls: list, docs: Any, as_of: date, actuals: Any, features: Any, history: tuple[list, list], news: Any) -> int:  # fmt: skip
    listed = select(docs, "concall_transcript", as_of)
    s.add("calls_listed", "Earnings call transcripts on file", len(listed), "n", as_of)
    if not calls:
        s.gaps.append(Gap("filings.last_call", "Latest earnings call", "no transcript on file" if not listed else "no readable transcript"))  # fmt: skip
        for key, label in (("tone_worse", "Tone against the previous call"), ("guidance_cut", "Guidance against the previous call"), (R.CHECK, "Record of keeping promises"), ("deflections_high", "Questions put off")):  # fmt: skip
            s.check(key, label, "unknown", weight=2)
        return 0
    doc, now = calls[0]
    age = (as_of - doc.doc_date).days
    s.add("last_call_period", "Latest call discussed", now["period"], "text", doc.doc_date)
    s.add("last_call_date", "Latest call transcript dated", doc.doc_date, "date", doc.doc_date)
    if age > STALE_DAYS:
        s.gaps.append(
            Gap("filings.recent_call", "Recent earnings call", "no transcript published in the last 9 months")
        )
    if not now["n_management"]:
        s.gaps.append(Gap("filings.call_speakers", "Management remarks", "speakers could not be told apart in the latest transcript"))  # fmt: skip
    s.quotes += [_quote(q, doc, now["period"]) for q in now["quotes"]]
    current = _guidance(now, doc)
    before = calls[1] if len(calls) > 1 else None
    if before:
        current = G.compare(current, _guidance(before[1], before[0]))
    s.add("guidance_count", "Numeric guidance records in the latest call", len(current), "n", doc.doc_date)
    _changes(s, calls, current, features)
    _delivery(s, calls, current, actuals, history, news, as_of)
    _deflections(s, doc, now)
    return now["dropped"] + sum(d["dropped"] for _, d in calls[1:])


def _tones(doc: Doc, data: dict[str, Any], features: Any) -> tuple[float | None, float | None]:
    """The feature pipeline's tone for this file when it has one, else our own on management's words only."""
    if features is not None and doc.sha and len(features):
        hit = features[features["pdf_sha256"] == doc.sha]
        if len(hit) and {"prep_tone_net", "qa_tone_net"} <= set(hit.columns):
            row = hit.iloc[0]
            return tuple(None if is_missing(row[c]) else float(row[c]) for c in ("prep_tone_net", "qa_tone_net"))
    return data["talk"]["tone_prepared"], data["talk"]["tone_qa"]


def _changes(s: Section, calls: list, current: list[G.Guidance], features: Any) -> None:
    if len(calls) < 2:
        s.gaps.append(Gap("filings.previous_call", "Change since the previous call", "only one transcript on file"))
        s.check("tone_worse", "Tone against the previous call", "unknown")
        s.check("guidance_cut", "Guidance against the previous call", "unknown", weight=3)
        return
    (doc, now), (old_doc, old) = calls[0], calls[1]
    s.add("previous_call_period", "Previous call discussed", old["period"], "text", old_doc.doc_date)
    talks = []
    for d, data in ((doc, now), (old_doc, old)):
        prep, qa = _tones(d, data, features)
        talks.append(C.Talk(prep, qa, data["talk"]["rates"], data["talk"]["questions"], data["talk"]["deflections"]))
    moved = C.compare_talk(talks[0], talks[1], current)
    s.add("tone_change_prepared", "Change in net tone, prepared remarks", moved.tone_prepared, "ratio+", doc.doc_date, reason="too little prepared speech in one of the two calls")  # fmt: skip
    s.add("tone_change_qa", "Change in net tone, answers to questions", moved.tone_qa, "ratio+", doc.doc_date, reason="too little question time in one of the two calls")  # fmt: skip
    steps = [v for v in (moved.tone_prepared, moved.tone_qa) if v is not None]
    status = "unknown" if not steps else "bad" if min(steps) <= -C.TONE_STEP else "good" if min(steps) >= C.TONE_STEP else "neutral"  # fmt: skip
    s.check("tone_worse", "Tone against the previous call", status)
    if moved.appeared:
        s.add("topics_new", "Topics that appeared since the previous call", ", ".join(moved.appeared).replace("_", " "), "text", doc.doc_date)  # fmt: skip
        s.say("Management now talks about {filings.topics_new}, which the previous call did not.")
    if moved.disappeared:
        s.add("topics_dropped", "Topics that dropped out since the previous call", ", ".join(moved.disappeared).replace("_", " "), "text", doc.doc_date)  # fmt: skip
        s.say("The latest call no longer discusses {filings.topics_dropped}.")
    s.add("guidance_raised", "Guidance figures raised since the previous call", len(moved.raised), "n", doc.doc_date)
    s.add("guidance_lowered", "Guidance figures cut since the previous call", len(moved.cut), "n", doc.doc_date)
    compared = [g for g in current if g.direction != G.NEW]
    if moved.cut:
        s.add("guidance_cut_names", "Guidance cut", ", ".join(g.metric.replace("_", " ") for g in moved.cut), "text", doc.doc_date)  # fmt: skip
        s.check("guidance_cut", "Guidance against the previous call", "bad", "Management cut its guidance for {filings.guidance_cut_names}.", 3)  # fmt: skip
    else:
        status = "good" if moved.raised else "neutral" if compared else "unknown"
        s.check("guidance_cut", "Guidance against the previous call", status, weight=3)


def _delivery(s: Section, calls: list, current: list[G.Guidance], actuals: Any, history: tuple[list, list], news: Any, as_of: date) -> None:  # fmt: skip
    """What was promised on about three years of calls, and what came of it."""
    old, decks = history
    told = [(doc.doc_date, data["period"], _guidance(data, doc)) for doc, data in old]
    told += [(calls[0][0].doc_date, calls[0][1]["period"], current)]
    sources = [R.source(doc, data, data["period"]) for doc, data in old] + [R.source(doc, data, doc.period) for doc, data in decks]  # fmt: skip
    trails = P.follow([*sources, *R.announcements(news, as_of)], as_of)
    read = [(doc.doc_date, data["period"]) for doc, data in old] or [(calls[0][0].doc_date, calls[0][1]["period"])]
    R.write(s, R.figures(told, actuals), trails, read, {g.key: g.direction for g in current})
    s.quotes += [g.quote for g in current] + R.proofs(trails)
    past = [data for _, data in old]
    for key, label, found, text in (
        ("topics_gone", "Topics stressed for years and now hardly mentioned", [t.replace("_", " ") for t in storyline.dropped_topics(past)],
         "Management used to stress {filings.topics_gone} and has hardly mentioned it on the last four calls."),
        ("subjects_gone", "Names raised on several earlier calls and not on the last four", storyline.dropped_subjects(past),
         "Several earlier calls dwelt on {filings.subjects_gone}, which the last four do not mention."),
    ):  # fmt: skip
        if found:
            s.add(key, label, ", ".join(found), "text", calls[0][0].doc_date)
            s.say(text)


def _deflections(s: Section, doc: Doc, now: dict[str, Any]) -> None:
    asked, put_off = now["talk"]["questions"], now["talk"]["deflections"]
    if not asked:
        s.check("deflections_high", "Questions put off", "unknown")
        return
    s.add("questions", "Questions asked in the latest call", asked, "n", doc.doc_date)
    s.add("deflections", "Answers that put the question off", put_off, "n", doc.doc_date)
    high = put_off >= DEFLECTIONS_HIGH and put_off / asked >= DEFLECTION_SHARE
    text = "Management put off {filings.deflections} of {filings.questions} questions."
    s.check("deflections_high", "Questions put off", "bad" if high else "neutral", text if put_off else "")
    if now["deflection"]:
        s.quotes.append(_quote(now["deflection"], doc, now["period"]))


def _annual(s: Section, reports: list, listed: list[Doc], as_of: date, features: Any) -> int:
    checks = (("auditor_modified", "Auditor's opinion", 3), ("going_concern", "Going concern", 3), ("auditor_resigned", "Auditor resignation", 2), ("auditor_emphasis", "Emphasis of matter", 1))  # fmt: skip
    if not reports:
        s.gaps.append(Gap("filings.annual_report", "Latest annual report", "no annual report on file" if not listed else "no readable annual report"))  # fmt: skip
        for key, label, weight in checks:
            s.check(key, label, "unknown", weight=weight)
        return 0
    doc, data = reports[0]
    year = f"FY{doc.fiscal_year % 100:02d}"
    s.add("annual_report_year", "Latest annual report read", year, "text")
    if (as_of - date(doc.fiscal_year, 3, 31)).days > REPORT_STALE_DAYS:
        s.gaps.append(Gap("filings.recent_annual_report", "Recent annual report", "the latest report on file is more than a year old"))  # fmt: skip
    modified = data["opinion"] not in (None, annual.UNMODIFIED)
    s.add("auditor_opinion", "Auditor's opinion", data["opinion"], "text", reason="the auditor's opinion sentence was not found")  # fmt: skip
    status = "unknown" if data["opinion"] is None else "bad" if modified else "good"
    s.check("auditor_modified", "Auditor's opinion", status, "The auditor's opinion is {filings.auditor_opinion}.", 3)
    if data["opinion"] is None:
        for key, label, weight in checks[1:2] + checks[3:]:
            s.check(key, label, "unknown", weight=weight)
    else:
        s.check("going_concern", "Going concern", "bad" if data["going_concern"] else "good", weight=3)
        s.check("auditor_emphasis", "Emphasis of matter", "neutral" if data["eom"] else "good")
    s.add("key_audit_matters", "Key audit matters recognised", data["kam"], "n", reason="their headings could not be read")  # fmt: skip
    if data["kam_titles"]:
        s.tables.append(Table("key_audit_matters", "Key audit matters", ["Heading"], [[t] for t in data["kam_titles"]], source=f"annual report {year}"))  # fmt: skip
    for key, label in (
        ("related_party", "Related-party note pages"),
        ("contingent", "Contingent liability note pages"),
    ):
        pages = data["notes"].get(key)
        s.add(
            f"{key}_pages", label, ", ".join(map(str, pages)) if pages else None, "text", reason="no note heading found"
        )
    s.check("auditor_resigned", "Auditor resignation", "bad" if data["resigned"] else "neutral", weight=2)
    if features is not None and doc.sha and len(features):
        hit = features[features["pdf_sha256"] == doc.sha]
        if len(hit) and "mda_tone_net" in hit.columns:
            s.add("mda_tone", "Net tone of the management discussion", hit.iloc[0]["mda_tone_net"], "ratio+")
    for raw in (data["quote"], data["eom_quote"], data["gc_quote"], data["resigned"], *data["view"]):
        if raw:
            s.quotes.append(_quote(raw, doc, year))
    return data["dropped"]


def build_filings(docs: Any, read: Read, as_of: date, actuals: Any = None, features: Any = None,
                  annual_features: Any = None, llm: Any = None, cache_dir: Path | None = None,
                  company: Any = None, announcements: Any = None) -> Section:  # fmt: skip
    """One company's ``filings`` section. ``docs``: its rows of ``AGENT_DOCUMENTS``; ``company``: its industry labels;
    ``announcements``: its rows of ``AGENT_ANNOUNCEMENTS``."""
    s = Section("filings", "What the company's filings say")
    label = _label_of(company)
    calls = _calls(docs, read, as_of, cache_dir, label, llm, s.gaps)
    decks = _load(
        select(docs, "concall_ppt", as_of), DECKS, read, lambda p, d: _read_deck(p), cache_dir, "deck", s.gaps
    )
    reports = _load(
        select(docs, "annual_report", as_of), REPORTS, read, lambda p, d: _read_report(p, d.fiscal_year), cache_dir, "annual", s.gaps,
    )  # fmt: skip
    more: list[Gap] = []
    history = _history(docs, read, as_of, cache_dir, label, more) if calls else ([], [])
    s.gaps += [g for g in more if g.key not in {x.key for x in s.gaps}]
    dropped = _transcripts(s, calls, docs, as_of, actuals, features, history, announcements)
    dropped += _annual(s, reports, select(docs, "annual_report", as_of), as_of, annual_features)
    if decks:
        doc, data = decks[0]
        s.add("presentation_date", "Latest investor presentation dated", doc.doc_date, "date", doc.doc_date)
        if (as_of - doc.doc_date).days > STALE_DAYS:
            s.gaps.append(Gap("filings.recent_presentation", "Recent presentation", "no presentation published in the last 9 months"))  # fmt: skip
        s.quotes += [_quote(q, doc, doc.period) for q in data["quotes"]]
        dropped += data["dropped"]
    else:
        s.gaps.append(Gap("filings.presentation", "Latest investor presentation", "no readable presentation on file"))
    s.add("quotes_dropped", "Extracted quotes not found on their page and dropped", dropped, "n", as_of)
    s.quotes = list(dict.fromkeys(s.quotes))
    return s


def peer_talk(docs: Any, read: Read, as_of: date, topics: list[str], cache_dir: Path | None = None,
              company: Any = None) -> list[Quote]:  # fmt: skip
    """The one best sentence per topic from a competitor's latest call (none if it is more than 9 months old)."""
    calls = _calls(docs, read, as_of, cache_dir, _label_of(company), None, [], want=1)
    if not calls or (as_of - calls[0][0].doc_date) > timedelta(days=STALE_DAYS):
        return []
    doc, data = calls[0]
    best: dict[str, Quote] = {}
    for q in data["quotes"]:
        if q["topic"] in topics:
            best.setdefault(q["topic"], _quote(q, doc, data["period"]))
    return [best[t] for t in topics if t in best]
