# ruff: noqa: E501
"""Dated promises, what later filings say of them, and the record made of both. Every sentence is invented."""

from datetime import date

import pandas as pd
import pytest

from ideation.agents.facts import Quote, Section
from ideation.agents.filings import WORDS, tidy
from ideation.claims import backfill, figures, section, storyline
from ideation.claims import guidance as G
from ideation.claims import promises as P
from ideation.claims import record as R
from ideation.claims import when as W
from ideation.claims.topics import Sentence

FILLER = "The plant team spoke about the lines and the facility and demand for widgets at some length today."


def said(*texts: str) -> list[Sentence]:
    return [Sentence(t, 5, "Arun Vellore", False) for t in texts]


def call(day: date, *texts: str, n: int = 100) -> P.Source:
    sents = said(*texts, FILLER)
    return P.Source(day, f"{day:%b %Y}", "concall_transcript", n, P.read_promises(sents, day), P.read_events(sents, day), P.vocabulary(sents))


def follow(*sources: P.Source, on=date(2026, 9, 1)) -> P.Trail:
    (trail,) = P.follow(sources, on)
    return trail


PROMISE = "Our new kiln at Quillonpur will be commissioned by September 2025."
FIRST = date(2025, 2, 10)


# ── dates ────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("text", "first", "last"),
    [
        ("by Q3 FY26", date(2025, 10, 1), date(2025, 12, 31)),
        ("by Q2FY27", date(2026, 7, 1), date(2026, 9, 30)),
        ("in H2 FY26", date(2025, 10, 1), date(2026, 3, 31)),
        ("in FY2025-26", date(2025, 4, 1), date(2026, 3, 31)),
        ("by December 2025", date(2025, 12, 1), date(2025, 12, 31)),
        ("in the last quarter of this calendar year", date(2025, 10, 1), date(2025, 12, 31)),
    ],
)
def test_a_spoken_date_becomes_a_span(text, first, last):
    (w,) = W.find(f"It will be ready {text}.", date(2025, 4, 25))
    assert (w.first, w.last) == (first, last)


def test_this_year_gets_the_wider_reading():
    (w,) = W.find("It will be ready this year.", date(2025, 5, 10))
    assert w.last == date(2026, 3, 31)


# ── what counts as a promise ─────────────────────────────────────────────────────────────────────────────────
def test_a_dated_milestone_is_read_with_its_page_and_speaker():
    (p,) = P.read_promises(said(PROMISE, FILLER), FIRST)
    assert (p.topic, p.page, p.speaker, p.last) == (P.COMMISSION, 5, "Arun Vellore", date(2025, 9, 30))
    assert p.thing.names == ("quillonpur",) and p.text == PROMISE


@pytest.mark.parametrize(
    "text",
    [
        "Our new kiln at Quillonpur may be commissioned by September 2025.",
        "If demand holds, our new kiln at Quillonpur will be commissioned by September 2025.",
        "The government will commission the Quillonpur power line by September 2025.",
        "Our new kiln at Quillonpur will be commissioned as soon as we can.",
        "You said that the kiln at Quillonpur will be commissioned by September 2025.",
        "Trial runs of the kiln at Quillonpur will be completed by September 2025.",
        "We will launch the Zephyrine range of widgets in September 2025.",
    ],
)
def test_hedges_third_parties_undated_and_trial_statements_are_not_promises(text):
    assert P.read_promises(said(text, FILLER), FIRST) == []


def test_two_plants_in_one_sentence_are_two_promises():
    got = P.read_promises(said("The Quillonpur and Vellorgaon plants will be commissioned by September 2025.", FILLER), FIRST)
    assert sorted(p.thing.names for p in got) == [("quillonpur",), ("vellorgaon",)]


# ── what became of it ────────────────────────────────────────────────────────────────────────────────────────
def test_delivered_needs_a_later_sentence_that_says_so():
    t = follow(call(FIRST, PROMISE), call(date(2025, 11, 5), "We have successfully commissioned the new kiln at Quillonpur in September 2025."))
    assert t.status == P.DELIVERED and "successfully commissioned" in t.proof[1].text and t.proof[1].page == 5


def test_the_same_promise_with_a_later_date_is_delayed():
    t = follow(call(FIRST, PROMISE), call(date(2025, 11, 5), "The new kiln at Quillonpur will be commissioned by June 2026."), on=date(2025, 12, 1))
    assert t.status == P.DELAYED and len(t.revised) == 1 and "June 2026" in t.proof[1].text


def test_a_slip_of_a_single_period_is_a_delay():
    old, new = "Our new kiln at Quillonpur will be commissioned in FY26.", "Our new kiln at Quillonpur will be commissioned in FY27."
    assert follow(call(FIRST, old), call(date(2026, 2, 5), new), on=date(2026, 3, 1)).status == P.DELAYED


def test_done_in_the_month_after_is_late_and_a_date_in_the_next_clause_counts():
    april = call(date(2025, 11, 5), "We commissioned the new kiln at Quillonpur, which went for commercial operation on 14th October 2025.")
    assert follow(call(FIRST, PROMISE), april).status == P.LATE
    vague = call(date(2025, 11, 5), "We have commissioned the new kiln at Quillonpur this quarter.")
    assert follow(call(FIRST, PROMISE), vague).status in (P.DELIVERED, P.UNTIMED)


def test_work_on_the_promised_plant_named_beside_another_that_is_done():
    text = "The new clinker kiln was successfully commissioned in September, while work on a similar unit in Quillonpur is progressing."
    first = "Our new clinker kiln at Quillonpur will be commissioned by September 2025."
    assert follow(call(FIRST, first), call(date(2025, 11, 5), text)).status == P.MENTIONED


@pytest.mark.parametrize(
    "text",
    [
        "Once the ramp is built and the new kiln at Quillonpur is commissioned, which is expected in March, we will grow.",
        "The new kiln at Quillonpur has a capacity of 400 tons and we have commissioned the first 200 tons.",
        "There was a slight delay in starting the kiln at Quillonpur.",
    ],
)
def test_conditions_parts_and_vague_delays_settle_nothing(text):
    assert P.read_events(said(text, FILLER), date(2025, 11, 5)) == []


def test_a_past_quarter_without_a_year_is_the_last_one():
    (e,) = P.read_events(said("We successfully commissioned the new kiln at Quillonpur in Q1.", FILLER), date(2025, 8, 5))
    assert (e.first, e.last) == (date(2025, 4, 1), date(2025, 6, 30))


def test_done_after_a_delay_is_delivered_late():
    t = follow(
        call(FIRST, PROMISE),
        call(date(2025, 11, 5), "The new kiln at Quillonpur will be commissioned by June 2026."),
        call(date(2026, 8, 5), "We have commissioned the new kiln at Quillonpur in July 2026."),
    )
    assert t.status == P.LATE


def test_silence_is_no_later_mention_and_a_mention_is_not_a_result():
    assert follow(call(FIRST, PROMISE), call(date(2025, 11, 5), FILLER)).status == P.SILENT
    spoke = call(date(2025, 11, 5), "Work at Quillonpur keeps the engineering team very busy at present.")
    assert follow(call(FIRST, PROMISE), spoke).status == P.MENTIONED


def test_a_name_in_a_later_slide_table_is_not_silence():
    deck = P.Source(date(2025, 11, 6), "Nov 2025", "concall_ppt", 0, heard=frozenset(P.every_word(["Quillonpur | 35 | Dec-25"])))
    assert follow(call(FIRST, PROMISE), call(date(2025, 11, 5), FILLER), deck).status == P.MENTIONED


def test_not_due_and_no_later_call_are_told_apart():
    assert follow(call(FIRST, PROMISE), on=date(2025, 8, 1)).status == P.NOT_DUE
    assert follow(call(FIRST, PROMISE)).status == P.NO_CALL
    assert follow(call(FIRST, PROMISE), call(date(2025, 11, 5), FILLER, n=3)).status == P.NO_CALL


def test_another_plant_or_another_phase_settles_nothing():
    other = call(date(2025, 11, 5), "We have successfully commissioned the new kiln at Vellorgaon in September 2025.")
    assert follow(call(FIRST, PROMISE), other).status == P.SILENT
    first = "Phase 2 of our Quillonpur plant will be commissioned by September 2025."
    done = "We have successfully commissioned Phase 1 of our Quillonpur plant in September 2025."
    assert follow(call(FIRST, first), call(date(2025, 11, 5), done)).status not in (P.DELIVERED, P.UNTIMED, P.LATE)


def test_nothing_later_than_the_date_asked_about_is_used():
    done = call(date(2025, 11, 5), "We have successfully commissioned the new kiln at Quillonpur in September 2025.")
    assert follow(call(FIRST, PROMISE), done, on=date(2025, 10, 15)).status == P.NO_CALL


def test_debt_free_said_and_reached():
    t = follow(call(FIRST, "We will become net debt free by September 2025."), call(date(2025, 11, 5), "I am glad that we have become net debt free."))
    assert (t.promise.topic, t.status) == (P.DEBT, P.DELIVERED)


def test_being_on_the_way_to_debt_free_is_not_being_debt_free():
    text = "Our balance sheet remains strong, and we are on well track to become debt-free by FY27."
    assert P.read_events(said(text, FILLER), date(2025, 11, 5)) == []
    assert P.read_events(said("I am happy that we have now become net debt free.", FILLER), date(2025, 11, 5))


def test_an_exchange_headline_can_settle_a_promise_and_bad_rows_are_skipped():
    rows = pd.DataFrame({
        "title": ["Announcement under Reg 30 - Commissioning of new kiln at Quillonpur", None, "Board meeting", "Commissioning of kiln at Quillonpur"],
        "period_label": ["2025-09-20", "2025-09-20", "2025-09-21", float("nan")],
    })
    news = R.announcements(rows, date(2026, 9, 1))
    assert len(news) == 1
    t = follow(call(FIRST, PROMISE), *news)
    assert t.status == P.DELIVERED and R.cite(*[t.proof[0], t.proof[1].page]).startswith("exchange announcement")
    assert R.announcements(None, date(2026, 9, 1)) == []


def test_promises_and_events_survive_the_cache():
    (p,) = P.read_promises(said(PROMISE, FILLER), FIRST)
    raw = P.pack(p)
    raw["thing"] = {k: list(v) if isinstance(v, tuple) else v for k, v in raw["thing"].items()}
    assert P.unpack(P.Promise, raw) == p


# ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────
def results(**cols) -> dict:
    return {"a": pd.DataFrame(cols, index=[date(2025, 3, 31), date(2026, 3, 31)]), "q": pd.DataFrame()}


def outcome(text: str, **cols) -> G.Outcome:
    ((g, _),) = figures.extract(said(text), date(2025, 5, 10))
    return figures.outcomes([g], results(**cols))[0]


def test_each_metric_takes_the_figure_beside_it():
    got = figures.extract(said("For FY26 we expect revenue growth of 18% to 20% and an EBITDA margin of 14%."), date(2025, 5, 10))
    assert {(g.metric, g.low, g.high) for g, _ in got} == {("revenue_growth", 18.0, 20.0), ("ebitda_margin", 14.0, 14.0)}


def test_kept_missed_and_not_comparable_figures():
    text = "We expect revenue growth of 20% in FY26."
    assert outcome(text, rev=[1000.0, 1203.0]).outcome == G.MET
    missed = outcome(text, rev=[1000.0, 1100.0])
    assert missed.outcome == G.MISSED and missed.actual == pytest.approx(10)
    assert outcome("We expect revenue of Rs. 100 crores in FY26.", rev=[1000.0, 1100.0]).outcome == G.NOT_COMPARABLE
    assert outcome(text, rev=[float("nan"), 1100.0]).outcome == G.NOT_COMPARABLE


def test_constant_currency_is_not_compared_with_rupees():
    g = G.Guidance("revenue_growth", 12.0, 15.0, "%", "FY26", 2026, quote=Quote("g", "We expect growth of 12% to 15% in constant currency terms.", "concall_transcript", "Q4 FY25", 5))
    (o,) = figures.outcomes([g], results(rev=[1000.0, 1200.0]))
    assert o.outcome == G.NOT_COMPARABLE and "constant currency" in o.reason


@pytest.mark.parametrize(
    "text",
    ["We are confident Quillonpur will deliver a 30% EBITDA margin in FY26.", "We should keep a high 20% EBITDA margin in FY26."],
)
def test_one_unit_and_rough_levels_are_not_read(text):
    assert figures.extract(said(text), date(2025, 5, 10)) == []


def test_a_double_dash_is_a_range():
    ((g, _),) = figures.extract(said("We expect revenue growth of 22% -- 24% in FY26."), date(2025, 5, 10))
    assert (g.low, g.high) == (22.0, 24.0)


def test_a_conditional_figure_is_not_read():
    assert figures.extract(said("If we can add a line, which is likely, we expect revenue growth of 20% in FY26."), date(2025, 5, 10)) == []


# ── the record ───────────────────────────────────────────────────────────────────────────────────────────────
def figure(result: str, fy: int, metric="ebitda_margin", actual=12.0) -> R.Figure:
    g = G.Guidance(metric, 15.0, 15.0, "%", f"FY{fy}", 2000 + fy)
    day = date(2000 + fy - 1, 5, 10)
    return R.Figure(g, "Q4", day, g, "Q4", outcome=G.Outcome(g, result, actual))


CALLS = [(date(2026, 8, 1), "Q1 FY27"), (date(2023, 8, 1), "Q1 FY24")]


def judged(*figs: R.Figure) -> Section:
    s = Section("filings", "Filings")
    R.write(s, list(figs), [], CALLS, {})
    return s


def status(s: Section) -> str:
    return next(c.status for c in s.checks if c.key.endswith(R.CHECK))


def test_no_judgement_under_the_minimum():
    s = judged(figure(G.MISSED, 24), figure(G.MISSED, 25), figure(G.MISSED, 26))
    assert status(s) == "unknown" and any(g.key == "filings.promise_record" for g in s.gaps)
    assert tidy(s).checks == []


def test_good_and_bad_records_with_no_typed_number():
    good = judged(*(figure(G.MET, y) for y in (23, 24, 25)), figure(G.BEAT, 26))
    bad = judged(*(figure(G.MISSED, y) for y in (23, 24, 25)), figure(G.MET, 26))
    assert (status(good), status(bad)) == ("good", "bad")
    assert {(R.CHECK, k) for k in ("good", "bad", "neutral")} <= set(WORDS)
    assert bad.get("miss_size") == pytest.approx(3.0)
    for text in (*bad.lines, *(c.text for c in bad.checks)):
        assert not any(ch.isdigit() for part in text.split("{") for ch in part.split("}")[-1])


def test_only_targets_that_are_read_reliably_count():
    figs = [figure(G.MISSED, 26, m) for m in ("ebitda_margin", "profit_growth", "capex", "revenue_growth", "tax_rate")]
    assert len(R.items(figs, [])) == 1


# ── storyline ────────────────────────────────────────────────────────────────────────────────────────────────
def told(rate: float, name: str) -> dict:
    return {"n": 100, "kind": "", "rates": {"exports": rate, "demand": 3.0}, "subjects": {name: 4}, "words": {name.lower(): 4}}


def test_topics_and_names_that_faded_over_years():
    calls = [told(0.0, "Vellorgaon")] * 4 + [told(3.0, "Quillonpur")] * 5
    assert storyline.dropped_topics(calls) == ["exports"]
    assert storyline.dropped_subjects(calls) == ["Quillonpur"]
    assert storyline.dropped_topics(calls[:6]) == [] and storyline.dropped_subjects(calls[:6]) == []


# ── the whole section, and the backfill ──────────────────────────────────────────────────────────────────────
def transcript(*texts: str) -> list[tuple[int, str]]:
    return [
        (2, "MANAGEMENT:\nMR. ARUN VELLORE - MANAGING DIRECTOR\nMODERATOR:\nMS. NINA ROSS - PEBBLE SECURITIES\n"),
        (6, "Moderator:\nWelcome to the call.\nArun Vellore:\n" + "\n".join((*texts, *[FILLER] * 40)) + "\n"),
    ]


FILES = {
    "a": transcript(PROMISE),
    "b": transcript("We have successfully commissioned the new kiln at Quillonpur in September 2025."),
    "c": [],
}


def catalog() -> pd.DataFrame:
    rows = [(1, "concall_transcript", d, p, p) for d, p in ((FIRST, "a"), (date(2025, 11, 5), "b"), (date(2025, 8, 5), "c"), (date(2025, 5, 5), "lost"))]
    out = pd.DataFrame(rows, columns=["company_id", "doc_type", "doc_date", "text_path", "pdf_sha256"])
    return out.assign(period_label=None, fiscal_year=None, char_count=1000)


def read(path: str):
    if path not in FILES:
        raise FileNotFoundError(path)
    return FILES[path]


def test_the_section_shows_the_promise_and_its_proof_despite_missing_files(tmp_path):
    s = section.build_filings(catalog(), read, date(2026, 1, 15), cache_dir=tmp_path)
    table = next(t for t in s.tables if t.name == "promises")
    row = dict(zip(table.columns, table.rows[0], strict=True))
    assert row["Result"] == P.DELIVERED and row["Promise"] == PROMISE
    assert row["Where"].endswith("p.6") and row["Evidence in"].endswith("p.6")
    assert s.get("promises_kept") == 1 and status(s) == "unknown"


def test_the_backfill_goes_on_after_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill, "read_numbered_pages", lambda root, path: read(path))
    docs = pd.concat([catalog(), catalog().assign(company_id=2), catalog().assign(company_id=3, doc_date="?")])
    table = pd.DataFrame({k: ["Widgets"] * 2 for k in ("industry", "sub_industry", "industry_group")}, index=[1, 3])
    real = backfill.build_filings

    def build(docs, *a, **k):
        if docs["company_id"].iloc[0] == 3:
            raise ValueError("bad row")
        return real(docs, *a, **k)

    monkeypatch.setattr(backfill, "build_filings", build)
    done = backfill.backfill(docs, table, tmp_path, tmp_path / "cache", date(2026, 1, 15), workers=1)
    assert [r[0] for r in done] == [1, 3] and not done[0][2] and "bad row" in done[1][2]
    assert list((tmp_path / "cache").rglob("*.json"))
