# ruff: noqa: E501
"""Annual report, presentation, language model merge and the assembled section, on invented documents."""

from datetime import date
from pathlib import Path

import pandas as pd

from ideation.claims import annual, llm, presentation, section, topics
from ideation.claims.pages import PageIndex, find_quote
from ideation.llm.client import LlmClient, RawReply

OPINION = (
    "In our opinion and to the best of our information, the financial statements give a true and fair view of "
    "the state of affairs of the Company."
)
QUALIFIED = (
    "In our opinion, except for the effects of the matter described below, the financial statements give a true "
    "and fair view."
)


def report(opinion_heading="Opinion", opinion=OPINION, extra="", annexure="Qualified Opinion\n"):
    return [
        (4, "Contents\nIndependent Auditor's Report 120\n"),
        (
            120,
            f"Independent Auditor's Report\nTo the Members of Quillon Widgets Limited\n{opinion_heading}\n"
            f"We have audited the financial statements.\n{opinion}\n{extra}"
            "Key Audit Matters\nRevenue recognition\nThe matter is judged significant.\n"
            "Inventory valuation\nStock is large.\nOther Information\nNothing.\n"
            f"Annexure A to the Independent Auditor's Report\n{annexure}",
        ),
    ]


def test_opinion_is_read_from_the_auditors_own_sentence():
    got = annual.read_report(report())
    assert got["opinion"] == annual.UNMODIFIED and got["quote"] == (OPINION, 120)
    assert got["kam"] == 2 and got["kam_titles"] == ["Revenue recognition", "Inventory valuation"]
    assert not got["eom"] and not got["going_concern"]


def test_a_qualified_opinion_and_a_going_concern_note_are_found():
    got = annual.read_report(
        report("Qualified Opinion", QUALIFIED, "Material Uncertainty Related to Going Concern\nLosses mount.\n")
    )
    assert got["opinion"] == annual.QUALIFIED and got["going_concern"]


def test_no_opinion_sentence_means_unknown_not_clean():
    assert annual.read_report(report(opinion="The accounts were prepared."))["opinion"] is None
    assert annual.read_report([(1, "Chairman's letter")])["opinion"] is None


def test_resignation_is_reported_but_history_and_denials_are_not():
    say = "The Statutory Auditors, Ember and Co, tendered their resignation on 3 May 2026 to the Board."
    assert annual.read_report([(8, say)], 2026)["resigned"] == (say, 8)
    old = "The Statutory Auditors resigned in 2019 and Ember and Co were appointed in their place."
    no = "There was no resignation of the Statutory Auditors during the year under review at all."
    assert annual.read_report([(8, old)], 2026)["resigned"] is None
    assert annual.read_report([(8, no)], 2026)["resigned"] is None


def test_slides_give_statements_not_tables():
    deck = [
        (
            7,
            "Highlights\n• Order book stood at INR 4,200 crores at the end of\nthe quarter, led by rail orders.\n"
            "Revenue 120 140 160 180 200 220\nFY22 FY23 FY24 FY25\n",
        )
    ]
    got = presentation.highlights(deck)
    assert [(t, n) for t, _, n in got] == [("order_book", 7)]
    assert find_quote(deck, got[0][1]) == 7


class Fake:
    name, model = "openai", "gpt-5.5"

    def __init__(self, claims):
        self.claims = claims

    def complete(self, system, user, schema, max_tokens, effort):
        import json

        return RawReply(json.dumps({"claims": self.claims}), 100, 100)


def claim(quote, **kw):
    base = {"topic": "demand", "stance": "positive", "quote": quote, "metric": None, "low": None, "high": None,
            "unit": None, "period": None}  # fmt: skip
    return {**base, **kw}


def test_model_claims_are_verified_and_clipped_quotes_dropped(tmp_path: Path):
    said = "We do not expect demand to weaken and our revenue growth will be 18% this year."
    target = "We expect revenue growth of 18% this year."
    pages = [(3, f"{said}\n{target}")]
    sents = [topics.Sentence(said, 3, "A", False), topics.Sentence(target, 3, "A", False)]
    claims = [
        claim("expect demand to weaken and our revenue growth will be 18% this year."),  # clipped: reverses meaning
        claim("Demand is the best it has ever been."),  # invented
        claim(target, metric="revenue_growth", low=18, high=18),
        claim(said, metric="revenue_growth", low=30, high=30),  # the figure is not in the quote
    ]
    client = LlmClient([Fake(claims)], tmp_path)
    quotes, found, dropped = llm.read_call(client, sents, PageIndex(pages), topics.GENERAL, date(2026, 7, 1))
    assert [s.text for _, s in quotes] == [target, said] and dropped == 2
    assert [(g.metric, g.low, g.period) for g, _ in found] == [("revenue_growth", 18.0, "FY27")]


def test_over_budget_model_is_ignored(tmp_path: Path):
    client = LlmClient([Fake([])], tmp_path, max_usd_run=0.0)
    s = [topics.Sentence("We expect demand to stay firm this year.", 1, "A", False)]
    assert llm.read_call(client, s, PageIndex([(1, s[0].text)]), topics.GENERAL, date(2026, 7, 1)) is None


def test_estimate_counts_transcripts_only():
    docs = pd.DataFrame(
        {"doc_type": ["concall_transcript", "annual_report"], "char_count": [36_000, 900_000]}
    )  # fmt: skip
    one = llm.estimate(docs)
    assert 0 < one == llm.estimate(docs.head(1))


def call(margin: str, month: str) -> list[tuple[int, str]]:
    return [
        (
            2,
            "MANAGEMENT:\nMR. ARUN VELLORE - MANAGING DIRECTOR\nMODERATOR:\nMS. NINA ROSS - PEBBLE SECURITIES\n",
        ),
        (
            6,
            f"Moderator:\nWelcome to the {month} call.\nArun Vellore:\nWe expect an EBITDA margin of {margin}% in "
            "FY27 as our new line settles.\nDemand for widgets will remain firm and we see volumes rising.\n",
        ),
    ]


def catalog() -> pd.DataFrame:
    rows = [
        ("concall_transcript", "Aug 2026", None, date(2026, 8, 1), "new", "a"),
        ("concall_transcript", "May 2026", None, date(2026, 5, 1), "old", "b"),
        ("concall_transcript", "Feb 2027", None, date(2027, 2, 1), "future", "c"),
        ("annual_report", "Annual Report 2026", 2026, None, "annual", "d"),
        ("concall_ppt", "Aug 2026", None, date(2026, 8, 1), "gone", "e"),
    ]
    cols = ["doc_type", "period_label", "fiscal_year", "doc_date", "text_path", "pdf_sha256"]
    out = pd.DataFrame(rows, columns=cols)
    out["char_count"] = 1000
    return out


FILES = {"new": call("18", "August"), "old": call("21", "May"), "future": call("30", "February"), "annual": report()}


def read(path: str):
    return FILES[path] if path in FILES else (_ for _ in ()).throw(FileNotFoundError(path))


def test_the_section_reports_the_cut_the_auditor_and_the_gaps(tmp_path: Path):
    seen = []

    def counting(path):
        seen.append(path)
        return read(path)

    s = section.build_filings(catalog(), counting, date(2026, 9, 30), cache_dir=tmp_path)
    checks = {c.key.split(".")[1]: c.status for c in s.checks}
    assert checks["guidance_cut"] == "bad" and checks["auditor_modified"] == "good"
    assert "future" not in seen  # it did not exist on the date asked about
    assert any(g.label.startswith("Unreadable concall ppt") for g in s.gaps)
    assert all(find_quote(FILES[q.path], q.text) == q.page for q in s.quotes) and s.quotes
    table = next(t for t in s.tables if t.name == "guidance")
    assert table.rows[0][:5] == ["ebitda margin", 18.0, 18.0, "%", "FY27"] and table.rows[0][6] == "cut"
    for line in (*s.lines, *(c.text for c in s.checks)):
        assert not any(ch.isdigit() for ch in line.split("{")[0])

    seen.clear()
    again = section.build_filings(catalog(), counting, date(2026, 9, 30), cache_dir=tmp_path)
    assert set(seen) == {"gone"}  # only the unreadable file is retried
    assert again.quotes == s.quotes and again.tables[0].rows == table.rows


def test_an_old_transcript_is_stated_as_a_gap():
    docs = catalog().head(2)
    s = section.build_filings(docs, read, date(2027, 9, 30))
    assert any(g.reason == "no transcript published in the last 9 months" for g in s.gaps)


def test_peer_talk_gives_one_sentence_per_topic_from_the_latest_call():
    got = section.peer_talk(catalog(), read, date(2026, 9, 30), ["demand", "exports"])
    assert [q.topic for q in got] == ["demand"] and got[0].page == 6 and got[0].path == "new"


def test_a_joint_ventures_going_concern_note_is_not_the_companys():
    jv = ("(ii) In respect of Example Avionics Private Ltd\nMaterial Uncertainty Related to Going Concern\nThe Company has a net "
          "liability indicating an uncertainty. The supplier is also a shareholder of this joint venture Company.")  # fmt: skip
    own = "Material Uncertainty Related to Going Concern\nWe draw attention to note 4: the Company has incurred losses."
    assert not annual.own_going_concern(jv)
    assert annual.own_going_concern(own)


def test_duties_and_denials_are_not_an_auditors_resignation():
    def found(text):
        return annual.auditor_resignation([(1, text)], [text.lower()], 2026)

    assert not found("Consider the appointment, resignation etc. and remuneration of the Statutory Auditors and Cost Auditors.")
    assert not found("Auditors: None of the Statutory Auditors, Secretarial Auditor or Cost Auditors resigned during the financial year.")
    assert found("The Statutory Auditors, M/s Example and Co, resigned with effect from 12 August 2025 citing other commitments.")
