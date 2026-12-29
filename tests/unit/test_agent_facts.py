"""The dossier contract: numbers reach text only through stored facts, and missing data is stated."""

from __future__ import annotations

import gzip
import json
from datetime import date
from pathlib import Path

import pytest

from ideation.agents.facts import Dossier, Fact, Section, Table, UnknownFactError, fmt, group_indian, render
from ideation.agents.render import section_md
from ideation.text.reader import read_numbered_pages, read_pages


def dossier(symbol: str, pe: float) -> Dossier:
    s = Section("valuation", "Valuation")
    s.add("pe", "P/E", pe, "x", date(2026, 12, 24), "equity.market_snapshot")
    d = Dossier(1, symbol, symbol.title(), date(2026, 12, 24))
    d.put(s)
    return d


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (24.04, "x", "24.0x"),
        (-3.21, "%+", "-3.2%"),
        (3.21, "%+", "+3.2%"),
        (0.01, "%+", "0.0%"),
        (-0.004, "pp+", "0.0 pp"),
        (1945678.4, "cr", "Rs 19,45,678 cr"),
        (12.34, "cr", "Rs 12.3 cr"),
        (1234567.5, "inr", "Rs 12,34,567.50"),
        (-1234.0, "cr", "Rs -1,234 cr"),
        (None, "x", "n/a"),
        (float("nan"), "%", "n/a"),
        (date(2026, 1, 5), "date", "5 Jan 2026"),
        (True, "", "yes"),
        (1.0, "days", "1 day"),
        (45.0, "days", "45 days"),
        ("AAA", "text", "AAA"),
    ],
)
def test_format(value: object, unit: str, text: str) -> None:
    assert fmt(value, unit) == text


def test_indian_grouping() -> None:
    assert [group_indian(x) for x in (0, 999, 1000, 99999, 100000, 12345678)] == [
        "0", "999", "1,000", "99,999", "1,00,000", "1,23,45,678"]  # fmt: skip


def test_missing_value_becomes_a_gap_with_a_reason() -> None:
    s = Section("valuation", "Valuation")
    assert s.add("pe", "P/E", float("nan"), "x", reason="loss-making") is None
    assert not s.facts and s.gaps[0].key == "valuation.pe" and s.gaps[0].reason == "loss-making"


def test_sentence_about_a_missing_fact_is_dropped() -> None:
    s = Section("valuation", "Valuation")
    s.add("pe", "P/E", 20.0, "x")
    assert s.say("Trades at {valuation.pe}.")
    assert not s.say("Trades at {valuation.pb} book.")
    s.check("cheap", "Cheap", "good", "Book is {valuation.pb}")
    assert s.lines == ["Trades at {valuation.pe}."] and s.checks[0].text == ""


def test_two_companies_never_mix() -> None:
    a, b = dossier("RELIANCE", 24.0), dossier("TCS", 19.0)
    assert render("{RELIANCE:valuation.pe} against {TCS:valuation.pe}", None, [a, b]) == "24.0x against 19.0x"
    assert a.render("{valuation.pe} and {TCS:valuation.pe}", [b]) == "24.0x and 19.0x"
    with pytest.raises(UnknownFactError):
        a.render("{INFY:valuation.pe}")
    with pytest.raises(UnknownFactError):
        a.render("{valuation.ev}")


def test_symbols_with_punctuation() -> None:
    both = [dossier("M&M", 30), dossier("BAJAJ-AUTO", 33)]
    assert render("{M&M:valuation.pe} {BAJAJ-AUTO:valuation.pe}", None, both) == "30.0x 33.0x"


def test_bad_records_are_refused() -> None:
    with pytest.raises(ValueError, match="bad fact key"):
        Fact("PE", "P/E", 1.0)
    with pytest.raises(ValueError, match="unknown unit"):
        Fact("valuation.pe", "P/E", 1.0, "times")
    d = dossier("TCS", 19.0)
    clash = Section("other", "Other")
    clash.add("valuation.pe", "P/E", 1.0, "x")
    with pytest.raises(ValueError, match="duplicate fact keys"):
        d.put(clash)


def test_json_is_strict() -> None:
    d = dossier("TCS", 19.0)
    d.meta["x"] = float("nan")
    json.dumps(d.to_json(), allow_nan=False)


def test_numbered_pages_keep_the_pdf_page_when_pages_are_missing(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "documents" / "ACME" / "concall_ppt"
    folder.mkdir(parents=True)
    with gzip.open(folder / "x.jsonl.gz", "wt") as fh:
        fh.write('{"page": 11, "text": "eleven"}\n{"page": 1, "text": "one"}\n')
    rel = "data/documents/ACME/concall_ppt/x.jsonl.gz"
    assert read_numbered_pages(tmp_path, rel) == [(1, "one"), (11, "eleven")]
    assert read_pages(tmp_path, rel) == ["one", "eleven"]


# ── markdown ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_section_markdown_shows_values_missing_cells_and_reasons() -> None:
    d = dossier("ACME", 24.04)
    s = Section("growth", "Growth")
    s.add("rev", "Revenue growth", 12.34, "%+")
    s.add("eps", "EPS growth", None, reason="loss a year ago")
    with pytest.raises(ValueError, match="belongs to another section"):
        s.say("Revenue grew {growth.rev} at {valuation.pe}.")
    assert s.say("Revenue grew {growth.rev} at {valuation.pe}.", d)
    assert not s.say("Revenue grew {growth.rev} at {valuation.pb}.", d), "dropped: the other section has no such fact"
    s.check("rev", "Revenue is growing", "good", "{growth.rev} on a year ago")
    s.tables.append(Table("q", "Quarters", ["Quarter", "Revenue"], [["Q1", 10.0], ["Q2 | x", None]], ["text", "cr"]))
    d.put(s)
    md = section_md(s, d)
    assert "- Revenue grew +12.3% at 24.0x." in md
    assert "- (+) Revenue is growing: +12.3% on a year ago" in md
    assert "| Q1 | Rs 10.0 cr |" in md
    assert "| Q2 / x |  |" in md, "a missing cell is blank and a pipe cannot break the table"
    assert "Not available: EPS growth (loss a year ago)." in md
