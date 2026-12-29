# ruff: noqa: E501
"""Summaries of filings in the chat: which document is meant, and how the levels are shown."""

import pytest

from ideation.chat.engine import digest_md, wanted_documents
from ideation.retrieval import raptor
from ideation.retrieval.raptor import Node


@pytest.mark.parametrize(("question", "want"), [
    ("Summarise the latest earnings call of TCS", ["concall_transcript"]), ("summary of Infosys annual report", ["annual_report"]),
    ("Summarize TCS's investor presentation and concall", ["concall_ppt", "concall_transcript"]),
    ("What did TCS say on its call about attrition?", []), ("Give me a summary of TCS", []),
])  # fmt: skip
def test_which_document_is_meant(question: str, want: list[str]) -> None:
    assert wanted_documents(question) == want


def test_levels_show_the_whole_then_its_parts() -> None:
    nodes = [Node(1, 0, 1, 2, "leaf"), Node(2, 0, 1, 4, "first"), Node(2, 1, 5, 9, "second"), Node(3, 0, 1, 9, "whole")]
    text = digest_md("TCS", "Earnings call, Oct 2026", nodes)
    assert text.index("whole") < text.index("**Pages 1-4.** first") < text.index("**Pages 5-9.** second") and "leaf" not in text
    assert digest_md("TCS", "x", nodes[:1]).count("leaf") == 1


def test_an_annual_report_is_summarised_from_its_management_discussion() -> None:
    law = [(p, "", f"The company complies with rule {p} of the listing regulations in every respect.") for p in range(1, 30)]
    body = "Demand was strong and the market grew; our outlook, risks, opportunities and segment performance are described here. " * 12
    talk = [(p, "", ("Management Discussion and Analysis\n" if p == 30 else "") + body) for p in range(30, 36)]
    end = [(p, "", ("Corporate Governance Report\n" if p == 36 else "") + "The board met four times in the year.") for p in range(36, 50)]
    got = [p for p, _, _ in raptor.discussion([*law, *talk, *end])]
    assert got[0] == 30 and got[-1] <= 36
    assert raptor.discussion(law) == law
