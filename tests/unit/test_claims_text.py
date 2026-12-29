"""Quote check, speaker turns and sentence picking, on an invented company."""

from ideation.claims import changes, topics
from ideation.claims.pages import find_quote, sentences
from ideation.claims.speakers import ANALYST, MANAGEMENT, OPERATOR, split_turns

HEADER = "Quillon Widgets Limited\nMay 2, 2026\n"
PAGES = [
    (
        1,
        "Quillon Widgets Limited\nSubject: transcript under Regulation 30\nDear Sir, Scrip Code 000000\n",
    ),
    (
        2,
        "MANAGEMENT:\nMR. ARUN VELLORE - MANAGING DIRECTOR\nMS. TARA IYENGAR - CHIEF FINANCIAL OFFICER\n"
        "MODERATOR:\nMS. NINA ROSS - PEBBLE SECURITIES\n",
    ),
    (
        5,  # pages 3 and 4 were images, so they are not in the file
        HEADER + "Moderator:\nWelcome to the call. I now hand over to Mr. Arun Vellore.\n"
        "Arun Vellore:\nDemand for our industrial widgets will stay strong and we expect volumes to rise 12% "
        "this year.\nWe plan capex of INR 250 crores for a new plant at Ossel which will be commis-\nsioned next "
        "year.\nMargins should\n",
    ),
    (
        9,
        HEADER + "improve as raw material costs ease.\nModerator:\nThe first question is from the line of Dev Arora "
        "from Lintel Capital.\nDev Arora:\nThanks for the opportunity. What is the capex plan?\nTara Iyengar:\n"
        "We will come back to you with the split of that capex.\n",
    ),
]


def test_find_quote_returns_the_pdf_page_not_the_position():
    assert find_quote(PAGES, "We plan capex of INR 250 crores for a new plant") == 5
    assert find_quote(PAGES, "What is the capex plan?") == 9


def test_find_quote_allows_line_breaks_and_hyphenation_but_not_other_words():
    assert find_quote(PAGES, "which will be commissioned next year.") == 5
    assert find_quote(PAGES, "which will be commissioned next month.") is None
    assert find_quote(PAGES, "apex of INR 250 crores") is None
    assert find_quote(PAGES, "") is None


def test_find_quote_never_drops_the_hyphen_of_a_range():
    pages = [(3, "margin of 15-20% this year")]
    assert find_quote(pages, "margin of 1520% this year") is None


def test_titles_and_decimals_do_not_end_a_sentence():
    assert sentences("Mr. Rao spent Rs. 4.5 crores. Sales rose.") == ["Mr. Rao spent Rs. 4.5 crores.", "Sales rose."]


def test_roles_come_from_the_list_and_the_moderator():
    turns = split_turns(PAGES)
    roles = {t.speaker: t.role for t in turns}
    assert roles["Arun Vellore"] == MANAGEMENT and roles["Tara Iyengar"] == MANAGEMENT
    assert roles["Dev Arora"] == ANALYST and roles["Moderator"] == OPERATOR
    assert [t.page for t in turns if t.speaker == "Arun Vellore"] == [5, 9]


def test_a_sentence_cut_by_a_page_break_is_never_quoted():
    said = [s.text for s in topics.management_sentences(split_turns(PAGES))]
    assert not any(s.startswith("Margins should") or s.startswith("improve as") for s in said)


def test_picked_sentences_are_managements_and_on_topic():
    picked = topics.pick(topics.management_sentences(split_turns(PAGES)))
    by_topic = {t: s for t, s in picked}
    assert by_topic["demand"].text.startswith("Demand for our industrial widgets") and by_topic["demand"].page == 5
    assert "capex" in by_topic
    assert len({s.text for _, s in picked}) == len(picked)
    assert not any("What is the capex plan" in s.text for _, s in picked)


def test_ceremony_and_questions_are_not_readable():
    assert not topics.readable("Thank you everyone and welcome to our earnings call for the quarter.")
    assert not topics.readable("Do you expect demand to stay strong in the coming quarters of the year?")


def test_putting_a_question_off_is_counted():
    asked, put_off, example = changes.deflections(split_turns(PAGES))
    assert (asked, put_off) == (1, 1)
    assert example[1] == 9 and example[0].startswith("We will come back to you")


def test_giving_an_idea_is_not_a_deflection():
    assert not changes.DEFLECT.search("I can't give you an idea of the scale we see.")
    assert changes.DEFLECT.search("We don't give out specific numbers for a single plant.")
