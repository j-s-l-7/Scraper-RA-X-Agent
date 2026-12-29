"""A small invented version of the retrieval evaluation: recall at 5 and mean reciprocal rank for the three modes.

Words the stand-in embedder knows as synonyms play the part of a real model's paraphrase matching.
"""

from __future__ import annotations

from ideation.retrieval.search import MODES, Library
from tests.unit.test_retrieval_index import FakeEmbedder, doc, reader

ANSWERS = {
    1: "The Zorvex order backlog stood at Rs 900 crore at the end of March.",
    2: "Zorvex borrowings fell after the sale of the spare warehouse land.",
    3: "Attrition in the Zorvex design studio eased to nine percent this year.",
    4: "Quibbium, the main input, became dearer for the Zorvex furnaces.",
    5: "The Zorvex board approved capex for a second kiln at Varnol.",
    6: "Auditors drew attention to the age of Zorvex dealer receivables.",
}
QUESTIONS = [  # (question, page holding the answer)
    ("order backlog", 1),
    ("how much money is owed to lenders", 2),  # paraphrase: no word in common with the answer but the company
    ("are many people quitting", 3),  # paraphrase
    ("quibbium input", 4),
    ("capex for a second kiln", 5),
    ("auditors attention receivables", 6),
]


def evaluate(library: Library, mode: str) -> tuple[float, float]:
    ranks = []
    for question, page in QUESTIONS:
        pages = [h.page for h in library.search(1, question, k=10, mode=mode, per_doc=None).hits]
        ranks.append(pages.index(page) + 1 if page in pages else 0)
    return sum(0 < r <= 5 for r in ranks) / len(ranks), sum(1 / r for r in ranks if r) / len(ranks)


def test_recall_and_reciprocal_rank_by_mode(tmp_path) -> None:
    filler = [(n, f"The Zorvex canteen served lunch on day {n} to visitors and staff alike.") for n in range(7, 27)]
    library = Library(tmp_path, FakeEmbedder())
    library.ensure(1, [doc("a")], reader({"a": [*ANSWERS.items(), *filler]}))
    scores = {mode: evaluate(library, mode) for mode in MODES}
    assert scores["hybrid"] == (1.0, 1.0)
    assert scores["keywords"][1] == 4 / 6  # the two paraphrases share no telling word with their page
    assert scores["vectors"][1] < scores["hybrid"][1]  # the stand-in knows nothing about kilns or quibbium
