"""Shifted industry labels are put back from the industry code, and clean frames pass through untouched."""
# ruff: noqa: E501

from __future__ import annotations

import pandas as pd

from ideation.lake.classification import GROUPS, SECTORS, repair_classification

COLS = ["company_id", "sector", "industry_group", "industry", "sub_industry", "industry_code"]


def _df(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=COLS)


CLEAN = (1, "Industrials", "Capital Goods", "Electrical Equipment", "Heavy Electrical Equipment", "IN070203001")


def test_every_group_code_has_a_sector() -> None:
    assert (len(SECTORS), len(GROUPS)) == (12, 22)
    assert {g[:4] for g in GROUPS} == set(SECTORS)


def test_a_clean_frame_is_returned_as_is() -> None:
    df = _df(CLEAN)
    assert repair_classification(df) is df


def test_shifted_row_is_restored() -> None:
    shifted = (2, "Electrical Equipment", "Heavy Electrical Equipment", "Electrical Equipment",
               "Heavy Electrical Equipment", "IN070203001")  # fmt: skip
    out = repair_classification(_df(CLEAN, shifted))
    assert out.iloc[1].tolist()[1:] == list(CLEAN[1:])
    assert out.iloc[0].tolist() == list(CLEAN)


def test_reclassified_company_takes_the_new_industry_not_the_stale_one() -> None:
    """The scraper keeps the old industry when the page has none, so the stored one can belong to the old code."""
    row = (3, "Realty", "Residential, Commercial Projects", "Finance", "Non Banking Financial Company (NBFC)", "IN020501001")
    out = repair_classification(_df(row)).iloc[0]
    assert out.tolist()[1:5] == ["Consumer Discretionary", "Realty", "Realty", "Residential, Commercial Projects"]


def test_works_when_every_row_is_shifted() -> None:
    rows = [(i, "Power", "Power Generation", "Power", "Power Generation", "IN110101004") for i in range(5)]
    out = repair_classification(_df(*rows))
    assert set(out["sector"]) == {"Utilities"}
    assert set(out["industry_group"]) == {"Power"}


def test_unknown_or_missing_code_is_left_alone() -> None:
    df = _df((4, "Mystery", "Group", "X", "Y", "IN990101001"), (5, "Mystery", "Group", "X", "Y", None))
    assert repair_classification(df) is df


def test_empty_labels_are_filled_without_moving_nothing_down() -> None:
    out = repair_classification(_df((6, None, None, "Power", "Power Generation", "IN110101004"))).iloc[0]
    assert out.tolist()[1:5] == ["Utilities", "Power", "Power", "Power Generation"]
