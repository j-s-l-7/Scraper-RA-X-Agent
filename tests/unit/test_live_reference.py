"""Live runs read the frozen research outputs, and the challenger cache notices changed live features."""
# ruff: noqa: E501

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ideation.ideas.persist import idea_rows
from ideation.predict import reference
from ideation.predict.challenger import _cache_key


class _Conn:
    def __init__(self, row: tuple | None) -> None:
        self.row = row

    def execute(self, sql: str, params: Any = None) -> _Conn:
        return self

    def fetchone(self) -> tuple | None:
        return self.row


def test_reference_needs_a_train_run_with_a_snapshot(tmp_path: Path) -> None:
    for row in (None, (None,)):
        with pytest.raises(reference.ResearchReferenceError, match="no train run"):
            reference.research_outputs(_Conn(row), tmp_path)


def test_reference_refuses_incomplete_outputs(tmp_path: Path) -> None:
    out = tmp_path / "outputs" / "snap-a"
    out.mkdir(parents=True)
    for f in reference.REQUIRED[1:]:
        (out / f).touch()
    with pytest.raises(reference.ResearchReferenceError, match=reference.REQUIRED[0]):
        reference.research_outputs(_Conn(("snap-a",)), tmp_path)
    (out / reference.REQUIRED[0]).touch()
    assert reference.research_outputs(_Conn(("snap-a",)), tmp_path) == ("snap-a", out)


def test_challenger_cache_key_depends_on_feature_values() -> None:
    a = pd.DataFrame({"security_id": [1, 2], "x": [0.1, 0.2], "industry_group": ["Power", "Realty"]})
    b = a.assign(industry_group=["Power Generation", "Realty"])
    keys = {_cache_key([], [], date(2026, 12, 24), f) for f in (a, a.copy(), b)}
    assert len(keys) == 2


def test_idea_rows_store_a_missing_quadrant_as_null() -> None:
    nan = float("nan")
    df = pd.DataFrame([{
        "company_id": 7, "symbol": "KPEL", "side": "long", "rank": 1, "conviction": "Low", "score": 0.1, "lo": -0.4, "alpha": 0.08,
        "hi": 0.8, "model": "M", "units": "u", "ideation_score": 60, "p": 0.9, "decile": 10, "hit_rate": 0.5, "drivers": {},
        "beta": 1.0, "vol": 0.3, "neutral_p_bv": nan, "neutral_p_bvls": nan, "c_conf": 1.0, "industry_group": "Power",
        "quadrant": nan, "rs_ratio": nan, "rs_mom": nan, "prev_idea_id": nan, "risk_list": [], "invalidation": [], "flags": [],
        "continuity": "new"}])  # fmt: skip
    row = idea_rows(df, 1, date(2026, 12, 24), "1Y", {}, {})[0]
    assert '"quadrant": null' in row[15]
