"""On the real snapshots: labels equal the research snapshot's for every company whose code did not change."""

from __future__ import annotations

import pandas as pd
import pytest

from ideation.config import load_settings
from ideation.lake.classification import GROUPS, LABEL_COLUMNS, repair_classification

ROOT = load_settings().data_dir / "snapshots"
REFERENCE = "20261105-e33e7986"


def _company(snap: str) -> pd.DataFrame:
    path = ROOT / snap / "company.parquet"
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    return pd.read_parquet(path)


def test_reference_snapshot_is_untouched() -> None:
    ref = _company(REFERENCE)
    assert repair_classification(ref) is ref


@pytest.mark.parametrize("snap", ["20261218-1983a26c", "20261224-49890956"])
def test_december_labels_equal_november_where_the_code_is_the_same(snap: str) -> None:
    ref, raw = _company(REFERENCE).set_index("company_id"), _company(snap).set_index("company_id")
    fixed = repair_classification(raw)
    same = fixed.index[fixed["industry_code"] == ref["industry_code"].reindex(fixed.index)]
    assert len(same) >= len(raw) - 5
    cols = list(LABEL_COLUMNS)
    assert (raw.loc[same, cols].fillna("") != ref.loc[same, cols].fillna("")).any(axis=1).sum() > 200  # it was broken
    pd.testing.assert_frame_equal(fixed.loc[same, cols], ref.loc[same, cols])
    assert set(fixed["industry_group"]) <= set(GROUPS.values())
