"""Which stored outputs a live run may use as its *training reference* (OOD guard, challenger refit).

Live features come from the newest snapshot. The training matrices, however, must be the ones the shipped models were
evaluated on: their stored OOS history, calibration and conformal bands belong to that snapshot. Rebuilding universes
and features for every new snapshot would also overwrite ``ideation.universe_member`` / ``universe_coverage`` (keyed
by anchor only), i.e. the basis of the frozen research. So a live run never needs ``universe build`` or
``features build``: it reads ``outputs/<research snapshot>/`` and writes nothing there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

SHIPPED_1Y = ("1Y-june", "P1_COMP_EW")
REQUIRED = ("universe_member.parquet", "features_fundamental.parquet", "features_tech.parquet", "labels.parquet")


class ResearchReferenceError(RuntimeError):
    """The research snapshot is unknown or its stored outputs are incomplete."""


def research_snapshot(conn: Any, family: str = SHIPPED_1Y[0], trial: str = SHIPPED_1Y[1]) -> str:
    """Snapshot id recorded by the train run that stored the shipped trial's OOS predictions."""
    row = conn.execute(
        "select r.snap_id from ideation.experiment_trial t join ideation.run r using (run_id)"
        " where t.family = %s and t.config_json->>'id' = %s",
        (family, trial),
    ).fetchone()
    if row is None or not row[0]:
        raise ResearchReferenceError(f"trial {family}/{trial} has no train run with a snapshot; run the bake-off first")
    return str(row[0])


def research_outputs(conn: Any, data_dir: Path) -> tuple[str, Path]:
    """(snapshot id, outputs directory) of the frozen research. Raises when a required file is missing."""
    snap = research_snapshot(conn)
    out = Path(data_dir) / "outputs" / snap
    missing = [f for f in REQUIRED if not (out / f).is_file()]
    if missing:
        raise ResearchReferenceError(f"{out} is missing {missing}: the training reference is incomplete")
    return snap, out
