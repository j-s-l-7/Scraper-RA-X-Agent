"""Every model input behind the live scores, one row per company and feature.

``ideation.prediction`` keeps only the largest drivers. The weekly review shows all of them: the raw value, where it
stands among all scored companies and inside the industry group, and what it added to the score. Features that were
computed but carry no weight in the shipped model are kept too, marked by an empty weight.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ideation.features.registry import Registry
from ideation.predict.score import Scored, contributions

COLUMNS = ["company_id", "security_id", "feature", "category", "prior", "value", "pct_all", "pct_group", "weight",
           "contribution"]  # fmt: skip


def params_table(sc: Scored, base: pd.DataFrame, reg: Registry) -> pd.DataFrame:
    """``base``: the horizon's live frame with raw feature values. ``pct_*`` run from 0 to 100 = largest value."""
    contrib = contributions(sc)
    ids = sc.frame["security_id"].to_numpy()
    raw = base.set_index("security_id").reindex(ids)
    names = [f for f in reg.features if f in raw.columns]
    group = raw["industry_group"].to_numpy()
    out = []
    for f in names:
        v = pd.to_numeric(raw[f], errors="coerce").reset_index(drop=True)
        if v.notna().sum() == 0:
            continue
        spec = reg.features[f]
        weight = (sc.weights or {}).get(f)
        out.append(pd.DataFrame({
            "company_id": raw["company_id"].to_numpy(), "security_id": ids, "feature": f, "category": spec.category,
            "prior": spec.prior, "value": v, "pct_all": 100 * v.rank(pct=True), "weight": weight,
            "pct_group": 100 * v.groupby(group).rank(pct=True),
            "contribution": contrib[f].to_numpy() if contrib is not None and f in contrib else None,
        }))  # fmt: skip
    df = pd.concat(out, ignore_index=True)
    df = df[df["company_id"].notna() & df["value"].notna()]
    return df.assign(company_id=df["company_id"].astype(int), weight=df["weight"].astype(float),
                     contribution=df["contribution"].astype(float))[COLUMNS]  # fmt: skip


def params_path(data_dir: Path, snap_id: str, horizon: str) -> Path:
    """Under the live snapshot's own folder. The frozen research outputs are never touched."""
    return data_dir / "outputs" / snap_id / "live" / f"params_{horizon.lower()}.parquet"


def write_params(df: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return len(df)
