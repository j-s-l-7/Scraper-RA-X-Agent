"""The research base: one pinned set of statements, prices and comparable measures, built once per snapshot.

Everything a dossier compares comes from here, so two companies, a peer table and a sector median never mix dates.
Files live in ``<data_dir>/agents/base/<snap_id>-v<VERSION>/`` and are rebuilt with ``force`` or a new snapshot.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ideation.agents import lines, prices, universe
from ideation.lake import queries as Q
from ideation.lake.adapter import LakeMode, LakeReader
from ideation.lake.classification import repair_classification

VERSION = "3"
FACT_BLOCK = 600


@dataclass
class Base:
    dir: Path
    snap_id: str
    as_of: date
    facts: pd.DataFrame
    """company_id, kind (A or Q), alias, period_end, value: one basis per company."""
    prices: prices.Prices
    table: pd.DataFrame
    """``universe.build_table``: one row per company."""
    basis: pd.DataFrame
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        order = self.facts["company_id"].to_numpy()
        self._at = {int(k): v for k, v in pd.Series(range(len(order))).groupby(order).indices.items()}

    def rows(self, company_id: int) -> pd.DataFrame:
        return self.facts.iloc[self._at.get(int(company_id), [])]


def load_facts(ses: Any, as_of: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(facts, basis) for every company. The facts of a company come from one basis for years and one for quarters."""
    mmap = lines.metric_map(ses.copy_arrow(Q.AGENT_METRICS).to_pandas())
    profit = [int(x) for x in mmap.loc[mmap["alias"] == "np", "metric_id"]]
    since = {"a_since": as_of - timedelta(days=11 * 366 + 200), "q_since": as_of - timedelta(days=4 * 366)}
    cover = ses.copy_arrow(Q.AGENT_BASIS, {"profit_ids": profit, "a_since": as_of - timedelta(days=5 * 366 + 90),
                                           "q_since": as_of - timedelta(days=2 * 366 + 90)}).to_pandas()  # fmt: skip
    basis = lines.choose_basis(cover)

    def pull(b: pd.DataFrame, metrics: list[int]) -> pd.DataFrame:
        parts = []
        for i in range(0, len(b), FACT_BLOCK):
            x = b.iloc[i : i + FACT_BLOCK]
            p = {"ids": x["company_id"].tolist(), "basis_a": x["basis_a"].tolist(), "basis_q": x["basis_q"].tolist()}
            parts.append(ses.copy_arrow(Q.AGENT_FACTS, {**p, "metrics": metrics, **since}).to_pandas())
        return lines.canonical(pd.concat(parts, ignore_index=True), mmap)

    main = pull(basis, [int(x) for x in mmap["metric_id"].unique()])
    other = {"C": "S", "S": "C"}
    swapped = basis.assign(basis_a=basis["basis_a"].map(other), basis_q=basis["basis_q"].map(other))
    either = mmap.loc[mmap["alias"].isin(lines.EITHER_BASIS), "metric_id"].unique()
    facts = lines.fill_from(main, pull(swapped, [int(x) for x in either]))
    return facts.sort_values(["company_id", "kind", "alias", "period_end"], ignore_index=True), basis


def base_dir(data_dir: Path, snap_id: str) -> Path:
    return data_dir / "agents" / "base" / f"{snap_id}-v{VERSION}"


def build(settings: Any, *, log: Any = lambda msg: None) -> Base:
    from ideation.pit.contract import PitStore

    snap = PitStore.latest(settings.data_dir)
    store = PitStore(snap.snapshot_dir, mode="live")
    as_of = store.calendar.good[-1].astype(object)
    t0 = time.perf_counter()
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        notices = ses.copy_arrow(Q.AGENT_PRICE_NOTICES, {"since": as_of - timedelta(days=5 * 366 + 30)}).to_pandas()
    px = prices.build(store.as_of(as_of, record=False), notices=notices)
    log(f"prices {time.perf_counter() - t0:.0f} s")
    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        info = repair_classification(ses.copy_arrow(Q.AGENT_DIRECTORY).to_pandas()).rename(
            columns={"nse_symbol": "symbol"}
        )
        facts, basis = load_facts(ses, as_of)
        log(f"statements {time.perf_counter() - t0:.0f} s")
        snaps = ses.copy_arrow(Q.AGENT_SNAPSHOTS).to_pandas()
        p = {"ids": info["company_id"].tolist(), "since": as_of - timedelta(days=550)}
        own = ses.copy_arrow(Q.AGENT_SHAREHOLDING, p).to_pandas()
    table = universe.as_dates(universe.build_table(info, facts, px, snaps, own))
    out = base_dir(settings.data_dir, snap.snap_id)
    out.mkdir(parents=True, exist_ok=True)
    px.save(out)
    facts.to_parquet(out / "facts.parquet", index=False)
    basis.to_parquet(out / "basis.parquet", index=False)
    table.to_parquet(out / "table.parquet")
    meta = {"snap_id": snap.snap_id, "as_of": as_of.isoformat(), "companies": len(table), "facts": len(facts),
            "seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")  # written last: its presence means complete
    log(f"research base {meta['seconds']} s")
    return Base(out, snap.snap_id, as_of, facts, px, table, basis, meta)


def load(settings: Any, *, log: Any = lambda msg: None) -> Base:
    """The base of the latest snapshot; built on first use."""
    from ideation.pit.contract import PitStore

    snap = PitStore.latest(settings.data_dir)
    d = base_dir(settings.data_dir, snap.snap_id)
    if not (d / "meta.json").is_file():
        return build(settings, log=log)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    facts, table, basis = (pd.read_parquet(d / f"{n}.parquet") for n in ("facts", "table", "basis"))
    return Base(d, snap.snap_id, date.fromisoformat(meta["as_of"]), facts, prices.Prices.load(d), table, basis, meta)
