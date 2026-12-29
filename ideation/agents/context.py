"""Everything the sections need for a batch of companies, read once from the lake.

``Context`` holds the frames; ``Company`` is one company's view of them. Sections take a ``Company`` and never query.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from ideation.agents import lines, universe
from ideation.agents.base import Base
from ideation.lake import queries as Q
from ideation.predict.params import params_path

BENCH = "^CRSLDX"
BENCH_NAME = "Nifty 500"
MODELS = {"1Y": "P1_COMP_EW", "3M": "T_EW_SIGNPRIOR"}


@dataclass
class Context:
    base: Base
    today: date
    """The day the question is asked; prices end at ``base.as_of``."""
    settings: Any = None
    frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    params: dict[str, pd.DataFrame] = field(default_factory=dict)
    """horizon -> every model input per company (``predict/params.py``)."""
    predict_run: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    """horizon -> out-of-sample record of the shipped model."""
    promoted: int = 0
    trials: int = 0

    @property
    def as_of(self) -> date:
        return self.base.as_of

    @cached_property
    def bench(self) -> pd.Series:
        """Nifty 500 closes on the price panel's sessions."""
        b = self.frames["index"]
        b = b[b["code"] == BENCH]
        s = pd.Series(b["value"].to_numpy(dtype=float), index=np.asarray(b["date"].tolist(), dtype="datetime64[D]"))
        return s.reindex(self.base.prices.sessions).ffill()

    @cached_property
    def _split(self) -> dict[str, dict[int, pd.DataFrame]]:
        return {}

    def rows(self, name: str, company_id: int) -> pd.DataFrame:
        """One company's rows of a frame."""
        if name not in self._split:
            df = self.frames.get(name, pd.DataFrame())
            self._split[name] = {} if df.empty else {int(k): g for k, g in df.groupby("company_id", sort=False)}
        df = self.frames.get(name, pd.DataFrame())
        return self._split[name].get(int(company_id), df.iloc[:0])

    def company(self, company_id: int) -> Company:
        return Company(self, int(company_id))


OVERLAP = {"1Y": 1, "3M": 3}
"""Monthly test dates with three-month holding periods overlap, so about one in three is independent."""


def evidence_of(rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Rank correlation of the shipped model with later returns, per horizon, over the test dates that count."""
    out = {}
    for h, trial in MODELS.items():
        r = rows[rows["trial"] == trial]
        if r.empty or pd.isna(r["ic"].iloc[0]):
            continue
        r = r.iloc[0]
        ic = {k: float(v) for k, v in json.loads(r["ic"]).items() if v is not None}
        years = json.loads(r["years"]) if isinstance(r["years"], str) else None
        if years:
            ic = {k: v for k, v in ic.items() if int(k[:4]) in {int(y) for y in years}}
        elif isinstance(r["lo"], str):
            ic = {k: v for k, v in ic.items() if r["lo"] <= k <= r["hi"]}
        v = np.array(list(ic.values()))
        if len(v):
            se = float(v.std(ddof=1) / np.sqrt(len(v) / OVERLAP[h])) if len(v) > 1 else None
            out[h] = {"trial": trial, "n": len(v), "ic": float(v.mean()), "se": se, "first": min(ic), "last": max(ic),
                      "share_positive": float((v > 0).mean() * 100)}  # fmt: skip
    return out


def load_context(ses: Any, settings: Any, base: Base, ids: list[int], today: date) -> Context:
    ids = sorted({int(i) for i in ids})
    symbols = base.table.loc[ids, "symbol"].tolist()
    a = base.as_of

    def get(q: Any, **p: Any) -> pd.DataFrame:
        return ses.copy_arrow(q, p or None).to_pandas()

    c = Context(base, today, settings)
    f = c.frames
    f["profile"] = get(Q.AGENT_DIRECTORY).query("company_id in @ids")
    f["index"] = get(Q.AGENT_INDEX, codes=[BENCH], since=date.fromisoformat(str(base.prices.sessions[0])))
    f["valuation"] = get(Q.AGENT_VALUATION, ids=ids, since=a - timedelta(days=5 * 365))
    f["own"] = get(Q.AGENT_SHAREHOLDING, ids=ids, since=a - timedelta(days=3 * 366))
    f["actions"] = get(Q.AGENT_ACTIONS, ids=ids, since=a - timedelta(days=5 * 366))
    f["events"] = get(Q.AGENT_EVENTS, ids=ids, since=a - timedelta(days=2 * 366))
    f["announcements"] = get(Q.AGENT_ANNOUNCEMENTS, ids=ids, since=(a - timedelta(days=2 * 366)).isoformat())
    f["ratings"] = get(Q.AGENT_RATINGS, ids=ids)
    from ideation.agents.relative import nearest  # needs Company, which is defined below

    rivals = {i for x in ids for i in nearest(c.company(x), 3)}
    f["documents"] = get(Q.AGENT_DOCUMENTS, ids=sorted(rivals | set(ids)))
    f["gaps"] = get(Q.AGENT_GAPS, ids=ids)
    f["rotation"] = get(Q.AGENT_ROTATION)
    f["ideas"] = get(Q.AGENT_IDEAS)
    by_symbol = {s: i for i, s in zip(ids, symbols, strict=True)}
    deals = get(Q.AGENT_DEALS, symbols=symbols, since=a - timedelta(days=183))
    f["deals"] = deals.assign(company_id=deals["symbol"].map(by_symbol))
    until = max(a, today)
    f["estimates"] = get(Q.AGENT_ESTIMATES, ids=ids, today=today, since=today - timedelta(days=45))
    f["insiders"] = get(Q.AGENT_INSIDERS, ids=ids, since=a - timedelta(days=365), until=a)
    # filings are dated by their quarter end, and a few for the running quarter are already in
    quarter_end = date(today.year + (today.month > 9), (today.month + 2) // 3 * 3 % 12 + 1, 1) - timedelta(days=1)
    f["holders"] = get(Q.AGENT_HOLDERS, ids=ids, since=a - timedelta(days=300), until=quarter_end)
    f["funds"] = get(Q.AGENT_FUNDS, ids=ids, since=a - timedelta(days=200), until=until)
    f["fund_houses"] = get(Q.AGENT_FUND_HOUSES)
    for key, q in (("futures", Q.AGENT_FUTURES), ("spot", Q.AGENT_SPOT)):
        x = get(q, symbols=symbols, since=a - timedelta(days=50), until=a)
        f[key] = x.assign(company_id=x["symbol"].map(by_symbol))
    run = get(Q.AGENT_PREDICT_RUN)
    if len(run):
        c.predict_run = run.iloc[0].to_dict()
        f["predictions"] = get(Q.AGENT_PREDICTIONS, run_id=int(run["run_id"].iloc[0]), ids=ids)
    c.evidence = evidence_of(get(Q.AGENT_MODEL_EVIDENCE, trials=list(MODELS.values())))
    status = get(Q.AGENT_MODEL_STATUS)
    c.trials = int(status["count"].sum())
    c.promoted = int(status.loc[status["status"] == "promoted", "count"].sum())
    for h in MODELS:
        path = params_path(settings.data_dir, base.snap_id, h)
        if path.is_file():
            df = pd.read_parquet(path)
            c.params[h] = df[df["company_id"].isin(ids)]
    return c


@dataclass
class Company:
    ctx: Context
    id: int

    @cached_property
    def row(self) -> pd.Series:
        """This company's row of the comparable measures table."""
        return self.ctx.base.table.loc[self.id]

    @property
    def symbol(self) -> str:
        return str(self.row["symbol"])

    @property
    def name(self) -> str:
        return str(self.row["name"])

    @cached_property
    def price_events(self) -> dict[str, pd.Series]:
        """Demergers, corrected notices and unexplained moves of the last year, by kind (``agents/actions.py``)."""
        since = self.ctx.as_of - timedelta(days=365)
        found = {k: self.ctx.base.prices.event(self.id, k, since) for k in ("demerger", "notice", "odd")}
        return {k: v for k, v in found.items() if v is not None}

    @property
    def lender(self) -> bool:
        return bool(self.row["lender"])

    @cached_property
    def facts(self) -> pd.DataFrame:
        return self.ctx.base.rows(self.id)

    @cached_property
    def _years(self) -> tuple[pd.DataFrame, pd.Series | None]:
        return lines.annual_frame(self.facts)

    @property
    def years(self) -> pd.DataFrame:
        """Fiscal years, oldest first, one column per line."""
        return self._years[0]

    @property
    def interim(self) -> pd.Series | None:
        """Balance sheet newer than the last fiscal year, if there is one."""
        return self._years[1]

    @cached_property
    def quarters(self) -> pd.DataFrame:
        q = lines.frame(self.facts, "Q")
        return q[q["np"].notna()]

    @cached_property
    def basis(self) -> str:
        b = self.ctx.base.basis
        r = b[b["company_id"] == self.id]
        return "consolidated" if len(r) and r["basis_a"].iloc[0] == "C" else "standalone"

    @cached_property
    def group(self) -> tuple[str, str, pd.Index]:
        """The narrowest class with enough companies to compare with: (level, name, company ids)."""
        return universe.compare_group(self.ctx.base.table, self.id)

    def rows(self, name: str) -> pd.DataFrame:
        return self.ctx.rows(name, self.id)

    def px(self, name: str = "px") -> pd.Series:
        return self.ctx.base.prices.of(self.id, name)

    def number(self, metric: str) -> float | None:
        v = self.row.get(metric)
        return None if v is None or pd.isna(v) else float(v)

    def standing(self, metric: str) -> dict[str, float] | None:
        return universe.standing(self.ctx.base.table, self.id, metric, self.group[2])


def core_profit(f: pd.DataFrame) -> pd.Series:
    """Profit for the company's own shareholders, one-off items left out where the source separates them."""
    return f["np_pe"].fillna(f["np_own"]).fillna(f["np"])


def fy(d: date) -> str:
    """31 Mar 2026 -> FY26."""
    end = d.year if d.month <= 3 else d.year + 1
    return f"FY{end % 100:02d}"


def quarter(d: date) -> str:
    """30 Sep 2026 -> Q2 FY27."""
    return f"Q{(d.month - 4) % 12 // 3 + 1} {fy(d)}"
