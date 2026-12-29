"""Two price levels per company over the last five years, stitched across renames, cached per snapshot.

``px`` is adjusted for splits, bonuses and demergers: it matches a price chart and is used for levels and indicators.
``tr`` also adds back dividends: it is used for returns. Both are on the anchor's basis, so the last value is the
last close. ``equity.v_prices_adjusted`` is not used: it breaks across symbol changes and demergers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SESSIONS = 1260
LEVEL_KINDS = ("split", "bonus", "jump")
FIELDS = ("px", "tr", "close_raw", "value_cr", "deliv")


@dataclass(frozen=True)
class Prices:
    anchor: date
    sessions: np.ndarray  # datetime64[D] ascending
    company_ids: np.ndarray
    security_ids: np.ndarray
    px: np.ndarray  # (sessions, companies)
    tr: np.ndarray
    close_raw: np.ndarray
    value_cr: np.ndarray
    deliv: np.ndarray

    @cached_property
    def _col(self) -> dict[int, int]:
        return {int(c): i for i, c in enumerate(self.company_ids)}

    def has(self, company_id: int) -> bool:
        return int(company_id) in self._col

    def of(self, company_id: int, name: str = "px") -> pd.Series:
        """One company's series without missing days; empty when the company has no price history."""
        if not self.has(company_id):
            return pd.Series(dtype=float)
        s = pd.Series(getattr(self, name)[:, self._col[int(company_id)]].astype(float), index=self.sessions)
        return s.dropna()

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "prices_axes.npz", sessions=self.sessions, company_ids=self.company_ids,
                 security_ids=self.security_ids, anchor=np.array(self.anchor.isoformat()))  # fmt: skip
        for f in FIELDS:
            np.save(folder / f"prices_{f}.npy", getattr(self, f).astype("float32"))

    @classmethod
    def load(cls, folder: Path) -> Prices:
        ax = np.load(folder / "prices_axes.npz")
        arr = {f: np.load(folder / f"prices_{f}.npy", mmap_mode="r") for f in FIELDS}
        return cls(date.fromisoformat(str(ax["anchor"])), ax["sessions"], ax["company_ids"], ax["security_ids"], **arr)


def split_level(
    close_raw: np.ndarray, sessions: np.ndarray, security_ids: np.ndarray, factors: pd.DataFrame
) -> np.ndarray:
    """Raw closes times every split-type factor that takes effect after the row."""
    lf = np.zeros(close_raw.shape)
    if len(factors):
        col = np.searchsorted(security_ids, factors["security_id"].to_numpy(dtype="int64"))
        col_c = np.minimum(col, len(security_ids) - 1)
        eff = np.asarray(factors["eff_date"].tolist(), dtype="datetime64[D]")
        row = np.searchsorted(sessions, eff, side="left")
        ok = (security_ids[col_c] == factors["security_id"].to_numpy(dtype="int64")) & (row > 0) & (row < len(sessions))
        np.add.at(lf, (row[ok], col_c[ok]), np.log(factors["factor"].to_numpy(dtype=float)[ok]))
    after = np.cumsum(lf[::-1], axis=0)[::-1] - lf
    return close_raw * np.exp(after)


def main_security(securities: pd.DataFrame, security_ids: np.ndarray, value_cr: np.ndarray) -> pd.DataFrame:
    """One security per company: the one traded most in the last quarter among those the panel holds."""
    link = securities[securities["company_id"].notna()].sort_values("valid_from", kind="stable")
    link = link.drop_duplicates("security_id", keep="last")[["security_id", "company_id"]]
    recent = pd.DataFrame(
        {"security_id": security_ids, "col": np.arange(len(security_ids)), "v": value_cr[-63:].sum(axis=0)}
    )
    m = link.merge(recent, on="security_id").sort_values(["company_id", "v"], ascending=[True, False], kind="stable")
    return m.drop_duplicates("company_id", keep="first").assign(company_id=lambda d: d["company_id"].astype(int))


def build(view: Any, sessions: int = SESSIONS) -> Prices:
    p = view.price_panel(sessions)
    fac = view.factors(LEVEL_KINDS)
    fac = fac[(fac["eff_date"] <= view.anchor) & (fac["available_from"] <= fac["eff_date"])]
    px = split_level(p.close_raw, p.sessions, p.security_ids, fac)
    m = main_security(view.securities(), p.security_ids, p.value_cr)
    c = m["col"].to_numpy()
    axes = (view.anchor, p.sessions.astype("datetime64[D]"), m["company_id"].to_numpy(), m["security_id"].to_numpy())
    return Prices(*axes, *(x[:, c] for x in (px, p.close_adj, p.close_raw, p.value_cr, p.deliv)))
