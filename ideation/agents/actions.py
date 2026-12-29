# ruff: noqa: E501
"""Corrections to the snapshot's price adjustment, taken from NSE's own notices. Research pages only.

The snapshot factors (``ideation/lake/prices.py``) feed features and labels and are not touched. They miss two things
that a reader would see at once: a bonus the vendor left out when the share also moved a lot that day (BOSCHLTD
2026-12-23, 3:1 bonus with a 10-to-2 split), and every demerger (VEDL 2026-04-30 looks like a 65% crash).
"""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

NEAR_DAYS = 12
"""A vendor's date can differ from NSE's by a few sessions."""
BETTER_BY = 0.05
"""The notice must explain the observed move better than the applied factor by this much (log)."""
ODD_MOVE = 0.35
ODD_SESSIONS = 252
_BONUS = re.compile(r"BONUS[^0-9]{0,12}(\d+)\s*:\s*(\d+)")
_SPLIT = re.compile(
    r"(?:SPL\w*|SUB-?\s?DI?V\w*).*?(?:FRM|FROM|FR)?\s*R[SE]\.?\s*(\d+(?:\.\d+)?).*?\bTO\s*(?:R[SE]\.?)?\s*(\d+(?:\.\d+)?)"
)
_SPECIAL_DIVIDEND = re.compile(r"SPL?\.?[ -]?DI?V|SPECIAL")
COLUMNS = ["security_id", "eff_date", "factor", "kind", "notice"]


def ratio_of(purpose: str) -> float | None:
    """price after / price before for the bonuses and splits a notice names, or None."""
    text, out, hit = str(purpose).upper(), 1.0, False
    if re.search(r"NCRPS|PREF", text):  # the bonus is in preference shares
        return None
    for m in _BONUS.finditer(text):
        new, held = int(m[1]), int(m[2])
        if new and held:
            out, hit = out * held / (new + held), True
    m = None if _SPECIAL_DIVIDEND.search(text) and "BONUS" not in text else _SPLIT.search(text)
    if m and float(m[1]) > float(m[2]) > 0:
        out, hit = out * float(m[2]) / float(m[1]), True
    return out if hit else None


def securities_on(notices: pd.DataFrame, securities: pd.DataFrame) -> pd.Series:
    """The security that traded under the notice's symbol on its ex-date (missing when there is none)."""
    s = securities[["symbol", "security_id", "valid_from", "valid_to"]]
    m = notices[["symbol", "ex_date"]].reset_index().merge(s, on="symbol")
    lo, hi, d = (pd.to_datetime(m[c]) for c in ("valid_from", "valid_to", "ex_date"))
    m = m[(lo <= d) & (hi.isna() | (hi >= d - timedelta(days=NEAR_DAYS)))].drop_duplicates("index", keep="last")
    return m.set_index("index")["security_id"].reindex(notices.index)


def corrections(
    notices: pd.DataFrame, securities: pd.DataFrame, factors: pd.DataFrame, close_raw: np.ndarray,
    sessions: np.ndarray, security_ids: np.ndarray,
) -> pd.DataFrame:  # fmt: skip
    """Extra factors: security_id, eff_date, factor, kind (notice or demerger), notice."""
    n = notices.assign(security_id=securities_on(notices, securities)).dropna(subset=["security_id"])
    col = {int(s): i for i, s in enumerate(security_ids)}
    sess = sessions.astype("datetime64[D]")
    applied = {int(k): (np.asarray(g["eff_date"].tolist(), dtype="datetime64[D]"), g["factor"].to_numpy(dtype=float))
               for k, g in factors.groupby("security_id")}  # fmt: skip
    out: list[dict[str, Any]] = []

    def move(c: np.ndarray, day: np.datetime64) -> tuple[int, float] | None:
        """(row, last close before) of the first session traded on or after ``day``."""
        j = int(np.searchsorted(sess, day))
        while j < len(sess) and not np.isfinite(c[j]):
            j += 1
        before = np.flatnonzero(np.isfinite(c[:j]))
        return (j, float(c[before[-1]])) if j < len(sess) and len(before) else None

    for (sid, ex), g in n.groupby(["security_id", "ex_date"], sort=True):
        i = col.get(int(sid))
        if i is None:
            continue
        c, day = close_raw[:, i], np.datetime64(ex, "D")
        text = "; ".join(dict.fromkeys(g["purpose"]))
        parsed = [r for r in (ratio_of(p) for p in dict.fromkeys(g["purpose"])) if r]
        days, facs = applied.get(int(sid), (np.array([], dtype="datetime64[D]"), np.array([])))
        near = np.abs((days - day).astype(int)) <= NEAR_DAYS
        if parsed:
            told, done = float(np.prod(parsed)), float(np.prod(facs[near])) if near.any() else 1.0
            at = move(c, days[near].max() if near.any() else day)
            if at:
                seen = float(np.log(c[at[0]] / at[1]))
                missing = told < done / (1 + BETTER_BY)  # a notice completes the applied factor, it never undoes it
                if missing and abs(seen - np.log(told)) + BETTER_BY < abs(seen - np.log(done)):
                    out.append(
                        {
                            "security_id": int(sid),
                            "eff_date": sess[at[0]],
                            "factor": told / done,
                            "kind": "notice",
                            "notice": text,
                        }
                    )
        if g["purpose"].str.contains("DEMERG", case=False).any():
            at = move(c, day)
            opened = g["open"].dropna()
            if at and len(opened) and not near.any():
                f = float(opened.iloc[0]) / at[1]
                if 0 < f < 0.995:
                    out.append(
                        {
                            "security_id": int(sid),
                            "eff_date": sess[at[0]],
                            "factor": f,
                            "kind": "demerger",
                            "notice": text,
                        }
                    )
    return pd.DataFrame(out, columns=COLUMNS)


def odd_moves(px: np.ndarray, sessions: np.ndarray) -> list[tuple[Any, float]]:
    """Per column: the latest session of the last year with a move no notice explains, and its size; (None, nan) if none."""
    out: list[tuple[Any, float]] = []
    for c in range(px.shape[1]):
        ok = np.flatnonzero(np.isfinite(px[:, c]) & (px[:, c] > 0))
        r = np.diff(np.log(px[ok, c].astype(float)))
        hit = np.flatnonzero((np.abs(r) > ODD_MOVE) & (ok[1:] >= len(sessions) - ODD_SESSIONS))
        out.append(
            (sessions[ok[hit[-1] + 1]].astype(object), float(np.expm1(r[hit[-1]]))) if len(hit) else (None, np.nan)
        )
    return out
