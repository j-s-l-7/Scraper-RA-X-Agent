"""Live inputs for ``portfolio`` / ``pick``: the latest predict run + ideas, adjusted-price returns for Sigma, trial IC, ETF quotes."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ideation.portfolio import bl

NEEDED = ["company_id", "symbol", "p", "c_conf", "lo", "hi", "ood", "security_id", "industry_group", "mcap_pit_cr", "adv20_cr",
          "last_close", "series", "feat_complete_share", "beta", "vol", "neutral_p_bvls", "flags"]  # fmt: skip


def candidates(
    pred: pd.DataFrame, cfg: dict[str, Any], ideas_cfg: dict[str, Any], *, ideas_longs: list[int] | None = None
) -> pd.DataFrame:
    """Candidate frame indexed by company_id. OOD names never enter (size 0). Selection is by the NEUTRAL rank (top N) united with
    the 1Y long ideas (which were ranked by the raw score), because selecting only by raw score would bring the low-beta tilt back."""
    o = cfg["optimiser"]
    d = pred.copy()
    ok = (
        (~d["ood"].astype(bool))
        & d["series"].isin(ideas_cfg["series"])
        & (d["mcap_pit_cr"] >= ideas_cfg["min_mcap_cr"])
        & (d["adv20_cr"] >= ideas_cfg["min_adv_cr"])
        & (d["last_close"] >= ideas_cfg["min_price"])
        & (d["feat_complete_share"].fillna(0) >= ideas_cfg["min_feat_complete"])
        & d[["beta", "vol", "neutral_p_bvls", "last_close"]].notna().all(axis=1)
    )
    d = d[ok]
    top = d.sort_values("neutral_p_bvls", ascending=False).head(o["candidates_neutral_top"])
    keep = set(top["company_id"]) | (
        set(ideas_longs or []) & set(d["company_id"]) if o["candidates_idea_longs"] else set()
    )
    d = d[d["company_id"].isin(keep)].drop_duplicates("company_id")
    z80 = cfg["bl"]["conformal_z80"]
    out = pd.DataFrame({
        "symbol": d["symbol"], "group": d["industry_group"], "price": d["last_close"], "adv20_cr": d["adv20_cr"], "beta": d["beta"],
        "vol": d["vol"], "neutral_p": d["neutral_p_bvls"], "p_raw": d["p"], "c_conf": d["c_conf"].fillna(1.0),
        "band_sd": (d["hi"] - d["lo"]) / (2 * z80), "security_id": d["security_id"], "ood": d["ood"].astype(bool),
        "flags": d["flags"].map(lambda f: list(f) if f is not None else []),
    }).set_index(d["company_id"].astype(int))  # fmt: skip
    return out.sort_index()


def log_returns(view: Any, sessions: int, security_ids: list[int]) -> pd.DataFrame:
    """Daily log returns of the split/bonus/dividend-adjusted close, sessions x security_id (PIT view)."""
    px = view.prices_adj(sessions + 5)[["security_id", "date", "close_adj"]]
    px = px[px["security_id"].isin(security_ids)]
    w = (
        px.pivot_table(index="date", columns="security_id", values="close_adj", aggfunc="last")
        .sort_index()
        .tail(sessions + 1)
    )
    return np.log(w).diff().iloc[1:]


def trial_ic(conn: Any, family: str, name: str) -> tuple[float, int, list[str]]:
    """Mean OOS rank IC of the shipped trial over its counted, unsealed anchors, read from the stored OOS rows (no labels)."""
    from ideation.labels.loader import is_sealed
    from ideation.report import store as rstore

    row = conn.execute("select trial_id, config_json from ideation.experiment_trial where family = %s and config_json->>'id' = %s",
                       (family, name)).fetchone()  # fmt: skip
    tid, cfg = int(row[0]), row[1]
    oos = rstore.oos(conn, tid)
    anchors = sorted(oos["anchor"].unique())
    if family == "1Y-june":
        years = {int(y) for y in cfg["counted_tests"]}
        counted = [a for a in anchors if a.year in years]
    else:
        lo, hi = pd.Timestamp(cfg["counted_oos"]["start"]), pd.Timestamp(cfg["counted_oos"]["end"])
        counted = [a for a in anchors if lo <= a <= hi]
    counted = [a for a in counted if not is_sealed(a.date(), "1Y" if family == "1Y-june" else "3M")]
    return bl.ic_from_oos(oos, counted), tid, [str(a.date()) for a in counted]


def etf_quotes(view: Any, symbols: list[str]) -> pd.DataFrame:
    raw = view.prices_raw(20, columns=["security_id", "date", "symbol", "close", "turnover_lacs"])
    raw = raw[raw["symbol"].isin(symbols)]
    if raw.empty:
        return pd.DataFrame(columns=["symbol", "price", "adv20_cr"])
    last = raw.sort_values("date").groupby("symbol").tail(1).set_index("symbol")["close"]
    adv = raw.groupby("symbol")["turnover_lacs"].sum() / raw["date"].nunique() / 100.0
    return pd.DataFrame(
        {"symbol": last.index, "price": last.to_numpy(float), "adv20_cr": adv.reindex(last.index).to_numpy(float)}
    )


def latest_ideas_1y(conn: Any) -> pd.DataFrame:
    rows = conn.execute(
        "select company_id, symbol, side, rank, conviction, exp_ret_lo, exp_ret_mid, exp_ret_hi, flags, risks, invalidation, thesis"
        " from ideation.v_latest_ideas where horizon = '1Y' and side = 'long'").fetchall()  # fmt: skip
    return pd.DataFrame(rows, columns=["company_id", "symbol", "side", "rank", "conviction", "lo", "alpha", "hi", "flags", "risks",
                                       "invalidation", "thesis"])  # fmt: skip


def as_date(x: Any) -> date:
    return x if isinstance(x, date) else pd.Timestamp(x).date()
