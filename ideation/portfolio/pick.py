"""Single-stock pick for small capital (03 §D3): eligibility, single-asset risk-adjusted rank, integer shares, ETF line."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ideation.portfolio import costs as cm
from ideation.portfolio.engine import BLInputs
from ideation.report.portfolio import buy_rate

CONV_RANK = {"Low": 0, "Medium": 1, "High": 2}
CONCENTRATION_WARNING = (
    "CONCENTRATION WARNING: this is ONE stock. It carries all idiosyncratic risk; a single name can lose a third or more "
    "of its value in a year (see the backtested distribution). Do not treat it as a portfolio."
)


def max_shares(price: float, capital: float, c: dict[str, Any]) -> int:
    """Largest n with n*price + buy costs <= capital."""
    if price <= 0:
        return 0
    n = math.floor(capital / (price * (1 + buy_rate(c))))
    while n > 0 and n * price + cm.buy_cost(n * price, c) > capital + 1e-9:
        n -= 1
    return max(n, 0)


def eligible(fr: pd.DataFrame, capital: float, pick_cfg: dict[str, Any], c: dict[str, Any]) -> pd.Series:
    """Conviction >= Medium, not OOD, no risk flags, ADV20 >= Rs 2 cr, price <= C (>= 1 share incl. costs)."""
    need = CONV_RANK[pick_cfg["min_conviction"]]
    conv = fr["conviction"].map(lambda x: CONV_RANK.get(str(x).split(" ")[0], -1))
    no_flags = fr["flags"].map(lambda f: len(f) == 0 if isinstance(f, (list, tuple, np.ndarray)) else not f)
    one = fr["price"].map(lambda p: max_shares(float(p), capital, c) >= 1)
    return (conv >= need) & (~fr["ood"].astype(bool)) & no_flags & (fr["adv20_cr"] >= pick_cfg["min_adv20_cr"]) & one


def rank_pick(
    fr: pd.DataFrame, inp: BLInputs, capital: float, cfg: dict[str, Any], c: dict[str, Any], rf: float
) -> pd.DataFrame:
    """Eligible names ranked by ``(mu_BL - Rf) / sigma``; the tie band prefers <= 20% cash residue, then liquidity.

    ``alpha/sigma`` is printed beside it: with tiny views the BL ranking mostly reflects beta (prior), not the signal."""
    pc = cfg["pick"]
    ok = eligible(fr, capital, pc, c)
    ids = list(fr.index[ok & fr.index.isin(inp.mu.index)])
    if not ids:
        return pd.DataFrame()
    sig = pd.Series(np.sqrt(np.diag(inp.Sigma.to_numpy())), index=inp.Sigma.index).loc[ids]
    rows = pd.DataFrame({"symbol": fr.loc[ids, "symbol"], "price": fr.loc[ids, "price"], "mu_bl": inp.mu.loc[ids], "sigma": sig,
                         "alpha": inp.alpha.loc[ids], "beta": fr.loc[ids, "beta"], "adv20_cr": fr.loc[ids, "adv20_cr"]})  # fmt: skip
    rows["score"] = (rows["mu_bl"] - rf) / rows["sigma"]
    rows["alpha_per_sigma"] = rows["alpha"] / rows["sigma"]
    rows["shares"] = [max_shares(float(p), capital, c) for p in rows["price"]]
    rows["invested"] = rows["shares"] * rows["price"]
    rows["buy_cost"] = [cm.buy_cost(float(a), c) for a in rows["invested"]]
    rows["cash_left"] = capital - rows["invested"] - rows["buy_cost"]
    rows["cash_frac"] = rows["cash_left"] / capital
    rows["round_trip_pct"] = [(cm.round_trip(float(a), c) / capital) for a in rows["invested"]]
    rows = rows.sort_values("score", ascending=False)
    best = float(rows["score"].iloc[0])
    tie = rows["score"] >= best - pc["rank_tie_band"] * abs(best)
    head = rows[tie].assign(_pref=lambda d: (d["cash_frac"] <= pc["cash_residue_pref"]).astype(int))
    head = head.sort_values(["_pref", "cash_frac", "adv20_cr"], ascending=[False, True, False]).drop(columns="_pref")
    out = pd.concat([head, rows[~tie]])
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def etf_alternative(etf: pd.DataFrame, capital: float, pc: dict[str, Any], c: dict[str, Any]) -> dict[str, Any] | None:
    """Informational Nifty 50/500 index ETF line. ``etf``: symbol, price, adv20_cr (from bhav). 'Cheapest' = lowest user-supplied
    expense ratio if configured, else lowest round-trip cost % at this capital, then deepest ADV."""
    if etf is None or not len(etf):
        return None
    er = pc.get("etf_expense_ratio_pct") or {}
    rows = []
    for r in etf.itertuples():
        if r.adv20_cr < pc["etf_min_adv_cr"]:
            continue
        n = max_shares(float(r.price), capital, c)
        if n < 1:
            continue
        amt = n * float(r.price)
        rows.append({"symbol": r.symbol, "price": float(r.price), "shares": n, "amount": amt, "round_trip_pct": cm.round_trip(amt, c) / capital,
                     "adv20_cr": float(r.adv20_cr), "er": er.get(r.symbol)})  # fmt: skip
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d["er_key"] = d["er"].map(lambda x: float("inf") if x is None else float(x))
    d = d.sort_values(["er_key", "round_trip_pct", "adv20_cr"], ascending=[True, True, False])
    best = d.iloc[0].drop("er_key").to_dict()
    best["basis"] = (
        "expense ratio (user config)"
        if best["er"] is not None
        else "lowest round-trip cost at this capital, then ADV (expense ratios are not in the lake)"
    )
    return best
