"""One book from a candidate frame: BL posterior -> cardinality -> restricted re-solve -> integer shares (03 §D1).

The same function serves the live ``portfolio`` command and the backtest replay, so the backtest is the live code.

Candidate frame (index = id, e.g. company_id/security_id), columns:
``symbol, group, price, adv20_cr, beta, vol, neutral_p, p_raw, c_conf, band_sd`` (``band_sd`` only for the conformal Omega).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ideation.portfolio import alloc, bl
from ideation.portfolio import costs as cm

CR = 1e7


@dataclass
class BLInputs:
    frame: pd.DataFrame
    Sigma: pd.DataFrame
    cov_diag: dict[str, Any]
    pi: pd.Series
    alpha: pd.Series
    q: pd.Series
    omega: pd.Series
    mu: pd.Series
    view_weight: pd.Series
    """tau sigma^2 / (tau sigma^2 + Omega): the weight the posterior gives each view."""
    params: dict[str, Any] = field(default_factory=dict)


def compute_bl(
    frame: pd.DataFrame, rets: pd.DataFrame, cfg: dict[str, Any], *, ic: float, omega_mode: str | None = None,
    rf_penalty: bool | None = None, tau: float | None = None,
) -> BLInputs:  # fmt: skip
    """CAPM prior + neutral-alpha views + Omega + posterior for every row of ``frame`` (units: annual total return)."""
    b = cfg["bl"]
    tau = b["tau"] if tau is None else tau
    mode = omega_mode or b["omega_mode"]
    rfp = b["rf_penalty"] if rf_penalty is None else rf_penalty
    R = rets.reindex(columns=frame.index)
    S, diag = bl.estimate_cov(R, frame["beta"], frame["vol"], min_obs=b["cov_min_obs"], ridge=b["ridge"])
    sigma = pd.Series(np.sqrt(np.diag(S.to_numpy())), index=S.index)
    pi = bl.capm_prior(frame["beta"], b["rf"], b["erp"], tuple(b["beta_clip"]))
    alpha = bl.neutral_alpha(frame["neutral_p"], sigma, ic, b["alpha_cap"])
    q = bl.apply_rf_penalty(pi + alpha, frame["p_raw"], rfp, b["rf_penalty_p"])
    band_sd = frame["band_sd"] if "band_sd" in frame else None
    om = bl.omega_diag(sigma**2, tau, frame["c_conf"].fillna(1.0), mode, band_sd=band_sd)
    mu, _ = bl.posterior(pi, S, q, om, tau)
    vw = (tau * sigma**2) / (tau * sigma**2 + om)
    return BLInputs(frame, S, diag, pi, alpha, q, om, mu, vw,
                    {"tau": tau, "omega_mode": mode, "rf_penalty": bool(rfp), "ic": float(ic)})  # fmt: skip


def liquidity_cap(adv20_cr: pd.Series, capital: float, frac: float) -> pd.Series:
    return frac * adv20_cr * CR / capital


def build_book(
    inp: BLInputs, capital: float, prof: dict[str, Any], cfg: dict[str, Any], costs: dict[str, Any], *,
    w_prev: pd.Series | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Continuous weights -> top-K -> restricted re-solve -> MILP shares. Returns the holdings and portfolio stats."""
    o, a = cfg["optimiser"], cfg["allocation"]
    fr = inp.frame
    ticket = cm.min_ticket(costs)
    k = alloc.cardinality(capital, prof["target_names"], ticket)
    cap_eff = alloc.effective_cap(prof["cap"], capital, ticket, k, o["cap_slack"])
    liq = liquidity_cap(fr["adv20_cr"], capital, o["liquidity_adv_fraction"])
    cap_i = np.minimum(cap_eff, liq)
    elig = (fr["price"] <= cap_eff * capital) & (cap_i * capital >= ticket) & (fr["price"] > 0)
    ids = list(fr.index[elig])
    notes: list[str] = []
    if len(ids) < max(2, k):
        notes.append(f"only {len(ids)} eligible names for K={k}")
    mu = inp.mu.loc[ids]
    S = inp.Sigma.loc[ids, ids]
    kw = dict(
        lam=prof["lambda"],
        beta=fr["beta"],
        beta_band=o["beta_band"],
        vol=fr["vol"],
        vol_neutral=o["wavg_vol_le_candidate_ew"],
    )
    wprev = w_prev.reindex(ids).fillna(0.0) if w_prev is not None and len(w_prev) else None
    first = bl.optimise(
        mu,
        S,
        cap=cap_i.loc[ids],
        w_prev=wprev,
        kappa=o["kappa_oneway"],
        turnover_cap=o["turnover_cap"] if wprev is not None else None,
        **kw,
    )
    top = list(first.w.sort_values(ascending=False).index[:k])
    cap_k = np.maximum(cap_i.loc[top], 1.0 / len(top) * 1.001)  # K names must be able to sum to 1
    second = bl.optimise(mu.loc[top], S.loc[top, top], cap=cap_k, w_prev=wprev.loc[top] if wprev is not None else None,
                         kappa=o["kappa_oneway"], turnover_cap=None, drop_below=o["drop_below"] if k > 8 else 0.0, **kw)  # fmt: skip
    wc = second.w[second.w > 0]
    price = fr.loc[wc.index, "price"].to_numpy(float)
    al = alloc.allocate(
        wc.to_numpy(), price, capital, cap_eff, costs, lambda_cash=a["lambda_cash"], time_limit_s=a["milp_time_limit_s"]
    )
    held = al.shares > 0
    hid = list(wc.index[held])
    amount = pd.Series(al.amount[held], index=hid)
    wa = amount / capital
    sells = sum(cm.sell_cost(float(x), costs) for x in amount)
    rt = float(al.buy_costs + sells)
    stats = bl.port_stats(wa / wa.sum() if wa.sum() else wa, inp.mu, inp.Sigma, fr["beta"], 0.0)
    invested = float(wa.sum())
    exp_ret = float((wa * inp.mu.loc[hid]).sum())
    vol_p = float(np.sqrt(wa.to_numpy() @ inp.Sigma.loc[hid, hid].to_numpy() @ wa.to_numpy())) if hid else 0.0
    beta_p = float((wa * fr.loc[hid, "beta"]).sum())
    gw = wa.groupby(fr.loc[hid, "group"]).sum() if hid else pd.Series(dtype=float)
    warn = [
        f"sector {g}: {v:.0%} of capital (> {a['sector_warning']:.0%})"
        for g, v in gw.items()
        if v > a["sector_warning"]
    ]
    if second.relaxed or first.relaxed:
        notes.append(f"beta band relaxed to {second.beta_band_used}")
    if al.status.startswith("infeasible"):
        notes.append(f"MILP {al.status}")
    holdings = pd.DataFrame({
        "symbol": fr.loc[hid, "symbol"], "group": fr.loc[hid, "group"], "shares": al.shares[held], "price": fr.loc[hid, "price"],
        "amount": amount, "weight": wa, "w_cont": wc.loc[hid], "pi": inp.pi.loc[hid], "q": inp.q.loc[hid], "alpha": inp.alpha.loc[hid],
        "omega": inp.omega.loc[hid], "mu_bl": inp.mu.loc[hid], "cap": cap_i.loc[hid], "beta": fr.loc[hid, "beta"], "vol": fr.loc[hid, "vol"],
    }).sort_values("amount", ascending=False)  # fmt: skip
    return {
        "holdings": holdings, "k": k, "cap_eff": cap_eff, "min_ticket": ticket, "n_eligible": len(ids),
        "invested": float(amount.sum()), "buy_costs": al.buy_costs, "spend": al.spend, "cash": al.cash,
        "cash_pct": al.cash / capital, "round_trip_cost": rt, "round_trip_pct": rt / capital,
        "exp_return": exp_ret, "exp_return_per_invested": exp_ret / invested * capital if invested else 0.0, "vol": vol_p, "beta": beta_p,
        "eff_n": alloc.effective_n(wa.to_numpy()), "n_names": len(hid), "sector_warnings": warn, "notes": notes,
        "opt_status": [first.status, second.status], "alloc_status": al.status, "stats_unused": stats,
        "diversification": diversification_note(capital, len(hid), alloc.effective_n(wa.to_numpy()), k, prof["target_names"], rt / capital),
    }  # fmt: skip


def diversification_note(capital: float, n: int, eff_n: float, k: int, target: int, rt_pct: float) -> str:
    base = f"diversification at this capital: {n} names held, effective N = {eff_n:.1f} (profile target {target}, cardinality limit K = {k})"
    if k < target:
        base += (
            f"; K is limited by the minimum ticket (about Rs {capital / k:,.0f} per name), so single-name risk is high"
        )
    return base + f"; est. round-trip cost {rt_pct:.2%} of capital"


def view_sensitivity(
    frame: pd.DataFrame, rets: pd.DataFrame, cfg: dict[str, Any], ic: float, prof: dict[str, Any]
) -> pd.DataFrame:
    """How much the views matter: per Omega setting, mean view weight, and L1 distance of the continuous weights to the
    no-view (Q = pi) weights. RF penalty both ways is included (default off)."""
    rows = []
    base = compute_bl(frame, rets, cfg, ic=0.0, omega_mode="c3")  # ic = 0 => Q = pi
    o = cfg["optimiser"]
    kw = dict(
        lam=prof["lambda"],
        cap=prof["cap"] * 1.0,
        beta=frame["beta"],
        beta_band=o["beta_band"],
        vol=frame["vol"],
        vol_neutral=True,
    )
    w0 = bl.optimise(base.mu, base.Sigma, **kw).w
    for mode, rfp in (("c1", False), ("c3", False), ("conformal", False), ("c3", True)):
        if mode == "conformal" and "band_sd" not in frame:
            continue
        inp = compute_bl(frame, rets, cfg, ic=ic, omega_mode=mode, rf_penalty=rfp)
        w = bl.optimise(inp.mu, inp.Sigma, **kw).w
        rows.append({"omega": mode, "rf_penalty": rfp, "mean_view_weight": float(inp.view_weight.mean()),
                     "max_abs_mu_shift": float((inp.mu - inp.pi).abs().max()), "L1_vs_no_views": float((w - w0).abs().sum())})  # fmt: skip
    return pd.DataFrame(rows)
