# ruff: noqa: E501
"""P7 unit tests: D-tests (integer feasibility, budget incl. costs, K by capital, pick eligibility) and BL units/neutrality/OOD."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ideation.portfolio import alloc, bl, engine, pick
from ideation.portfolio import costs as cm
from ideation.portfolio.config import load_costs, load_profiles, profile

pytestmark = pytest.mark.unit

CFG = load_profiles()
COSTS = load_costs()


def synth(n: int = 60, seed: int = 0, t: int = 260):
    rng = np.random.default_rng(seed)
    beta = pd.Series(rng.uniform(0.4, 1.6, n), index=range(n))
    vol = pd.Series(rng.uniform(0.2, 0.5, n), index=range(n))
    mkt = rng.normal(0, 0.01, t)
    rets = pd.DataFrame({i: beta[i] * mkt + rng.normal(0, vol[i] / np.sqrt(252) * 0.8, t) for i in range(n)})
    fr = pd.DataFrame({
        "symbol": [f"S{i}" for i in range(n)], "group": [f"G{i % 8}" for i in range(n)],
        "price": rng.uniform(20, 3000, n).round(2), "adv20_cr": rng.uniform(3, 80, n), "beta": beta, "vol": vol,
        "neutral_p": rng.uniform(0.01, 0.99, n), "p_raw": rng.uniform(0.01, 0.99, n), "c_conf": np.ones(n),
        "band_sd": np.full(n, 0.4),
        "conviction": rng.choice(["High", "Medium", "Low"], n), "flags": [[] for _ in range(n)], "ood": [False] * n,
    })  # fmt: skip
    return fr, rets


# ── D-tests ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("brokerage", [0.0, 20.0])
def test_min_ticket_and_k_by_capital(brokerage: float) -> None:
    c = {**COSTS, "brokerage_per_order_inr": brokerage}
    t = cm.min_ticket(c)
    fixed = c["dp_charge_per_scrip_sell_inr"] + brokerage * 1.18
    assert t == pytest.approx(max(1000.0, fixed / 0.01))
    assert t >= 1000
    ks = {cap: alloc.cardinality(cap, 22, t) for cap in (10_000, 100_000, 1_000_000)}
    assert ks[10_000] == int(10_000 // t) and ks[10_000] <= 6
    assert ks[1_000_000] == 22 and ks[100_000] == min(22, int(100_000 // t))
    assert ks[10_000] <= ks[100_000] <= ks[1_000_000]


def test_effective_cap_gives_small_tiers_room() -> None:
    t = cm.min_ticket(COSTS)
    k = alloc.cardinality(10_000, 22, t)
    cap = alloc.effective_cap(0.08, 10_000, t, k, 1.25)
    assert cap * k >= 1.0 and cap * 10_000 >= t  # one ticket fits and K names can sum to 100%


@pytest.mark.parametrize("capital", [10_000, 100_000, 1_000_000])
@pytest.mark.parametrize("brokerage", [0.0, 20.0])
def test_portfolio_integer_feasible_budget_and_k(capital: int, brokerage: float) -> None:
    c = {**COSTS, "brokerage_per_order_inr": brokerage}
    fr, rets = synth()
    prof = profile(CFG, "balanced")
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03)
    book = engine.build_book(inp, capital, prof, CFG, c)
    h = book["holdings"]
    assert len(h) >= 1
    assert (h["shares"] > 0).all() and (h["shares"] == h["shares"].round()).all()  # integers
    spend = float((h["shares"] * h["price"]).sum()) + sum(cm.buy_cost(float(a), c) for a in h["amount"])
    assert spend <= capital + 1e-6  # budget incl. buy costs, in rupees
    assert book["cash"] >= -1e-6 and book["cash"] == pytest.approx(capital - spend, abs=1e-3)
    assert len(h) <= book["k"] <= int(capital // cm.min_ticket(c))
    assert (h["amount"] >= cm.min_ticket(c) - 1e-6).all()
    assert (h["weight"] <= book["cap_eff"] + 1e-9).all()
    assert (h["price"] <= book["cap_eff"] * capital + 1e-9).all()
    assert book["eff_n"] <= len(h) + 1e-9 and "diversification at this capital" in book["diversification"]


def test_milp_linking_forbids_stray_shares_and_over_cap_names() -> None:
    price = np.array([50.0, 400.0, 9000.0])
    a = alloc.allocate(np.array([0.5, 0.5, 0.0]), price, 10_000, 0.6, COSTS)
    assert a.shares[2] == 0  # 9000 > cap*C
    spend = float((a.shares * price).sum()) + sum(cm.buy_cost(float(x), COSTS) for x in a.shares * price)
    assert spend <= 10_000 + 1e-9
    held = a.amount[a.shares > 0]
    assert (held >= cm.min_ticket(COSTS) - 1e-9).all()  # a held name is never below the minimum ticket


def test_pick_eligibility_and_budget() -> None:
    fr, rets = synth()
    fr.loc[0, ["conviction", "price", "adv20_cr"]] = ["High", 400.0, 50.0]
    fr.loc[1, ["conviction", "price", "adv20_cr"]] = ["High", 400.0, 50.0]
    fr.at[1, "flags"] = ["high_leverage_p90"]
    fr.loc[2, ["conviction", "price", "adv20_cr"]] = ["High", 400.0, 1.0]  # illiquid
    fr.loc[3, ["conviction", "price", "adv20_cr"]] = ["High", 400.0, 50.0]
    fr.loc[3, "ood"] = True
    fr.loc[4, ["conviction", "price", "adv20_cr"]] = ["Low", 400.0, 50.0]
    fr.loc[5, ["conviction", "price", "adv20_cr"]] = ["Medium", 5000.0, 50.0]  # price > capital
    m = pick.eligible(fr, 1000, CFG["pick"], COSTS)
    assert bool(m[0]) and not m[1] and not m[2] and not m[3] and not m[4] and not m[5]
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03)
    r = pick.rank_pick(fr, inp, 1000, CFG, COSTS, 0.07)
    assert len(r) and (r["shares"] >= 1).all()
    assert ((r["invested"] + r["buy_cost"]) <= 1000 + 1e-9).all() and (r["cash_left"] >= -1e-9).all()
    assert {1, 2, 3, 4, 5}.isdisjoint(set(r.index))


def test_etf_line_uses_configured_symbols_only() -> None:
    etf = pd.DataFrame({"symbol": ["NIFTYBEES", "ILLIQ"], "price": [279.0, 100.0], "adv20_cr": [245.0, 0.1]})
    out = pick.etf_alternative(etf, 5000, CFG["pick"], COSTS)
    assert out and out["symbol"] == "NIFTYBEES" and out["shares"] == 17


# ── BL tests ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_pi_and_q_share_units_and_alpha_is_centred() -> None:
    fr, rets = synth(400, t=300)
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03)
    b = CFG["bl"]
    assert np.allclose(inp.pi, b["rf"] + fr["beta"].clip(*b["beta_clip"]) * b["erp"])
    assert np.allclose(inp.q, inp.pi + inp.alpha)  # same units: Q = pi + alpha, annual
    assert abs(inp.alpha.mean()) < 0.005  # centred: no level shift
    assert inp.alpha.abs().max() <= b["alpha_cap"] + 1e-12
    assert (inp.mu - inp.pi).abs().max() <= inp.alpha.abs().max() + 1e-9  # the posterior moves toward Q, never past it


def test_views_use_neutral_rank_not_raw_score() -> None:
    fr, rets = synth()
    a = engine.compute_bl(fr, rets, CFG, ic=0.03)
    fr2 = fr.copy()
    fr2["p_raw"] = 1 - fr2["p_raw"]  # scrambling the raw tilted rank leaves the views untouched
    b = engine.compute_bl(fr2, rets, CFG, ic=0.03)
    assert np.allclose(a.q, b.q) and np.allclose(a.mu, b.mu)


def test_tau_invariance_when_omega_proportional_to_tau() -> None:
    fr, rets = synth()
    m1 = engine.compute_bl(fr, rets, CFG, ic=0.03, tau=0.05).mu
    m2 = engine.compute_bl(fr, rets, CFG, ic=0.03, tau=0.5).mu
    assert np.allclose(m1, m2, atol=1e-9)


def test_omega_c3_gives_smaller_view_weight_than_c1_and_posterior_variance_is_psd() -> None:
    fr, rets = synth()
    w1 = engine.compute_bl(fr, rets, CFG, ic=0.03, omega_mode="c1").view_weight
    w3 = engine.compute_bl(fr, rets, CFG, ic=0.03, omega_mode="c3").view_weight
    assert (w3 < w1).all()
    assert np.allclose(w1, 0.5, atol=1e-9) and np.allclose(w3, 0.25, atol=1e-9)  # digest 7.3: 0.5 vs 0.25 for c_i = 1
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03)
    _, var = bl.posterior(inp.pi, inp.Sigma, inp.q, inp.omega, 0.05)
    assert np.linalg.eigvalsh(var.to_numpy()).min() > -1e-10


def test_conformal_omega_makes_views_almost_vanish() -> None:
    fr, rets = synth()
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03, omega_mode="conformal")
    assert inp.view_weight.max() < 0.1 and (inp.mu - inp.pi).abs().max() < 0.005


@pytest.mark.parametrize("enabled", [False, True])
def test_rf_penalty_both_states(enabled: bool) -> None:
    fr, rets = synth()
    fr["p_raw"] = np.linspace(0.01, 0.99, len(fr))
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03, rf_penalty=enabled)
    low = fr["p_raw"] < CFG["bl"]["rf_penalty_p"]
    if enabled:
        assert (inp.q[low] <= 0).all() and (inp.q[~low] == inp.pi[~low] + inp.alpha[~low]).all()
        assert (inp.mu[low] < engine.compute_bl(fr, rets, CFG, ic=0.03, rf_penalty=False).mu[low]).all()
    else:
        assert np.allclose(inp.q, inp.pi + inp.alpha)


def test_neutrality_constraint_is_honoured_and_ood_gets_size_zero() -> None:
    fr, rets = synth()
    inp = engine.compute_bl(fr, rets, CFG, ic=0.03)
    res = bl.optimise(inp.mu, inp.Sigma, lam=2.5, cap=0.15, beta=fr["beta"], beta_band=0.10, vol=fr["vol"], vol_neutral=True)
    assert abs(float(fr["beta"] @ res.w) - 1) <= 0.10 + 1e-6 and not res.relaxed
    assert float(fr["vol"] @ res.w) <= float(fr["vol"].mean()) + 1e-6
    assert res.w.sum() == pytest.approx(1.0) and (res.w <= 0.15 + 1e-9).all()
    # OOD names are excluded upstream of the optimiser (size 0): the candidate builder drops them
    from ideation.portfolio.live import candidates

    n = len(fr)
    pred = pd.DataFrame({
        "company_id": fr.index, "symbol": fr["symbol"], "p": fr["p_raw"], "c_conf": 1.0, "lo": -0.4, "hi": 0.4,
        "ood": [i in (0, 1, 2) for i in range(n)], "security_id": fr.index, "industry_group": fr["group"], "mcap_pit_cr": 5000.0,
        "adv20_cr": fr["adv20_cr"], "last_close": fr["price"], "series": "EQ", "feat_complete_share": 1.0, "beta": fr["beta"],
        "vol": fr["vol"], "neutral_p_bvls": fr["neutral_p"], "flags": [[] for _ in range(n)],
    })  # fmt: skip
    ideas_cfg = {"min_mcap_cr": 500, "min_adv_cr": 2.0, "min_price": 20.0, "min_feat_complete": 0.6, "series": ["EQ"]}
    cand = candidates(pred, CFG, ideas_cfg, ideas_longs=[0, 1, 2, 3])
    assert not {0, 1, 2} & set(cand.index) and 3 in cand.index  # OOD never enters (size 0)
    top = pred[~pred["ood"]].sort_values("neutral_p_bvls", ascending=False).head(CFG["optimiser"]["candidates_neutral_top"])
    assert set(top["company_id"]) <= set(cand.index)  # selected by the NEUTRAL rank


def test_run_key_changes_with_params_only() -> None:
    from datetime import date

    from ideation.runs import compute_run_key

    k = lambda **p: compute_run_key("portfolio", as_of=date(2026, 11, 5), snap_id="s", config_hash="h", params=p)  # noqa: E731
    assert k(capital=1000, profile="balanced", omega="c3") == k(capital=1000, profile="balanced", omega="c3")
    assert k(capital=1000, profile="balanced", omega="c3") != k(capital=1000, profile="balanced", omega="c1")
