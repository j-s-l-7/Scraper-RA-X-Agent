"""Markdown for ``portfolio`` and ``pick`` outputs (03 §D1.4, D3). Every output carries the unpromoted-model label."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ideation.portfolio.config import UNPROMOTED


def inr(x: float) -> str:
    return f"Rs {x:,.0f}"


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(none)"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


def render_portfolio(book: dict[str, Any], meta: dict[str, Any], sens: pd.DataFrame | None) -> str:
    cap = meta["capital"]
    h = book["holdings"].copy()
    tbl = pd.DataFrame({
        "Symbol": h["symbol"], "Group": h["group"], "Shares": h["shares"].astype(int), "Price": h["price"].map(lambda x: f"{x:,.2f}"),
        "Amount": h["amount"].map(inr), "Weight": h["weight"].map(lambda x: f"{x:.1%}"), "pi": h["pi"].map(lambda x: f"{x:.1%}"),
        "alpha": h["alpha"].map(lambda x: f"{x:+.1%}"), "mu_BL": h["mu_bl"].map(lambda x: f"{x:.1%}"), "Beta": h["beta"].map(lambda x: f"{x:.2f}"),
        "Vol": h["vol"].map(lambda x: f"{x:.0%}"),
    })  # fmt: skip
    out = [f"# Model portfolio: {inr(cap)}, {meta['profile'].title()} profile, as of {meta['as_of']}", "", f"> {UNPROMOTED}", "",
           f"Horizon 1Y. Views: neutral rank (beta/vol/size/ADV-neutral), IC_neutral = {meta['ic_neutral']:.4f} "
           f"({meta['ic_note']}); Omega mode `{meta['omega_mode']}`; RF penalty {'ON' if meta['rf_penalty'] else 'off'}. "
           f"Mean view weight in the posterior: {meta['mean_view_weight']:.1%} (the rest of mu_BL is the CAPM prior).", "",
           "## Holdings", "", md_table(tbl), "", "## Summary", "",
           f"- Invested {inr(book['invested'])} in {book['n_names']} names; cash residue {inr(book['cash'])} ({book['cash_pct']:.1%}); "
           f"buy costs {inr(book['buy_costs'])}.",
           f"- Expected 1Y return (BL posterior, annual total return, cash at 0%): {book['exp_return']:.1%}; vol {book['vol']:.1%}; beta {book['beta']:.2f}.",
           f"- Estimated round-trip cost: {inr(book['round_trip_cost'])} = {book['round_trip_pct']:.2%} of capital "
           f"(buy now, sell later; DP charge Rs {meta['dp']} per scrip on the sell side).",
           f"- Cardinality K = {book['k']} (min ticket {inr(book['min_ticket'])}; profile target {meta['target_names']}); effective per-name cap "
           f"{book['cap_eff']:.1%} (profile cap {meta['profile_cap']:.0%}, raised for small capital).",
           f"- **{book['diversification']}**."]  # fmt: skip
    if meta.get("tactical_sleeve"):
        out.append(
            f"- Tactical sleeve ({meta['tactical_sleeve']:.0%} in the profile) is NOT allocated: this release builds the 1Y core only."
        )
    out += [f"- **Sector warning:** {w}." for w in book["sector_warnings"]]
    out += [f"- Note: {n}." for n in book["notes"]]
    if sens is not None and len(sens):
        s = sens.copy()
        s["mean_view_weight"] = s["mean_view_weight"].map(lambda x: f"{x:.1%}")
        s["max_abs_mu_shift"] = s["max_abs_mu_shift"].map(lambda x: f"{x:.2%}")
        s["L1_vs_no_views"] = s["L1_vs_no_views"].map(lambda x: f"{x:.2f}")
        out += [
            "",
            "## How much do the views matter? (Omega / RF-penalty sensitivity, continuous weights)",
            "",
            md_table(s),
            "",
            "`L1_vs_no_views` is the L1 distance to the portfolio with Q = pi (no views at all). Small values mean the "
            "portfolio is the CAPM prior plus risk-aware stock selection, not a signal bet.",
        ]
    out += [
        "",
        "## Method",
        "",
        "pi = Rf + beta (E[Rm] - Rf) (annual total return); Q = pi + alpha with alpha = IC_neutral x sigma x Phi^-1(neutral rank) (annual, centred); "
        "mu_BL by the Woodbury form; weights from a cvxpy (Clarabel) mean-variance problem with beta and vol neutrality constraints; top-K by weight, "
        "re-solved, then integer shares by MILP (HiGHS) under the retail cost model in `config/costs.yaml` (defaults to verify with your broker).",
        "",
        f"Run {meta['run_id']}; predict run {meta['predict_run']}; snapshot {meta['snap_id']}.",
    ]
    return "\n".join(out) + "\n"


def render_pick(res: dict[str, Any], meta: dict[str, Any]) -> str:
    cap = meta["capital"]
    out = [
        f"# Single-stock pick: {inr(cap)}, horizon 1Y, as of {meta['as_of']}",
        "",
        f"> {UNPROMOTED}",
        "",
        f"> {res['concentration_warning']}",
        "",
    ]
    if not res["rows"]:
        out += [
            "No eligible stock at this capital (conviction >= Medium, not OOD, no risk flags, ADV20 >= Rs 2 cr, 1 share affordable).",
            "",
        ]
    for i, r in enumerate(res["rows"]):
        title = "Pick" if i == 0 else f"Runner-up {i}"
        fixed = " (the fixed DP charge dominates at this size)" if cap <= 2000 else ""
        out += [f"## {title}: {r['symbol']} ({r['group']})", "",
                f"- Buy {int(r['shares'])} share(s) at about Rs {r['price']:,.2f} = {inr(r['invested'])}; cash left {inr(r['cash_left'])} ({r['cash_frac']:.0%}).",
                f"- Round-trip cost about {r['round_trip_pct']:.2%} of capital{fixed}.",
                f"- Conviction {r['conviction']}; BL posterior mu {r['mu_bl']:.1%} vs Rf {meta['rf']:.0%}; sigma {r['sigma']:.0%}; "
                f"(mu - Rf)/sigma = {r['score']:.2f}; alpha/sigma = {r['alpha_per_sigma']:.2f}; beta {r['beta']:.2f}.",
                f"- Expected band (excess vs universe median over 1Y, 80%): {r['lo']:.0%} to {r['hi']:.0%}; decile hit rate (history) {r['hit_rate']}.",
                f"- Key risk: {r['risk']}", f"- Invalidation: {r['invalidation']}", ""]  # fmt: skip
    if res.get("diag") is not None and len(res["diag"]):
        out += [
            "## Diagnostic: BL ranking vs the signal alone",
            "",
            "With views this small, (mu_BL - Rf)/sigma mostly tracks each stock's beta and volatility (the prior), not the signal. alpha/sigma "
            "is the signal-only ranking:",
            "",
            md_table(res["diag"]),
            "",
        ]
    if res.get("etf"):
        e = res["etf"]
        out += [
            "## Diversified alternative (informational)",
            "",
            f"{e['symbol']}: {int(e['shares'])} unit(s) at Rs {e['price']:,.2f} = {inr(e['amount'])}, round-trip cost about {e['round_trip_pct']:.2%}; "
            f"ADV20 Rs {e['adv20_cr']:.0f} cr. Chosen by {e['basis']}.",
            "",
        ]
    if res.get("backtest"):
        b = res["backtest"]
        out += ["## Backtested risk of a single pick", "",
                f"Replayed at {b['n_anchors']} counted June anchors; the figures rest on {b.get('n_outcomes', b['n_anchors'])} outcomes ({b.get('outcomes_basis', 'one pick a year')}) that share {b['n_anchors']} market years, so they illustrate and do not measure. "
                f"1Y outcomes: median {b['median']:.1%}, P10 {b['p10']:.1%}, P90 {b['p90']:.1%}, P(loss) {b['p_loss']:.0%}, P(< -20%) {b['p_lt_m20']:.0%}. "
                f"Random-eligible-stock null (pooled draws): median {b['null_median']:.1%}, P10 {b['null_p10']:.1%}, P90 {b['null_p90']:.1%}, "
                f"P(loss) {b['null_p_loss']:.0%}, P(< -20%) {b['null_p_lt_m20']:.0%}.", ""]  # fmt: skip
    out.append(
        f"Run {meta['run_id']}; predict run {meta['predict_run']}; snapshot {meta['snap_id']}. Costs from `config/costs.yaml` (verify with your broker)."
    )
    return "\n".join(out) + "\n"
