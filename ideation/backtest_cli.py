# ruff: noqa: E501
"""``ideation backtest --kind portfolio|pick``: loads the frozen research outputs, runs ``portfolio/backtest.py`` once, stores
one ``ideation.backtest`` row per book or tier and writes the markdown (01 §6.10, 03 §D3).

Only stored out-of-sample predictions are used; nothing is fitted. Importing this module adds ``--kind`` to the existing
``ideation backtest`` command group."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer

from ideation.bakeoff.cli import backtest_app, console
from ideation.portfolio import backtest as bt

CAPITALS = (10_000, 100_000, 1_000_000)
OTHER_PROFILES = ("conservative", "growth", "aggressive")
PICK_CAPITALS = (1_000, 5_000, 10_000)
FAMILY, TRIAL = "1Y-june", "P1_COMP_EW"
DISCLOSURES = [
    "Financials are as restated today, not as first published.",
    "Sector and industry labels are today's.",
    "Survivorship is only partly removed: the scored universe needs fundamentals in the lake, which delisted companies often lack.",
    "Dividends are included only for companies with dividend factors; others are price-only.",
    "The Nifty 500 series is a price index without dividends, so it understates the index by roughly the dividend yield.",
    "Risk flags are rebuilt from stored point-in-time features. Not rebuilt: the out-of-distribution guard, the X-Agent overlay and live data-quality scores.",
    "Five yearly selections in one mostly rising small-cap market: the intervals resample months, not market regimes.",
    "Fills are assumed at the next session's close without slippage or market impact.",
]


# ── inputs ───────────────────────────────────────────────────────────────────────────────────────────────────────
def live_columns(view: Any, preds: pd.DataFrame, members: pd.DataFrame, fund: pd.DataFrame, tech: pd.DataFrame) -> pd.DataFrame:
    """One row per scored name with the columns the live candidate builder reads, assembled as ``predict.assemble`` does."""
    from ideation.predict.assemble import risk_flags
    from ideation.predict.live import market_columns
    from ideation.rank.neutral import neutral_ranks

    d = preds[["security_id", "p"]]
    for part in (
        members[["security_id", "symbol", "company_id", "mcap_pit_cr", "adv63_lakh", "mcap_flag", "feature_complete"]],
        fund[["security_id", "industry_group", "layout", "c_i", "nd_ebitda", "cfo_np"]],
        tech[["security_id", "beta_252", "rvol_63", "idio_vol", "prom_chg_1y"]],
        market_columns(view),
    ):
        d = d.merge(part, on="security_id", how="left", validate="1:1")
    d = d.join(neutral_ranks(d["p"], d[["beta_252", "rvol_63", "idio_vol", "mcap_pit_cr", "adv63_lakh"]]))
    d = d.rename(columns={"beta_252": "beta", "rvol_63": "vol", "c_i": "c_conf", "feature_complete": "feat_complete_share"})
    return d.assign(flags=risk_flags(d), ood=False, lo=np.nan, hi=np.nan)


def decision(view: Any, anchor: date, d: pd.DataFrame, ic: tuple[float, list[str]], cfg: dict[str, Any], ideas_cfg: dict[str, Any]) -> bt.Decision:
    """Pool, shortlist and idea list through the live selection functions, plus the return history for the covariance."""
    from ideation.ideas.select import IdeasConfig, cap_per_group, liquid_mask
    from ideation.portfolio import live as L

    icfg = IdeasConfig.from_methodology({"ideas": ideas_cfg})
    best = d[liquid_mask(d, icfg)].sort_values(["p", "security_id"], ascending=[False, True])
    ideas = [int(c) for c in cap_per_group(best, icfg.top_n, icfg.max_per_group)["company_id"]]
    every = {**cfg, "optimiser": {**cfg["optimiser"], "candidates_neutral_top": len(d)}}
    pool = L.candidates(d, every, ideas_cfg)
    rets = L.log_returns(view, cfg["bl"]["cov_sessions"], [int(s) for s in pool["security_id"]])
    company = dict(zip(pool["security_id"], pool.index, strict=True))
    rets.columns = [int(company[c]) for c in rets.columns]
    pool = pool[pool.index.isin(rets.columns)]
    short = L.candidates(d, cfg, ideas_cfg, ideas_longs=ideas).index
    return bt.Decision(anchor, pool, [int(c) for c in short if c in pool.index], [c for c in ideas if c in pool.index], rets, *ic)


def outcomes(store: Any, members: pd.DataFrame, anchors: list[date]) -> list[bt.Outcome]:
    """Cumulative total returns from the label builder itself, evaluated at month ends instead of only after a year."""
    from ideation.labels.build import LabelSpec, compute_labels

    cal = store.calendar
    plan = []
    for a in anchors:
        month_ends = [cal.last_good_on_or_before((pd.Timestamp(a) + pd.offsets.MonthEnd(k)).date()) for k in range(14)]
        months = [m for m in month_ends if m > a][:12]
        nxt = anchors[anchors.index(a) + 1] if a != anchors[-1] else None
        plan.append((a, cal.entry_session(a), months, cal.entry_session(nxt) if nxt else None))
    specs = [LabelSpec(a, "1Y", s1, e) for a, s1, months, swap in plan for e in [*months, *([swap] if swap else [])]]
    if max(s.label_end for s in specs) > bt.LAST_DATE:
        raise ValueError("a mark falls in the sealed holdout")
    scored = members[members["in_u_score"].astype(bool)]
    lab = compute_labels(store, scored, specs)
    lab = lab.merge(scored[["anchor", "security_id", "company_id"]], on=["anchor", "security_id"], validate="m:1")
    out = []
    for a, s1, months, swap in plan:
        g = 1 + lab[lab["anchor"] == a].pivot(index="label_end", columns="company_id", values="ret_total")
        g.columns = [int(c) for c in g.columns]
        out.append(bt.Outcome(a, s1, months, swap, g, list(g.columns)))
    return out


def load(conn: Any, settings: Any, cfg: dict[str, Any], ideas_cfg: dict[str, Any], *, marks: bool) -> dict[str, Any]:
    from ideation.pit.contract import PitStore
    from ideation.predict.reference import research_outputs
    from ideation.report import store as rstore

    snap, outdir = research_outputs(conn, settings.data_dir)
    trial_id = int(conn.execute("select trial_id from ideation.experiment_trial where family = %s and config_json->>'id' = %s", (FAMILY, TRIAL)).fetchone()[0])
    store = PitStore(settings.data_dir / "snapshots" / snap)
    cal = store.calendar
    anchors = [cal.snap_anchor(date(y, 6, 30)) for y in cfg["backtest"]["anchors"]]
    ends = {a: cal.exit_session(a, 12) for a in anchors}
    if max(ends.values()) > bt.LAST_DATE:
        raise ValueError("an anchor's outcome falls in the sealed holdout")
    oos = rstore.oos(conn, trial_id, {pd.Timestamp(a) for a in anchors})
    only = [("anchor", "in", anchors)]
    members = pd.read_parquet(outdir / "universe_member.parquet", filters=only)
    fund = pd.read_parquet(outdir / "features_fundamental.parquet", filters=only)
    tech = pd.read_parquet(outdir / "features_tech.parquet", filters=only)
    decisions, returns, index = [], [], []
    levels = store.as_of(bt.LAST_DATE, record=False).macro(["^CRSLDX"]).set_index("date")["value"].sort_index().astype(float)
    level = lambda day: float(levels[levels.index <= day].iloc[-1])  # noqa: E731
    for a in anchors:
        view = store.as_of(a, record=False)
        mine = oos[oos["anchor"] == pd.Timestamp(a)]
        d = live_columns(view, mine, *(t[t["anchor"] == a] for t in (members, fund, tech)))
        ic = bt.ic_at(oos, a, ends, cfg["bl"]["ic_fallback"])
        decisions.append(decision(view, a, d, ic, cfg, ideas_cfg))
        r = mine.merge(d[["security_id", "company_id"]], on="security_id")
        returns.append(pd.Series(r["ret_total"].to_numpy(), index=r["company_id"].astype(int)))
        index.append(level(ends[a]) / level(cal.entry_session(a)) - 1)
        console.print(f"loaded {a}: {len(d)} scored, {len(decisions[-1].pool)} in the liquid pool")
    outs = outcomes(store, members, anchors) if marks else []
    return {"snap": snap, "trial_id": trial_id, "decisions": decisions, "outcomes": outs, "returns": returns, "n500_1y": index, "level": level}


# ── portfolio ────────────────────────────────────────────────────────────────────────────────────────────────────
def run_portfolio(data: dict[str, Any], cfg: dict[str, Any], costs: dict[str, Any]) -> dict[str, Any]:
    from ideation.portfolio.config import profile

    b, rf, dec, outs = cfg["backtest"], costs["rf_annual"], data["decisions"], data["outcomes"]
    marks = [outs[0].entry, *(m for o in outs for m in o.months)]
    lv = np.array([data["level"](m) for m in marks])
    n500 = pd.Series(lv[1:] / lv[:-1] - 1, index=marks[1:])
    rs = bt.Resampler.build(len(n500), b["bootstrap_block_months"], b["bootstrap_draws"], b["seed"])

    def flat(members: list[list[int]]) -> bt.Walk:
        return bt.walk(outs, bt.equal_weigher(members, 1e6), 1e6, None)

    ref = {"ew_universe": flat([o.universe for o in outs]), "ew_pool": flat([list(d.pool.index) for d in dec]),
           "ew_shortlist": flat([d.shortlist for d in dec])}  # fmt: skip
    ew = ref["ew_universe"].monthly["net"]
    n500_walk = bt.Walk(pd.DataFrame({"net": n500, "gross": n500}))
    refs = {k: bt.book_stats(w, n500, ew, rf, rs) for k, w in {"n500_price": n500_walk, **ref}.items()}
    selection = rs.cagr_diff(ref["ew_shortlist"].monthly["net"], ref["ew_pool"].monthly["net"])
    books = []
    for capital, name in [*((c, "balanced") for c in CAPITALS), *((CAPITALS[-1], p) for p in OTHER_PROFILES)]:
        t0, prof = time.perf_counter(), profile(cfg, name)
        book = bt.walk(outs, bt.bl_weigher(dec, capital, prof, cfg, costs, views=True), capital, costs)
        plain = bt.walk(outs, bt.bl_weigher(dec, capital, prof, cfg, costs, views=False), capital, costs)
        shape = [(r["names"], r["carried"]) for r in book.rows]
        null = bt.random_books(dec, outs, shape, capital, prof, cfg, costs, draws=b["null_draws"], seed=b["seed"])
        net = book.monthly["net"]
        gross = {"pool": ref["ew_pool"], "short": ref["ew_shortlist"], "plain": plain, "book": book}
        g = {k: w.monthly["gross"] for k, w in gross.items()}
        books.append({
            "capital": capital, "profile": name, "book": bt.book_stats(book, n500, ew, rf, rs), "no_view": bt.book_stats(plain, n500, ew, rf, rs),
            "vs": {"no_view": rs.cagr_diff(net, plain.monthly["net"]), "n500_price": rs.cagr_diff(net, n500), "ew_universe": rs.cagr_diff(net, ew)},
            "steps": {"ranked_shortlist_vs_pool": selection, "optimiser_vs_shortlist": rs.cagr_diff(g["plain"], g["short"]),
                      "views_vs_no_view": rs.cagr_diff(g["book"], g["plain"])},
            "random": bt.null_position(net, null, rf), "random_no_view": bt.null_position(plain.monthly["net"], null, rf),
            "anchors": book.rows, "no_view_anchors": plain.rows, "monthly": book.monthly.assign(n500=n500, ew=ew),
        })  # fmt: skip
        console.print(f"book {name} Rs {capital:,}: {time.perf_counter() - t0:.0f} s")
    return {"books": books, "references": refs, "from": marks[0], "to": marks[-1]}


# ── markdown ─────────────────────────────────────────────────────────────────────────────────────────────────────
def pct(x: float | None, d: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def ci(v: list[float], *, percent: bool = True) -> str:
    return f"[{v[0] * 100:.1f}, {v[1] * 100:.1f}]" if percent else f"[{v[0]:.2f}, {v[1]:.2f}]"


def rupees(x: float) -> str:
    from ideation.portfolio.render import inr

    return inr(x)


def table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def label(b: dict[str, Any]) -> str:
    return f"{b['profile']} {rupees(b['capital'])}"


def _metric_row(name: str, m: dict[str, Any]) -> list[str]:
    return [name, f"{pct(m['cagr'])} {ci(m['cagr_ci90'])}", pct(m["vol"]), f"{m['sharpe']:.2f} {ci(m['sharpe_ci90'], percent=False)}", f"{m['sortino']:.2f}",
            pct(m["treynor"]), f"{m['ir_n500']:.2f} {ci(m['ir_n500_ci90'], percent=False)}" if m["ir_n500"] == m["ir_n500"] else "n/a",
            f"{m['ir_ew']:.2f} {ci(m['ir_ew_ci90'], percent=False)}" if m["ir_ew"] == m["ir_ew"] else "n/a", f"{pct(m['max_dd'])} {ci(m['max_dd_ci90'])}",
            pct(m["turnover"], 0), pct(m["cost_drag"], 2)]  # fmt: skip


def _diff(d: dict[str, Any]) -> str:
    return f"{d['diff'] * 100:+.1f} {ci(d['ci90'])}, P(>0) {d['p_gt0']:.0%}"


def render_portfolio(res: dict[str, Any], cfg: dict[str, Any], meta: dict[str, Any], bias: str) -> str:
    from ideation.portfolio.config import UNPROMOTED

    b, books, refs = cfg["backtest"], res["books"], res["references"]
    head = ["Book", "CAGR [90% CI, %]", "Vol", "Sharpe [CI]", "Sortino", "Treynor", "IR vs Nifty 500 [CI]", "IR vs EW universe [CI]", "Max drawdown [CI, %]", "Turnover / yr", "Cost drag / yr"]
    n = books[0]["book"]["months"]
    out = [f"# Portfolio backtest: June anchors {b['anchors'][0]}-{b['anchors'][-1]}, {res['from']} to {res['to']}", "", f"> {UNPROMOTED}", "",
           f"All figures rest on {n} months and {len(b['anchors'])} yearly selections. Returns are net of retail costs unless marked gross.", "", "## Results", ""]  # fmt: skip
    out += table(head, [_metric_row(label(x), x["book"]) for x in books])
    out += ["## Comparators", "", "No costs are charged to the index and the equal-weight series.", ""]
    names = {"n500_price": "Nifty 500 (price only)", "ew_universe": "Equal-weight scored universe", "ew_pool": "Equal-weight liquid pool", "ew_shortlist": "Equal-weight ranked shortlist"}
    out += table(head, [*[_metric_row(names[k], refs[k]) for k in names], *[_metric_row("No views: " + label(x), x["no_view"]) for x in books]])
    out += ["## Difference in CAGR, percentage points [90% CI]", ""]
    out += table(["Book", "minus no-view book", "minus Nifty 500 (price)", "minus equal-weight universe"], [[label(x), *(_diff(x["vs"][k]) for k in ("no_view", "n500_price", "ew_universe"))] for x in books])
    out += [f"## Position among {b['null_draws']} random books", "", "Percentile = share of random books the model's book beats. Same number of names, same number carried over, same costs.", ""]
    out += table(["Book", "CAGR percentile", "Random CAGR P5 / P50 / P95", "Sharpe percentile", "Random Sharpe P5 / P50 / P95", "No-view book: CAGR / Sharpe percentile"],
                 [[label(x), f"{x['random']['cagr']['pct']:.0f}", " / ".join(pct(x["random"]["cagr"][q]) for q in ("p5", "p50", "p95")), f"{x['random']['sharpe']['pct']:.0f}",
                   " / ".join(f"{x['random']['sharpe'][q]:.2f}" for q in ("p5", "p50", "p95")), f"{x['random_no_view']['cagr']['pct']:.0f} / {x['random_no_view']['sharpe']['pct']:.0f}"] for x in books])  # fmt: skip
    out += ["## Where the return comes from (gross CAGR, percentage points [90% CI])", "",
            "The no-view book still picks from a shortlist the ranking chose, so it cannot show what the ranking adds. The first column can.", ""]  # fmt: skip
    out += table(["Book", "Ranking: shortlist minus liquid pool", "Optimiser: no-view book minus shortlist", "Views: book minus no-view book"], [[label(x), *(_diff(d) for d in x["steps"].values())] for x in books])
    out += ["## Each rebalance", ""]
    out += table(["Book", "Anchor", "IC used", "IC from", "Pool", "Candidates", "Names", "Carried over", "Cash", "Turnover at the configured penalty", "Turnover used", "Penalty x", "Cost", "Cap met"],
                 [[label(x), r["anchor"], f"{r['ic_used']:.4f}", ", ".join(a[:4] for a in r["ic_from"]) or "fallback", r["pool"], r["candidates"], r["names"], r["carried"], pct(r["cash"] / x["capital"]),
                   pct(r["turnover_unforced"], 0), pct(r["turnover"], 0), f"{r['penalty_multiplier']:.1f}", rupees(r["cost"]), "yes" if r["cap_met"] else "NO"] for x in books for r in x["anchors"]])  # fmt: skip
    bench = refs["n500_price"]["vol"]
    out += ["## Clearance thresholds and M2 (reported, not gates)", ""]
    out += table(["Book", "Sharpe > 2", "Max drawdown under 15%", "M2"], [[label(x), "yes" if x["book"]["clears_sharpe_2"] else "no", "yes" if x["book"]["clears_dd_15"] else "no", pct(x["book"]["m2"])] for x in books])
    out += ["## Method", "",
            f"- Signal: stored out-of-sample predictions of `{TRIAL}` (trial {meta['trial_id']}); nothing is refitted.",
            "- Information coefficient at an anchor: mean of the counted earlier anchors whose one-year outcome had ended, times the configured retention; before any exists, the configured fallback, also times retention.",
            "- Timing: decided at the anchor close, bought at the next session's close (the label entry), held until the next book replaces it on the same session a year later. Marks are month ends; drawdowns within a month are not seen.",
            "- Each June starts from the tier's own capital and yearly results are chained. This keeps the fixed charges and the number of names of the tier; compounding a small account would dilute both.",
            "- Shares are whole at the anchor-close price; the resulting rupee amounts are invested at the next close. Uninvested cash earns nothing. Sell costs of the old book are set aside before the new one is sized. Everything is sold at the end.",
            f"- Turnover cap {pct(cfg['optimiser']['turnover_cap'], 0)} one-way against the drifted book. The live command applies it only to its first solve and does not add previous holdings to the candidates, so its own books can exceed the cap. Here previous holdings that still pass the filters are candidates (as the plan says) and the turnover penalty is raised to the smallest tested value that meets the cap.",
            "- No views: the same candidates and optimiser with Q = pi. Random books use a fast whole-share rule in place of the integer programme.",
            f"- Intervals: {b['bootstrap_draws']} stationary-bootstrap draws, mean block {b['bootstrap_block_months']} months, seed {b['seed']}, the same resampled months for every series. Risk-free {pct(cfg['bl']['rf'], 0)}; Nifty 500 volatility {pct(bench)}.",
            "", "## Disclosures", "", *(f"- {d}" for d in DISCLOSURES), "", bias, "", f"Run {meta['run_id']}; snapshot {meta['snap']}."]  # fmt: skip
    return "\n".join(out) + "\n"


def render_pick(tiers: list[dict[str, Any]], cfg: dict[str, Any], meta: dict[str, Any], bias: str) -> str:
    from ideation.portfolio.config import UNPROMOTED

    b = cfg["backtest"]
    out = [f"# Single-stock pick backtest: June anchors {b['anchors'][0]}-{b['anchors'][-1]}", "", f"> {UNPROMOTED}", "",
           "One-year total returns on the rupees paid, after buy and sell costs. Idle cash is left out.", "", "## Pooled outcomes", ""]  # fmt: skip
    head = ["Capital", "Group", "n", "Median", "Mean", "P10", "P90", "P(loss)", "P(< -20%)"]
    rows = []
    for t in tiers:
        r = t["result"]
        for name, d in ((f"Rule's top {r['top_n']} per anchor", r["top"]), ("Random eligible stocks", r["null"])):
            rows.append([rupees(t["capital"]), name, d["n"], *(pct(d[k]) for k in ("median", "mean", "p10", "p90")), f"{d['p_loss']:.0%}", f"{d['p_lt_m20']:.0%}"])
    out += table(head, rows)
    out += ["The top names of one anchor share a market year, so the pooled outcomes are five clusters, not independent draws.", "", "Pooled median against random sets of the same size from the same years:", ""]
    out += table(["Capital", "Rule's median", "Random sets", "P5 to P95 of their medians", "Percentile of the rule"],
                 [[rupees(t["capital"]), pct(t["result"]["top"]["median"]), m["sets"], f"{pct(m['p5'])} to {pct(m['p95'])}", f"{m['pct']:.0f}"] for t in tiers for m in [t["result"]["median_vs_random_sets"]]])  # fmt: skip
    out += ["## The pick at each anchor (n = 1 each)", ""]
    out += table(["Capital", "Anchor", "Pick", "Shares", "Invested", "Cash left", "Net 1Y return", "Median of top names (n)", "Median random (pool)", "Nifty 500 price"],
                 [[rupees(t["capital"]), a["anchor"], *([a["symbol"], a["shares"], rupees(a["invested"]), rupees(a["cash_left"]), pct(a["net_ret"]), f"{pct(a['top_median'])} ({a['n_top']})"] if a["n_top"] else ["none eligible", "", "", "", "", ""]),
                   f"{pct(a['random_median'])} ({a['n_random_pool']})", pct(a["n500_ret"])] for t in tiers for a in t["result"]["anchors"]])  # fmt: skip
    out += ["## Method", "",
            f"- The live rule: names on the one-year idea list, no risk flags, ADV20 of at least Rs 2 crore, one share affordable, ranked by (posterior return - risk-free) / volatility. A score percentile of {b['pick_eligible_p']:.2f} or more stands in for Medium conviction.",
            "- Rebuilt flags: high leverage, negative operating cash flow, promoter selling, seven-day cooling-off, financial layout, disagreeing market-cap methods.",
            "- Not rebuilt: the out-of-distribution guard, the X-Agent overlay, live data-quality scores, and the regime and confidence notches inside conviction.",
            f"- Random eligible stocks: {b['null_draws']} draws per anchor from every liquid, unflagged, affordable name, whatever its score. Seed {b['seed']}.",
            "- Bought at the first close after the anchor, sold at the last close within twelve months: the stored one-year outcome of the model's own evaluation.",
            "", "## Disclosures", "", *(f"- {d}" for d in DISCLOSURES), "", bias, "", f"Run {meta['run_id']}; snapshot {meta['snap']}; trial {meta['trial_id']}."]  # fmt: skip
    return "\n".join(out) + "\n"


# ── storage ──────────────────────────────────────────────────────────────────────────────────────────────────────
def plain(x: Any) -> Any:
    """JSON-ready copy: dates as text, missing numbers as null."""
    from ideation.portfolio.persist import jsonable

    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x.isoformat() if isinstance(x, date) else jsonable(x)


def store_portfolio(conn: Any, run_id: int, res: dict[str, Any], config: dict[str, Any], path: Path) -> list[int]:
    from ideation.portfolio.persist import write_backtest

    ids = []
    for x in res["books"]:
        summary = plain({**{k: v for k, v in x.items() if k != "monthly"}, "references": res["references"], "label": "unpromoted model, weak signal"})
        bid = write_backtest(conn, run_id, "portfolio", "1Y", x["profile"], plain({**config, "capital": x["capital"], "profile": x["profile"]}),
                             res["from"], res["to"], summary, DISCLOSURES, str(path))  # fmt: skip
        months = list(x["monthly"].index)
        per_year = {r["anchor"]: r for r in x["anchors"]}
        rows = []
        for i, (m, r) in enumerate(x["monthly"].iterrows()):
            a = max(k for k in per_year if k < m)
            first = i == 0 or months[i - 1] <= a
            turn = per_year[a]["turnover"] if first else None
            rows.append((bid, res["from"] if i == 0 else months[i - 1], m, float(r["net"]), float(r["n500"]), float(r["ew"]), turn, per_year[a]["names"]))
        conn.copy_rows("ideation.backtest_period", ["backtest_id", "period_start", "period_end", "port_ret", "bench_ret", "ew_univ_ret", "turnover", "n_holdings"], rows)
        ids.append(bid)
    return ids


def pick_summary(t: dict[str, Any]) -> dict[str, Any]:
    """The flat keys feed the live pick page. They hold the pooled top names, not the five replayed picks: percentiles of five
    outcomes would show a 0% chance of a large loss only because the sample is tiny. The picks stay under ``result``."""
    r = t["result"]
    keys = ("median", "p10", "p90", "p_loss", "p_lt_m20")
    return plain({"n_anchors": len(r["anchors"]), "n_outcomes": r["top"]["n"],
                  "outcomes_basis": f"the rule's top {r['top_n']} names at each anchor, pooled",
                  **{k: r["top"][k] for k in keys}, **{f"null_{k}": r["null"][k] for k in keys}, "result": r, "label": "unpromoted model, weak signal"})  # fmt: skip


def store_pick(conn: Any, run_id: int, tiers: list[dict[str, Any]], config: dict[str, Any], lo: date, hi: date, path: Path) -> list[int]:
    from ideation.portfolio.persist import write_backtest

    return [write_backtest(conn, run_id, "pick", "1Y", None, plain({**config, "capital": t["capital"]}), lo, hi, pick_summary(t), DISCLOSURES, str(path)) for t in tiers]


# ── command ──────────────────────────────────────────────────────────────────────────────────────────────────────
@backtest_app.callback(invoke_without_command=True, no_args_is_help=False)
def backtest_cmd(
    ctx: typer.Context,
    kind: Annotated[str, typer.Option(help="portfolio | pick: replay the live rule at the counted June anchors.")] = "",
    force: Annotated[bool, typer.Option("--force", help="Recompute even if an identical run succeeded.")] = False,
) -> None:
    """Walk-forward replays (--kind), or the stored model tables (sub-commands)."""
    if ctx.invoked_subcommand is not None:
        return
    if not kind:
        console.print(ctx.get_help())
        return
    if kind not in ("portfolio", "pick"):
        raise typer.BadParameter("--kind must be portfolio or pick")
    from ideation.config import get_settings, load_methodology
    from ideation.db.writer import Writer
    from ideation.eval.bias_block import render_bias_block
    from ideation.logs import setup_logging
    from ideation.portfolio.config import load_costs, load_profiles
    from ideation.predict.reference import research_outputs
    from ideation.runs import RunRegistry

    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    cfg, costs, meth, t0 = load_profiles(), load_costs(), load_methodology(), time.perf_counter()
    with Writer.from_settings(settings).connect() as conn:
        snap, _ = research_outputs(conn, settings.data_dir)
        params = {"kind": kind, "trial": TRIAL, "profiles": cfg, "costs": costs}
        with RunRegistry(conn).track("backtest", config_hash=meth.config_hash, as_of=bt.LAST_DATE, snap_id=snap, params=params, force=force) as run:
            if run.skipped:
                console.print(f"skipped: identical run {run.record.stats} already ok (use --force)")
                return
            data = load(conn, settings, cfg, meth.data["ideas"], marks=kind == "portfolio")
            path = settings.data_dir / "reports" / "backtests" / snap / f"{kind}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            meta = {"snap": snap, "trial_id": data["trial_id"], "run_id": run.run_id}
            config = {**cfg["backtest"], "trial": TRIAL, "trial_id": data["trial_id"], "snap_id": snap, "costs": costs,
                      "ic": [{"anchor": d.anchor, "raw": d.ic_raw, "from": d.ic_from} for d in data["decisions"]]}  # fmt: skip
            bias = render_bias_block(run.run_id, conn=conn)
            if kind == "portfolio":
                res = run_portfolio(data, cfg, costs)
                text = render_portfolio(res, cfg, meta, bias)
                with conn.transaction():
                    ids = store_portfolio(conn, run.run_id, res, config, path)
            else:
                tiers = [{"capital": c, "result": bt.pick_replay(data["decisions"], data["returns"], data["n500_1y"], c, cfg, costs)} for c in PICK_CAPITALS]
                text = render_pick(tiers, cfg, meta, bias)
                with conn.transaction():
                    ids = store_pick(conn, run.run_id, tiers, config, data["decisions"][0].anchor, bt.LAST_DATE, path)
            path.write_text(text, encoding="utf-8")
            run.stats.update({"backtest_ids": ids, "report": str(path), "seconds": round(time.perf_counter() - t0, 1)})
    console.print(f"[green]backtest {kind} ok[/green] run {run.run_id}, rows {ids}\n  {path}")
