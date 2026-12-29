"""The company against others: the model's ranking and all its inputs, its nearest competitors, its industry group."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ideation.agents.context import BENCH_NAME, MODELS, Company
from ideation.agents.facts import Section, Table, fmt
from ideation.agents.feature_names import NAMES
from ideation.agents.fundamentals import SRC
from ideation.agents.universe import FLOORS, METRICS, tradable

HORIZONS = {"1Y": "one year", "3M": "three months"}


# ── the model ───────────────────────────────────────────────────────────────────────────────────────────────────
def unranked_reason(row: pd.Series) -> str:
    """Why the model gives no rank, in words."""
    if not row["mcap"] >= FLOORS["mcap"]:
        return "market value is below Rs 500 crore"
    if not row["adv20"] >= FLOORS["adv20"]:
        return "trades less than Rs 2 crore a day"
    if not row["close"] >= FLOORS["close"]:
        return "price is below Rs 20"
    return "too few of the model's inputs are available, or trading was interrupted"


def model(c: Company) -> Section:
    s, a = Section("model", "What the ranking model says"), c.ctx.as_of
    pred = c.rows("predictions")
    ideas = c.rows("ideas")
    for h, words in HORIZONS.items():
        k = h.lower()
        label = f"Model rank over {words} (100 best)"
        p = pred[pred["horizon"] == h] if len(pred) else pred
        if not len(p):
            s.add(f"rank_{k}", label, None, reason=unranked_reason(c.row))
            continue
        r = p.iloc[0]
        src = f"{MODELS[h]}, run {c.ctx.predict_run.get('run_id')}"
        s.add(f"rank_{k}", label, 100 * float(r["rank_pct"]), "score", a, src)
        s.add(
            f"lo_{k}",
            f"Low end of the 80% range over {words}, against the median stock",
            100 * float(r["lo"]),
            "%+",
            a,
            src,
        )
        s.add(
            f"hi_{k}",
            f"High end of the 80% range over {words}, against the median stock",
            100 * float(r["hi"]),
            "%+",
            a,
            src,
        )
        s.say(
            f"Over {words} it ranks {{model.rank_{k}}} on a 0 to 100 scale. Four in five stocks with such "
            f"a rank ended between "
            f"{{model.lo_{k}}} and {{model.hi_{k}}} against the median stock, so the rank says little "
            f"about one company."
        )
        if bool(r["ood"]):
            s.say(f"Its inputs are unlike those the model learned from, so the {words} rank should be ignored.")
        idea = ideas[ideas["horizon"] == h] if len(ideas) else ideas
        if len(idea):
            i = idea.iloc[0]
            s.add(
                f"list_{k}",
                f"On the {words} list",
                f"{'buy' if i['side'] == 'long' else 'avoid'} list, number {int(i['rank'])}",
                "",
                a,
                src,
            )
            s.add(f"conviction_{k}", f"Conviction, {words}", str(i["conviction"]), "", a, src)
            s.say(f"It is on the {{model.list_{k}}} for {words}; conviction {{model.conviction_{k}}}.")
        _rank_check(s, k, words, 100 * float(r["rank_pct"]), bool(r["ood"]) or bool(c.price_events))
        _inputs(c, s, h, words)
    if c.price_events:
        s.say("The model read this share's prices without the correction named in the data notes, so its "
              "rank is shown but not judged.")  # fmt: skip
    _evidence(c, s)
    return s


def _rank_check(s: Section, k: str, words: str, rank: float, ood: bool) -> None:
    if ood or 20 < rank < 80:
        return
    good = rank >= 80
    s.check(f"rank_{k}", f"Ranked {'high' if good else 'low'} by the model over {words}", "good" if good else "bad",
            f"{{model.rank_{k}}} on a 0 to 100 scale", 2 if k == "3m" else 1)  # fmt: skip


def _inputs(c: Company, s: Section, h: str, words: str) -> None:
    p = c.ctx.params.get(h)
    if p is None:
        return
    p = p[p["company_id"] == c.id]
    rows: list[tuple[float, list[Any]]] = []
    for r in p.itertuples():
        label, (unit, scale) = NAMES.get(r.feature, (r.feature, ("ratio", 1.0)))
        # one unit per column: the value is written with its own unit, so it is text here

        value = fmt(r.value * scale if pd.notna(r.value) else None, unit)
        contribution = float(r.contribution) if pd.notna(r.contribution) else 0.0
        rows.append(
            (
                contribution,
                [label, r.category, value, r.pct_all, r.pct_group, 100 * float(r.weight or 0), 100 * contribution],
            )
        )
    cols = ["Input", "Kind", "Value", "Percentile, all", "Percentile, its group", "Weight", "Adds to the score"]
    units = ["text", "text", "text", "score", "score", "%", "ratio+"]
    used = [r for w, r in sorted(rows, key=lambda x: -x[0]) if r[5] > 0]
    rest = [r[:5] for w, r in sorted(rows, key=lambda x: (x[1][1], x[1][0])) if r[5] == 0]
    s.tables.append(
        Table(
            f"inputs_{h.lower()}",
            f"Every input of the {words} model",
            cols,
            used,
            units,
            c.ctx.as_of,
            MODELS[h],
            "best contributions first; missing values count as average",
        )
    )
    if rest:
        s.tables.append(Table(f"other_{h.lower()}", f"Inputs tracked but not used by the {words} model", cols[:5], rest,
                              units[:5], c.ctx.as_of, "feature store"))  # fmt: skip


def _evidence(c: Company, s: Section) -> None:
    for h, words in HORIZONS.items():
        e, k = c.ctx.evidence.get(h), h.lower()
        if not e:
            continue
        src = f"{e['trial']}, out-of-sample test dates {e['first'][:7]} to {e['last'][:7]}"
        s.add(f"ic_{k}", f"Rank correlation with later returns, {words}", e["ic"], "ratio3", None, src)
        s.add(f"icn_{k}", f"Test dates, {words}", e["n"], "n", None, src)
        s.add(f"ics_{k}", f"Standard error, {words}", e["se"], "ratio3", None, src)
        s.say(
            f"Track record over {words}: rank correlation {{model.ic_{k}}} with later returns (standard "
            f"error {{model.ics_{k}}}, "
            f"{{model.icn_{k}}} test dates). Zero is no skill; one is perfect."
        )
    s.add("promoted", "Models that passed the promotion test", c.ctx.promoted, "n", None, "trial registry")
    s.add("trials", "Models tested", c.ctx.trials, "n", None, "trial registry")
    s.say(
        "{model.promoted} of {model.trials} tested models passed the promotion test, so the ranking is a "
        "weak tilt and not a forecast."
    )


# ── competitors ─────────────────────────────────────────────────────────────────────────────────────────────────
PEERS = 8
COLUMNS = [
    "mcap",
    "pe",
    "pb",
    "ev_ebitda",
    "rev_ttm_g",
    "np_ttm_g",
    "eps_cagr3",
    "opm_ttm",
    "roce",
    "de",
    "ret_3m",
    "ret_12m",
]
LENDER_COLUMNS = [
    "mcap",
    "pe",
    "pb",
    "rev_ttm_g",
    "np_ttm_g",
    "eps_cagr3",
    "roe",
    "roa",
    "gnpa",
    "nnpa",
    "eq_assets",
    "deposit_g",
    "ret_3m",
    "ret_12m",
]
SHORT = {
    "mcap": "Market value",
    "pe": "P/E",
    "pb": "P/B",
    "ev_ebitda": "EV/EBITDA",
    "rev_ttm_g": "Revenue growth, year",
    "np_ttm_g": "Profit growth, year",
    "eps_cagr3": "EPS growth a year, 3 years",
    "opm_ttm": "Operating margin",
    "roce": "ROCE",
    "de": "Debt/equity",
    "ret_3m": "Return, 3 months",
    "ret_12m": "Return, 12 months",
    "roe": "ROE",
    "roa": "ROA",
    "gnpa": "Gross bad loans",
    "nnpa": "Net bad loans",
    "eq_assets": "Equity/assets",
    "deposit_g": "Deposit growth",
}
QUALITY = ("roe_3y", "roce_3y", "opm_ttm", "cfo_np_3y", "eps_cagr5", "np_ttm_g", "rev_cagr3")
LENDER_QUALITY = ("roe_3y", "roa", "gnpa", "nnpa", "eps_cagr5", "np_ttm_g", "deposit_g")


def nearest(c: Company, n: int = PEERS) -> list[int]:
    """The group members closest in market value, largest first."""
    t = c.ctx.base.table
    m = np.log(t.loc[[i for i in c.group[2] if i != c.id], "mcap"].astype(float).dropna())
    own = c.number("mcap")
    if own is None or not len(m):
        return []
    near = (m - np.log(own)).abs().sort_values(kind="stable").index[:n]
    return [int(i) for i in t.loc[near, "mcap"].sort_values(ascending=False).index]


PRICE_METRICS = {m for m, x in METRICS.items() if x.group in ("valuation", "price")}


def peers(c: Company, prices: bool = True) -> Section:
    """``prices=False`` leaves out multiples and returns (the business mode)."""
    s, a = Section("peers", "Competitors"), c.ctx.as_of
    level, name, ids = c.group
    t = c.ctx.base.table
    s.add("group", "Compared with", name, "", a, f"NSE classification, {level.replace('_', ' ')}")
    s.add("count", "Companies in the group", len(ids), "n", a, "NSE classification")
    if c.number("mcap") is not None:
        s.add(
            "size_rank",
            "Rank by market value in the group",
            int((t.loc[ids, "mcap"] > c.number("mcap")).sum()) + 1,
            "n",
            a,
            "last close",
        )
    s.say(
        "{peers.group} has {peers.count} companies that trade enough to compare with; by market value it "
        "is number {peers.size_rank}."
    )
    cols = [m for m in (LENDER_COLUMNS if c.lender else COLUMNS) if prices or m not in PRICE_METRICS]
    near = nearest(c)
    rows = [
        [f"{t.at[i, 'symbol']}{' (this company)' if i == c.id else ''}", *(t.at[i, m] for m in cols)]
        for i in [c.id, *near]
    ]
    rows.append(["Group median", *(t.loc[ids, m].median() for m in cols)])
    s.tables.append(
        Table(
            "near",
            "Against the closest competitors by size",
            ["Company", *(SHORT[m] for m in cols)],
            rows,
            ["text", *(METRICS[m].unit for m in cols)],
            a,
            SRC,
            "median of the whole group in the last row",
        )
    )
    ranks = []
    rows = []
    for m, spec in METRICS.items():
        if not prices and m in PRICE_METRICS:
            continue
        st = c.standing(m) if spec.better and (spec.lenders or not c.lender) else None
        if st:
            rows.append([spec.label, spec.group, c.number(m), st["median"], st["rank"], spec.unit])
        if st and m in (LENDER_QUALITY if c.lender else QUALITY):
            ranks.append(st["rank"])

    rows = [[r[0], r[1], fmt(r[2], r[5]), fmt(r[3], r[5]), r[4]] for r in rows]
    s.tables.append(
        Table(
            "standing",
            "Standing on every measure",
            ["Measure", "Kind", "Company", "Group median", "Better than this share"],
            rows,
            ["text", "text", "text", "text", "%"],
            a,
            SRC,
            "for prices, better means cheaper",
        )
    )
    if len(ranks) >= 3:
        s.add(
            "quality",
            "Business quality and growth: better than this share of the group, average of the main measures",
            float(np.mean(ranks)),
            "%",
            a,
            SRC,
        )
        if prices:
            _premium(c, s)
    return s


def _premium(c: Company, s: Section) -> None:
    key = "pb" if c.lender else "pe"
    st, q = c.standing(key), s.get("quality")
    if st is None:
        return
    s.add("cheap", f"Cheaper than this share of the group on {SHORT[key]}", st["rank"], "%", c.ctx.as_of, SRC)
    text = "better than {peers.quality} of its group on returns and growth, cheaper than {peers.cheap}"
    if st["rank"] <= 35 and q >= 65:
        s.check("premium", "Priced above its group, and better than its group", "neutral", text, 1)
    elif st["rank"] <= 35 and q <= 45:
        s.check("premium", "Dearer than its group without better returns or growth", "bad", text, 2)
    elif st["rank"] >= 60 and q >= 60:
        s.check("premium", "Better than its group and cheaper", "good", text, 2)
    elif q <= 25:
        s.check("premium", "Weaker than most of its group", "bad", text, 1)
    elif q >= 75:
        s.check("premium", "Stronger than most of its group", "good", text, 1)


STALE_ROTATION = 14
"""Days after which a stored rotation reading is shown with its date but no longer judged."""


# ── industry group ──────────────────────────────────────────────────────────────────────────────────────────────
def sector(c: Company) -> Section:
    s, a = Section("sector", "Industry group"), c.ctx.as_of
    t = c.ctx.base.table
    g = c.row["industry_group"]
    if pd.isna(g):
        s.add("name", "Industry group", None, reason="the company has no classification")
        return s
    big = t[tradable(t)]
    m = big[big["industry_group"] == g]
    src = f"{len(m)} liquid companies of the group"
    s.add("name", "Industry group", str(g), "", a, "NSE classification")
    rows = []
    for k in ("ret_1m", "ret_3m", "ret_12m", "pe", "np_ttm_g", "rev_ttm_g", "roe"):
        med, everyone = float(m[k].median()) if m[k].notna().any() else None, float(big[k].median())
        s.add(k, f"{METRICS[k].label}, group median", med, METRICS[k].unit, a, src)
        rows.append([METRICS[k].label, c.number(k), med, everyone, METRICS[k].unit])

    rows = [[r[0], *(fmt(v, r[4]) for v in r[1:4])] for r in rows]
    s.tables.append(
        Table(
            "medians",
            "Company, group and market",
            ["Measure", "Company", "Group median", "Median of all liquid stocks"],
            rows,
            ["text"] * 4,
            a,
            src,
        )
    )
    if m["sma200_gap"].notna().any():
        s.add(
            "breadth",
            "Share of the group above its 200-day average",
            100 * float((m["sma200_gap"].dropna() > 0).mean()),
            "%",
            a,
            src,
        )
    r = c.ctx.frames["rotation"]
    r = r[r["group_code"] == g]
    if len(r):
        x = r.iloc[0]
        rsrc = f"relative strength against {BENCH_NAME}"
        s.add("quadrant", "Rotation", str(x["quadrant"]).lower(), "", x["as_of"], rsrc)
        s.add("quad_day", "Rotation measured on", x["as_of"], "date", x["as_of"], rsrc)
        s.say(
            "{sector.name} was {sector.quadrant} against the market on {sector.quad_day}; "
            "{sector.breadth} of its liquid stocks are above "
            "their 200-day average."
        )
        fresh = (a - x["as_of"]).days <= STALE_ROTATION
        if fresh and x["quadrant"] in ("Leading", "Lagging"):
            good = x["quadrant"] == "Leading"
            s.check("rotation", "Its industry group leads the market" if good else "Its industry group lags the market",
                    "good" if good else "bad", "{sector.name}, measured on {sector.quad_day}", 1)  # fmt: skip
    s.say("The median stock of the group returned {sector.ret_3m} in three months and {sector.ret_12m} in twelve.")
    return s
