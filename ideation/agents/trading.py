# ruff: noqa: E501
"""Sections about the share itself: snapshot, price action, liquidity, owners, events and governance signals."""

from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ideation.agents import technical as T
from ideation.agents.context import BENCH_NAME, Company, quarter
from ideation.agents.facts import Gap, Section, Table

PRICES = "NSE closes, adjusted for splits, bonuses and demergers"
RETURNS = "NSE closes with dividends added back"
PAGE = "screener.in company page"
SHARE = 0.10
"""Share of a day's traded value one can sell without moving the price much: the usual desk rule."""


def size_bucket(rank: int) -> str:
    return "large cap" if rank <= 100 else "mid cap" if rank <= 250 else "small cap" if rank <= 1000 else "micro cap"


def plain(about: object) -> str | None:
    """The company description without footnote marks; some companies have none."""
    return re.sub(r"\s*\[\d+\]", "", about) or None if isinstance(about, str) else None


def snapshot(c: Company) -> Section:
    s, r, a = Section("snap", "Snapshot"), c.row, c.ctx.as_of
    table = c.ctx.base.table
    prof = c.rows("profile")
    px = c.px().tail(252)
    rank = None if pd.isna(r["mcap"]) else int((table["mcap"] > r["mcap"]).sum() + 1)
    s.add("price", "Last close", r["close"], "inr", a, "NSE bhavcopy")
    s.add("mcap", "Market value", r["mcap"], "cr", a, f"{PAGE}, moved to the last close")
    s.add("rank", "Rank by market value", rank, "n", a, "all listed companies in the lake")
    s.add("size", "Size", size_bucket(rank) if rank else None, "text", a, "rank by market value")
    s.add("high", "Highest close in a year", px.max() if len(px) > 200 else None, "inr", a, PRICES,
          reason="less than a year of prices")  # fmt: skip
    s.add("low", "Lowest close in a year", px.min() if len(px) > 200 else None, "inr", a, PRICES,
          reason="less than a year of prices")  # fmt: skip
    s.add("sector", "Sector", r["sector"], "text", None, "NSE classification")
    s.add("industry_group", "Industry group", r["industry_group"], "text", None, "NSE classification")
    s.add("industry", "Industry", r["industry"], "text", None, "NSE classification")
    s.add("sub_industry", "Line of business", r["sub_industry"], "text", None, "NSE classification")
    s.add("basis", "Accounts used", c.basis, "text", None, "chosen by coverage and recency")
    s.add("fy", "Last fiscal year", r["fy_end"], "date", None, PAGE)
    s.add("quarter", "Last reported quarter", r["q_end"], "date", None, PAGE)
    if len(prof):
        s.add("about", "What it does", plain(prof["about"].iloc[0]), "text", None, PAGE)
    s.say("{snap.about}")
    s.say(
        "A {snap.size} in {snap.sub_industry}: market value {snap.mcap}, number {snap.rank} by size among "
        "listed companies."
    )
    s.say("Closed at {snap.price}; the past year's closing range is {snap.low} to {snap.high}.")
    return s


# ── price action ────────────────────────────────────────────────────────────────────────────────────────────────
def technicals(c: Company) -> Section:
    s, a = Section("tech", "Price action"), c.ctx.as_of
    px, tr, bench = c.px(), c.px("tr"), c.ctx.bench
    if len(px) < 60:
        s.add("trend", "Trend", None, reason=f"only {len(px)} sessions of prices")
        return s
    last = float(px.iloc[-1])

    def add(key: str, label: str, value: object, unit: str, source: str = PRICES, reason: str = "") -> None:
        s.add(key, label, value, unit, a, source, reason=reason or "not enough price history")

    for n in (20, 50, 200):
        m = T.sma(px, n)
        add(f"sma{n}", f"{n}-day average", m.iloc[-1], "inr")
        add(f"gap{n}", f"Distance from the {n}-day average", 100 * (last / m.iloc[-1] - 1), "%+")
    s200 = T.sma(px, 200)
    add("slope200", "200-day average, change in a month", T.ret(s200.dropna(), 21), "%+")
    cross = T.days_since_cross(T.sma(px, 50), s200)
    add("cross_days", "Sessions since the 50-day average crossed the 200-day average", cross[0] if cross else None, "n")
    add("rsi", "RSI, 14 days", T.rsi(px).iloc[-1], "score")
    m = T.macd(px)
    add("macd", "MACD line", m["line"].iloc[-1], "ratio+")
    add("macd_signal", "MACD signal line", m["signal"].iloc[-1], "ratio+")
    mc = T.days_since_cross(m["line"], m["signal"])
    add("macd_days", "Sessions since MACD crossed its signal", mc[0] if mc else None, "n")
    b = T.bollinger(px)
    add("bb_pos", "Position in the Bollinger band (0 lower, 100 upper)", b["pos"].iloc[-1], "score")
    add("bb_lo", "Lower Bollinger band", b["lo"].iloc[-1], "inr")
    add("bb_hi", "Upper Bollinger band", b["hi"].iloc[-1], "inr")
    w = b["width"].tail(252).dropna()
    add("bb_width_rank", "Band width against the past year (0 narrowest)", 100 * (w < w.iloc[-1]).mean(), "score")
    add("low20", "Lowest close in 20 sessions", px.tail(20).min(), "inr")
    add("high20", "Highest close in 20 sessions", px.tail(20).max(), "inr")
    add("low55", "Lowest close in 55 sessions", px.tail(55).min(), "inr")
    add("high55", "Highest close in 55 sessions", px.tail(55).max(), "inr")
    year = px.tail(252)
    if len(year) >= 200:
        add("dist_high", "Distance from the year's highest close", 100 * (last / year.max() - 1), "%+")
        add("dist_low", "Distance from the year's lowest close", 100 * (last / year.min() - 1), "%+")
        dd = T.drawdown(year)
        add("max_dd", "Largest fall within the year", dd[0], "%+")
    rows = []
    group = c.ctx.base.table.loc[c.group[2]]
    for key, n, label in (("5d", 5, "1 week"), ("1m", 21, "1 month"), ("3m", 63, "3 months"), ("6m", 126, "6 months"),
                          ("12m", 252, "12 months")):  # fmt: skip
        r_s, r_b = T.ret(tr, n), T.ret(bench.dropna(), n)
        r_g = float(group[f"ret_{key}"].median()) if group[f"ret_{key}"].notna().sum() >= 5 else None
        add(f"ret_{key}", f"Return, {label}", r_s, "%+", RETURNS)
        add(f"rel_{key}", f"Return against {BENCH_NAME}, {label}", None if r_s is None or r_b is None else r_s - r_b,
            "pp+", f"{RETURNS}; {BENCH_NAME} price index")  # fmt: skip
        rows.append([label, r_s, r_b, r_g])
    s.tables.append(
        Table(
            "returns",
            "Returns",
            ["Period", c.symbol, BENCH_NAME, "Peer median"],
            rows,
            ["text", "%+", "%+", "%+"],
            a,
            RETURNS,
            f"{BENCH_NAME} is a price index without dividends",
        )
    )
    if len(tr) > 756:
        add("cagr3", "Return a year, 3 years", 100 * ((tr.iloc[-1] / tr.iloc[-757]) ** (1 / 3) - 1), "%+", RETURNS)
    lr = np.log(tr).diff().tail(252).dropna()
    add("vol", "Volatility, 1 year", lr.std() * np.sqrt(252) * 100 if len(lr) > 200 else None, "%", RETURNS)
    add("beta", f"Beta to {BENCH_NAME}, 1 year", T.beta(tr, bench), "ratio", RETURNS)
    v, dl = c.px("value_cr"), c.px("deliv")
    v20 = v.tail(20).mean()
    add(
        "vol_ratio",
        "Traded value, 20 days against 1 year",
        v20 / v.tail(252).mean() if len(v) > 200 else None,
        "x",
        "NSE bhavcopy",
    )
    if len(dl) > 200:
        add("deliv", "Delivery share, 20 days", dl.tail(20).mean(), "%", "NSE bhavcopy")
        add(
            "deliv_chg",
            "Delivery share against 1 year",
            dl.tail(20).mean() - dl.tail(252).mean(),
            "pp+",
            "NSE bhavcopy",
        )
    if "odd" in c.price_events:
        s.say("A large one-day price move has no notice that explains it, so returns and trend are not judged.")
        return s
    _technical_reading(s, last, mc)
    return s


def _technical_reading(s: Section, last: float, macd_cross: tuple[int, str] | None) -> None:
    g = s.get
    if g("sma200") is not None:
        up = last > g("sma50") > g("sma200")
        down = last < g("sma50") < g("sma200")
        text = "close {tech.gap50} from the 50-day and {tech.gap200} from the 200-day average"
        label = "Uptrend" if up else "Downtrend" if down else "No clear trend"
        s.check("trend", label, "good" if up else "bad" if down else "neutral", text, 2)
    rel = g("rel_6m")
    if rel is not None:
        s.check("strength", "Stronger than the index" if rel > 10 else "Weaker than the index" if rel < -10 else
                "In line with the index", "good" if rel > 10 else "bad" if rel < -10 else "neutral",
                "{tech.rel_6m} against " + BENCH_NAME + " over six months, {tech.rel_3m} over three", 2)  # fmt: skip
    r = g("rsi")
    if r is not None and r >= 75:
        s.check("rsi", "Stretched after a fast rise", "bad", "RSI {tech.rsi}", 1)
    elif r is not None and r <= 30:
        s.check("rsi", "Sold off hard", "neutral", "RSI {tech.rsi}", 1)
    if macd_cross and macd_cross[0] <= 10:
        good = macd_cross[1] == "up"
        s.check("macd", "Momentum turned up" if good else "Momentum turned down", "good" if good else "bad",
                "MACD crossed its signal {tech.macd_days} sessions ago", 1)  # fmt: skip
    vr, r1 = g("vol_ratio"), g("ret_1m")
    if vr is not None and r1 is not None and vr >= 1.5 and abs(r1) >= 5:
        s.check(
            "volume",
            "Rising on heavy volume" if r1 > 0 else "Falling on heavy volume",
            "good" if r1 > 0 else "bad",
            "traded value {tech.vol_ratio} its yearly average while the price moved {tech.ret_1m} in a month",
            1,
        )
    if g("dist_high") is not None and g("dist_high") >= -5:
        s.check("high", "Near its high for the year", "good", "{tech.dist_high} from the highest close", 1)
    if g("vol") is not None and g("vol") >= 50:
        s.check("vol", "Very volatile", "bad", "{tech.vol} a year", 1)
    if g("low20") is not None and last <= g("low20"):
        s.say(
            "It closed at its lowest in 20 sessions; the 55-session low is {tech.low55} and resistance "
            "starts near {tech.high20}."
        )
    elif g("high20") is not None and last >= g("high20"):
        s.say(
            "It closed at its highest in 20 sessions; the 55-session high is {tech.high55} and support "
            "starts near {tech.low20}."
        )
    else:
        s.say(
            "Support is near {tech.low20} (20-session low) and {tech.low55} (55-session low); resistance "
            "near {tech.high20} "
            "and {tech.high55}."
        )
    s.say(
        "RSI is {tech.rsi}, MACD {tech.macd} against its signal {tech.macd_signal}, and the price sits at "
        "{tech.bb_pos} on the 0 to 100 Bollinger scale."
    )
    s.say("Volatility is {tech.vol} a year and beta {tech.beta}; the largest fall within the year was {tech.max_dd}.")


# ── liquidity ───────────────────────────────────────────────────────────────────────────────────────────────────
POSITIONS = ((0.1, "10l", "Rs 10 lakh"), (1.0, "1cr", "Rs 1 crore"), (10.0, "10cr", "Rs 10 crore"))


def liquidity(c: Company) -> Section:
    s, a = Section("liq", "Liquidity"), c.ctx.as_of
    v = c.px("value_cr")
    src = "NSE bhavcopy"
    adv = c.number("adv20")
    s.add("adv20", "Average daily traded value, 20 days", adv, "cr", a, src, reason="no trades in the last 20 sessions")
    s.add("adv250", "Median daily traded value, 1 year", v.tail(252).median() if len(v) else None, "cr", a, src)
    if adv:
        for size, key, label in POSITIONS:
            s.add(
                f"days_{key}", f"Days to sell {label} at a tenth of the volume", size / (SHARE * adv), "days1", a, src
            )
        s.add("five_day", "Largest position that can be sold in five days", 5 * SHARE * adv, "cr", a, src)
        s.say(
            "Trades {liq.adv20} a day; at a tenth of the volume, a position of up to {liq.five_day} can "
            "be sold in a week."
        )
        status = "bad" if adv < 1 else "neutral"
        label = "Thinly traded" if adv < 1 else "Easy to trade" if adv >= 10 else "Tradable in small size"
        s.check("adv", label, status, "{liq.adv20} a day", 3 if adv < 1 else 1)
    return s


# ── owners ──────────────────────────────────────────────────────────────────────────────────────────────────────
HOLDERS = (
    ("promoters", "Promoters"),
    ("fii", "Foreign institutions"),
    ("dii", "Domestic institutions"),
    ("government", "Government"),
    ("public", "Public"),
)


def ownership(c: Company) -> Section:
    s, own = Section("own", "Owners"), c.rows("own")
    src = "quarterly shareholding pattern"
    if own.empty:
        s.add("prom", "Promoter holding", None, reason="no shareholding filing in the lake")
        return s
    w = own.pivot(index="category", columns="period_end", values="value")
    last: date = max(w.columns)
    for cat, key in (("promoters", "prom"), ("fii", "fii"), ("dii", "dii")):
        label = dict(HOLDERS)[cat]
        why = "no promoter group" if cat == "promoters" else "none reported"
        s.add(key, f"{label}, holding", c.number(key), "%", last, src, reason=why)
        s.add(f"{key}_qoq", f"{label}, change in the quarter", c.number(f"{key}_qoq"), "pp+", last, src, reason=why)
        s.add(f"{key}_yoy", f"{label}, change in a year", c.number(f"{key}_yoy"), "pp+", last, src, reason=why)
    cols = sorted(w.columns)[-8:]
    rows = [
        [label, *(None if pd.isna(x) else float(x) for x in w.loc[k].reindex(cols))]
        for k, label in HOLDERS
        if k in w.index
    ]
    s.tables.append(Table("holding", "Shareholding, percent", ["Holder", *(d.strftime("%b %Y") for d in cols)], rows,
                          ["text", *["%"] * len(cols)], last, src))  # fmt: skip
    if "num_shareholders" in w.index:
        n = w.loc["num_shareholders"].dropna()
        ago = [d for d in n.index if d <= n.index[-1] - timedelta(days=350)] if len(n) else []
        s.add("holders", "Number of shareholders", n.iloc[-1] if len(n) else None, "n", last, src)
        if ago:
            s.add(
                "holders_yoy",
                "Number of shareholders, change in a year",
                100 * (n.iloc[-1] / n[ago[-1]] - 1),
                "%+",
                last,
                src,
            )
    _owner_checks(s, one_step(w))
    _deals(c, s)
    return s


STEP_PP = 5.0


def one_step(w: pd.DataFrame) -> tuple[date, float] | None:
    """The quarter in which FIIs and DIIs together moved by 5 points or more, if one did in the last year. A share
    issue, a new promoter or a change of category does that (ICICIBANK Mar 2026: 17 points to 'public'), not trading."""
    both = w.reindex(["fii", "dii"]).astype(float).dropna(axis=1, how="all").sort_index(axis=1).fillna(0).sum()
    step = both.tail(5).diff().dropna()
    if not len(step) or step.abs().max() < STEP_PP:
        return None
    day = step.abs().idxmax()
    return day, float(step[day])


def _owner_checks(s: Section, step: tuple[date, float] | None = None) -> None:
    p, q = s.get("prom_yoy"), s.get("prom_qoq")
    if p is not None:
        if p <= -2 or (q is not None and q <= -2):
            s.check("prom", "Promoters are selling", "bad", "holding {own.prom}, {own.prom_yoy} in a year and "
                    "{own.prom_qoq} in the quarter", 3)  # fmt: skip
        elif p >= 1:
            s.check("prom", "Promoters are adding", "good", "holding {own.prom}, {own.prom_yoy} in a year", 2)
        else:
            s.check("prom", "Promoter holding is steady", "neutral", "holding {own.prom}, {own.prom_yoy} in a year", 1)
    f, d = s.get("fii_yoy"), s.get("dii_yoy")
    if f is not None or d is not None:
        s.add(
            "inst_yoy", "All institutions, change in a year", (f or 0) + (d or 0), "pp+", None, "sum of the two lines"
        )
        n = s.get("inst_yoy")
        if step:
            s.add("inst_step", "All institutions, change in one quarter", step[1], "pp+", step[0], "sum of the two lines")
            s.add("inst_step_q", "Quarter of that change", step[0], "date", step[0], "quarterly shareholding pattern")
            s.check("inst", "Institutional share moved in one step", "neutral", "{own.inst_step} in the quarter to "
                    "{own.inst_step_q}: a share issue, a new promoter or a change of category, not steady trading", 2)  # fmt: skip
            return
        status = "good" if n >= 2 else "bad" if n <= -2 else "neutral"
        label = {
            "good": "Institutions are buying",
            "bad": "Institutions are selling",
            "neutral": "Institutions are steady",
        }
        s.check(
            "inst", label[status], status, "{own.inst_yoy} in a year (foreign {own.fii_yoy}, domestic {own.dii_yoy})", 2
        )


def _deals(c: Company, s: Section) -> None:
    d = c.rows("deals")
    if d.empty:
        return
    d = d.assign(cr=d["qty"].astype(float) * d["price"] / 1e7)
    net = d["cr"].where(d["side"].str.upper().str.startswith("B"), -d["cr"]).sum()
    s.add(
        "deals", "Bulk and block deals, buys less sells", net, "cr", max(d["date"]), "NSE and BSE bulk and block deals"
    )
    rows = [[x.date, x.client, x.side, x.cr, x.price] for x in d.head(10).itertuples()]
    s.tables.append(
        Table(
            "deals",
            "Bulk and block deals",
            ["Date", "Client", "Side", "Value", "Price"],
            rows,
            ["date", "text", "text", "cr", "inr"],
            max(d["date"]),
            "NSE and BSE",
            "feed starts late October 2026",
        )
    )


# ── events ──────────────────────────────────────────────────────────────────────────────────────────────────────
def reaction(tr: pd.Series, bench: pd.Series, day: date) -> float | None:
    """Return from the close before a results day to the second close after it, less the index, in points.
    Two sessions are used because many companies report after the market closes."""
    d = np.datetime64(day, "D")
    before = tr[tr.index < d]
    after = tr[tr.index >= d]
    if not len(before) or len(after) < 2:
        return None
    i, j = before.index[-1], after.index[1]
    return float((after.iloc[1] / before.iloc[-1] - bench.loc[j] / bench.loc[i]) * 100)


def events(c: Company) -> Section:
    s, a, today = Section("ev", "Events and catalysts"), c.ctx.as_of, c.ctx.today
    e = c.rows("events")
    vendor = "Yahoo Finance dates, estimates until the company confirms"
    done = sorted(d for d in e["event_date"] if d <= a) if len(e) else []
    ahead = sorted(d for d in e["event_date"] if d > a) if len(e) else []
    s.add("next", "Next results", ahead[0] if ahead else None, "date", None, vendor, reason="no date published yet")
    if ahead:
        s.add("next_days", "Days to the next results", max(0, (ahead[0] - today).days), "days", None, vendor)
        s.say("Next results are expected on {ev.next}, {ev.next_days} from now; the date is an estimate.")
        if s.get("next_days") <= 10:
            s.check("soon", "Results are due within days", "neutral", "expected {ev.next}", 2)
    tr, moves = c.px("tr"), []
    for d in done[-8:]:
        r = reaction(tr, c.ctx.bench, d)
        if r is not None:
            moves.append([d, r])
    if moves:
        s.add("last", "Last results", moves[-1][0], "date", None, vendor)
        s.add("last_move", "Move on the last results against the index", moves[-1][1], "pp+", None, RETURNS)
        s.add(
            "avg_move", "Average size of the move on results", np.mean([abs(m[1]) for m in moves]), "pp+", None, RETURNS
        )
        s.tables.append(Table("reactions", f"Move on results against {BENCH_NAME}, two sessions", ["Results", "Move"],
                              moves[::-1], ["date", "pp+"], a, RETURNS))  # fmt: skip
        m, end = moves[-1][1], c.row["q_end"]
        if pd.notna(end) and moves[-1][0] <= end:
            s.gaps.append(
                Gap("ev.reaction", "Move on the latest results", "the date of the latest results is not in the data")
            )
        elif abs(m) >= 5:
            s.check("reaction", "Last results were well received" if m > 0 else "Last results disappointed",
                    "good" if m > 0 else "bad", "{ev.last_move} against the index after {ev.last}", 2)  # fmt: skip
    act = c.rows("actions")
    if len(act):
        div = act[
            (act["action_type"] == "dividend") & (act["ex_date"] > a - timedelta(days=365)) & (act["ex_date"] <= a)
        ]
        if len(div):
            s.add(
                "dps",
                "Dividends per share, last 12 months",
                div["value"].sum(),
                "inr",
                max(div["ex_date"]),
                "corporate actions",
            )
        soon = act[act["ex_date"] > a].sort_values("ex_date")
        if len(soon):
            s.add("ex_date", "Next ex-date", soon["ex_date"].iloc[0], "date", None, "corporate actions")
            s.add("ex_kind", "Next corporate action", soon["action_type"].iloc[0], "text", None, "corporate actions")
            s.say("A {ex} goes ex on {ev.ex_date}.".replace("{ex}", "{ev.ex_kind}"))
        split = act[act["action_type"].isin(["split", "bonus"]) & (act["ex_date"] > a - timedelta(days=730))]
        if len(split):
            x = split.sort_values("ex_date").iloc[-1]
            s.add("split", "Last split or bonus", x["ex_date"], "date", None, "corporate actions")
    v = c.rows("vendor")
    if len(v) and pd.notna(v["target_mean_price"].iloc[0]) and (v["num_analyst_opinions"].iloc[0] or 0) >= 3:
        x, close = v.iloc[0], float(c.row["close"])
        src = "Yahoo Finance analyst consensus"
        s.add("analysts", "Analysts covering", x["num_analyst_opinions"], "n", x["as_of"], src)
        s.add("target", "Average analyst target", x["target_mean_price"], "inr", x["as_of"], src)
        s.add(
            "target_gap",
            "Average target against the price",
            100 * (x["target_mean_price"] / close - 1),
            "%+",
            x["as_of"],
            src,
        )
        s.say("{ev.analysts} analysts have an average target of {ev.target}, {ev.target_gap} from the price. Shown for "
              "context only: such targets are optimistic on average.")  # fmt: skip
    return s


# ── governance signals from exchange announcements ──────────────────────────────────────────────────────────────
FLAGS: tuple[tuple[str, str, str, str, int], ...] = (
    ("auditor", "Statutory auditor resigned", r"resignation of statutory auditor", "bad", 3),
    ("default", "Default disclosed", r"defaults? on payment|default in (?:re)?payment|loan default", "bad", 3),
    ("insolvency", "Insolvency proceedings", r"insolvency resolution|\bcirp\b", "bad", 3),
    ("fraud", "Fraud, forensic audit or search", r"\bfraud|forensic|search and seizure|search operation", "bad", 3),
    ("cfo", "Finance chief resigned", r"resignation of (?:the )?(?:chief financial officer|cfo)", "bad", 2),
    ("ceo", "Chief executive resigned", r"resignation of (?:the )?(?:chief executive|managing director|ceo)", "bad", 2),
    (
        "regulator",
        "Regulatory action",
        r"show cause|penalt|adjudicat|\bsebi order|order passed by|tax demand|demand (?:order|notice)",
        "bad",
        1,
    ),
    ("pledge", "Promoter shares encumbered", r"encumbrance|\bpledge", "bad", 2),
    ("director", "Director or key manager resigned", r"resignation", "neutral", 1),
    ("rating", "Credit rating update", r"credit rating", "neutral", 1),
    (
        "raise",
        "Raising money",
        r"\bqip\b|qualified institution|preferential (?:issue|allotment)|rights issue|issue of (?:equity|warrant)|"
        r"convertible warrant|raising of funds",
        "neutral",
        1,
    ),
    (
        "deal",
        "Acquisition, sale or merger",
        r"acquisition|scheme of arrangement|amalgamation|demerger|divest|slump sale",
        "neutral",
        1,
    ),
    (
        "order",
        "Order win",
        r"receipt_of_order|receiving of order|bagging|award of (?:order|contract)|letter of award|\bnew order",
        "good",
        1,
    ),
    ("buyback", "Buyback", r"buy ?back", "good", 1),
)
ROUTINE = re.compile(
    r"newspaper|trading window|reg(?:ulation|\.)? ?74|74 ?\(5\)|certificate under|earnings call transcript|audio|"
    r"investor meet|analyst|intimation of (?:schedule|board)|board meeting intimation|loss of (?:share )?certificate|"
    r"duplicate|esop|scrutinizer|voting result|annual general meeting|\bagm\b|postal ballot|book closure|record date|"
    r"compliance",
    re.I,
)


def classify(title: str) -> str | None:
    """Key of the first matching flag; None for routine or unrecognised announcements."""
    if ROUTINE.search(title):
        return None
    low = title.lower()
    return next((key for key, _, pattern, _, _ in FLAGS if re.search(pattern, low)), None)


def clean_title(title: str) -> str:
    t = re.sub(r"^Announcement under Regulation 30 \(LODR\) ?-? ?", "", title, flags=re.I)
    return re.sub(r"\s+", " ", t.replace("_", " ").replace("''", "'")).strip()[:140]


def governance(c: Company) -> Section:
    s, ann = Section("gov", "Announcements and governance signals"), c.rows("announcements")
    src = "exchange announcements, headlines only"
    if ann.empty:
        s.add("n", "Announcements read", None, reason="no announcement in the lake")
        return s
    ann = ann.assign(day=pd.to_datetime(ann["period_label"], errors="coerce").dt.date, key=ann["title"].map(classify))
    ann = ann[ann["day"].notna()].drop_duplicates(["day", "title"])
    since = min(ann["day"])
    s.add("n", "Announcements read", len(ann), "n", max(ann["day"]), src)
    s.add("since", "Announcements held since", since, "date", None, src)
    s.say("Read {gov.n} announcements since {gov.since}; older ones are not in the data, and only headlines are read.")
    label = {k: (lb, st, w) for k, lb, _, st, w in FLAGS}
    hit = ann[ann["key"].notna()].sort_values("day", ascending=False)
    for key in [k for k in label if (hit["key"] == k).any()]:
        rows, (text, status, weight) = hit[hit["key"] == key], label[key]
        s.add(f"{key}_n", f"{text}: announcements", len(rows), "n", rows["day"].iloc[0], src)
        s.add(f"{key}_last", f"{text}: latest", rows["day"].iloc[0], "date", None, src)
        s.check(key, text, status, f"{{gov.{key}_n}} announcement(s), latest {{gov.{key}_last}}", weight)
    if not any(label[k][1] == "bad" for k in hit["key"]):
        s.check("clean", "No warning sign in recent headlines", "neutral", "", 1)
    if len(hit):
        rows = [[x.day, label[x.key][0], clean_title(x.title)] for x in hit.head(10).itertuples()]
        s.tables.append(
            Table(
                "news",
                "What the company announced",
                ["Date", "Kind", "Headline"],
                rows,
                ["date", "text", "text"],
                max(ann["day"]),
                src,
            )
        )
    rt = c.rows("ratings")
    if len(rt):
        x = rt.iloc[0]
        s.add("credit", "Credit rating", f"{x['rating']} ({x['agency']})", "text", x["date"], "rating agency rationale")
    return s


def last_quarter_name(c: Company) -> str:
    return quarter(c.quarters.index[-1]) if len(c.quarters) else "n/a"
