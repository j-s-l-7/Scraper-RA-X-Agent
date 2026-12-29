# ruff: noqa: E501
"""The verdict drawn from the other sections, and what the reader should know about the data behind it.

The verdict is a rule, not an opinion: every check has a sign and a weight, and the balance of them is reported with
the strongest points on each side. It carries no price target and promises no return.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ideation.agents import technical as T
from ideation.agents.context import Company, fy, quarter
from ideation.agents.facts import Check, Dossier, Section, Table
from ideation.agents.stops import distance

POINTS = 5
MARGIN_DROP = 3.0
"""Percentage points of operating margin: the results trigger used by the idea lists."""
AUDIT = ("filings.auditor_modified", "filings.going_concern", "filings.auditor_resigned")
SERIOUS = ("gov.", "qual.beneish", "liq.adv", *AUDIT)
"""Checks that cap the verdict at cautious when they are bad and of the highest weight."""


UNSCORED = ("derivatives.", "expectations.few")
"""Context that is not a judgement: futures positions are untested as a signal, and thin analyst coverage says
nothing about the company. Counting them would pull every score towards zero."""


def scored(k: Check) -> bool:
    """Text read from filings is shown but not scored, except an auditor's warning: about one extracted guidance
    figure in seven is misread."""
    if k.key.startswith(UNSCORED):
        return False
    return not k.key.startswith("filings.") or (k.status == "bad" and k.key in AUDIT)


def balance_of(checks: list[Check]) -> float | None:
    """-100 (everything against) to 100 (everything for), weighted; None with fewer than six judgements."""
    w = [(c.weight, {"good": 1, "bad": -1}.get(c.status, 0)) for c in checks if c.status != "unknown"]
    if len(w) < 6:
        return None
    return 100 * sum(a * b for a, b in w) / sum(a for a, _ in w)


def verdict(score: float | None, serious: bool) -> str:
    if score is None:
        return "not enough data for a view"
    if serious:
        return "cautious"
    return "favourable" if score >= 25 else "cautious" if score <= -15 else "mixed"


def line_of(c: Check) -> str:
    return f"{c.label}: {c.text}" if c.text else c.label


def thesis(c: Company, d: Dossier, skip: tuple[str, ...] = ()) -> Section:
    """``skip``: sections left out of the question (the business mode leaves out prices and valuation)."""
    s, a = Section("thesis", "Verdict"), c.ctx.as_of
    if "val" in skip:
        skip = (*skip, "peers")
    checks = [k for k in d.checks() if k.key.partition(".")[0] not in (*skip, "thesis") and scored(k)]
    good, bad = ([k for k in checks if k.status == x] for x in ("good", "bad"))
    score = balance_of(checks)
    serious = [k for k in bad if k.weight >= 3 and k.key.startswith(SERIOUS)]
    s.add("verdict", "Balance of evidence", verdict(score, bool(serious)), "", a, "rule on all checks")
    s.add(
        "score",
        "Score (-100 all against, 100 all for)",
        score,
        "n+",
        a,
        "rule on all checks",
        reason="fewer than six checks",
    )
    s.add("good", "Points for", len(good), "n", a, "rule on all checks")
    s.add("bad", "Points against", len(bad), "n", a, "rule on all checks")
    s.say(
        "On balance the evidence is {thesis.verdict}: {thesis.good} points for, {thesis.bad} against, "
        "score {thesis.score}."
    )
    if serious:
        s.say(f"Capped at cautious because of: {serious[0].label.lower()}.")
    for name, group in (("For", good), ("Against", bad)):
        for k in group[:POINTS]:
            s.say(f"{name}: {line_of(k)}", d)
    if "val" not in skip:
        falls = (d.get("val.implied_roic") or 0) < (d.get("val.roic") or 0)
        for t in (
            "What you must believe: profit grows {val.implied} a year for ten years. It delivered "
            "{val.delivered} over five.",
            "What you must believe: a return on capital of {val.implied_roic} is enough for this price; it earned "
            "{val.roic} last year."
            if falls
            else "What you must believe: return on capital rises to {val.implied_roic} from {val.roic}.",
            "What you must believe: return on equity reaches {val.implied_roe}. It earned {val.roe_now} "
            "over three years.",
        ):
            if s.say(t, d):
                break
    if not skip:
        _triggers(c, s)
        _size(c, s, d)
    return s


def _triggers(c: Company, s: Section) -> None:
    a, px, close = c.ctx.as_of, c.px("px").dropna(), c.number("close")
    if close is not None:
        away = distance(px)
        s.add("stop_pct", "Stop distance", 100 * away, "%", a, "one and a half usual monthly moves, 10% to 20%")
        s.add("stop", "Price stop", close * (1 - away), "inr", a, "last close less the stop distance")
        s.say("Leave if it closes below {thesis.stop}, {thesis.stop_pct} under the last close.")
    if len(px) >= 200 and close is not None:
        level = float(T.sma(px, 200).iloc[-1])
        s.add("trend", "200-day average", level, "inr", a, "closing prices")
        if px.iloc[-1] > level:
            s.say("The trend breaks at a close below {thesis.trend}, the 200-day average.")
        else:
            s.say("The trend turns up at a close above {thesis.trend}, the 200-day average.")
    q = c.quarters
    if len(q) >= 4 and pd.notna(q["rev"].iloc[-4]):
        due = q.index[-4]  # the quarter a year before the next results
        s.add(
            "rev_bar", "Revenue of the same quarter last year", float(q["rev"].iloc[-4]), "cr", due, "company accounts"
        )
        text = "At the next results, revenue below {thesis.rev_bar} would mean it is shrinking on the year"
        if not c.lender and pd.notna(q["ebitda"].iloc[-4]) and q["rev"].iloc[-4] > 0:
            bar = 100 * float(q["ebitda"].iloc[-4] / q["rev"].iloc[-4]) - MARGIN_DROP
            s.add(
                "margin_bar",
                "Operating margin three points under the same quarter last year",
                bar,
                "%",
                due,
                "company accounts",
            )
            text += ", and an operating margin below {thesis.margin_bar} would be three points worse"
        s.say(text + ".")
    if (c.number("prom") or 0) > 0:
        s.add("prom_bar", "Promoter holding two points lower", c.number("prom") - 2, "%", a, "shareholding pattern")
        s.say("Promoters going below {thesis.prom_bar} in one quarter would be a warning.")


def _size(c: Company, s: Section, d: Dossier) -> None:
    s.say("Room to trade: {liq.five_day} can be sold in a week at a tenth of the volume.", d)


# ── the data behind it ──────────────────────────────────────────────────────────────────────────────────────────
DOCS = (("annual_report", "Annual reports"), ("concall_transcript", "Earnings call transcripts"),
        ("concall_ppt", "Investor presentations"), ("credit_rating", "Rating rationales"))  # fmt: skip


def _price_events(c: Company, s: Section) -> None:
    src = "NSE notices and prices"
    for kind, e in c.price_events.items():
        s.add(f"{kind}_day", {"demerger": "Business separated on", "notice": "Bonus or split corrected on",
                              "odd": "Unexplained price move on"}[kind], e["day"], "date", e["day"], src)  # fmt: skip
        s.add(f"{kind}_move", "Price change that day before correction", 100 * (e["factor"] - 1), "%+", e["day"], src)
    if "demerger" in c.price_events:
        s.say("A business was separated on {data.demerger_day}; earlier prices are restated by that day's opening price, "
              "and multiples are left out.")  # fmt: skip
    if "notice" in c.price_events:
        s.say("Prices before {data.notice_day} are restated for a bonus or split that the data vendor recorded "
              "only in part.")  # fmt: skip
    if "odd" in c.price_events:
        s.check("odd", "A price move without an explanation", "neutral", "{data.odd_move} on {data.odd_day}", 2)


def data_quality(c: Company, d: Dossier) -> Section:
    s, a = Section("data", "Data behind this"), c.ctx.as_of
    s.add("price_day", "Prices to", a, "date", a, "exchange files")
    s.add("basis", "Accounts used", c.basis, "", None, "screener.in")
    if len(c.quarters):
        end = c.quarters.index[-1]
        s.add("quarter", "Latest quarter", quarter(end), "", end, "company accounts")
        age = (c.ctx.today - end).days
        s.add("quarter_age", "Days since that quarter ended", age, "days", c.ctx.today, "company accounts")
        if age > 140:
            s.check("stale", "The latest quarter is old", "bad", "{data.quarter} ended {data.quarter_age} ago", 2)
    if len(c.years):
        s.add("year", "Latest full year", fy(c.years.index[-1]), "", c.years.index[-1], "company accounts")
    s.add("years", "Years of accounts", len(c.years), "n", None, "company accounts")
    s.say("Figures use {data.basis} accounts to {data.quarter} and {data.year}, and prices to {data.price_day}.")
    _price_events(c, s)
    docs = c.rows("documents")
    if len(docs):  # the catalogue also lists files that are no longer, or not yet, on disk
        root = Path(c.ctx.settings.documents_root)
        there = docs["text_path"].map(lambda p: isinstance(p, str) and (root / p).is_file())
        s.add(
            "lost",
            "Catalogued filings without a file on disk",
            int((~there.astype(bool)).sum()),
            "n",
            a,
            "local document store",
        )
        docs = docs[there.astype(bool)]
    rows = []
    for kind, label in DOCS:
        x = docs[docs["doc_type"] == kind] if len(docs) else docs
        dates = pd.to_datetime(x["doc_date"]).dropna() if len(x) else []
        years = pd.to_numeric(x["fiscal_year"], errors="coerce").dropna() if len(x) else []
        newest = quarter_or_year(kind, dates, years)
        rows.append([label, len(x), newest])
    s.tables.append(
        Table(
            "docs",
            "Filings that can be read",
            ["Kind", "Files", "Newest"],
            rows,
            ["text", "n", "text"],
            a,
            "local document store",
        )
    )
    g = c.rows("gaps")
    if len(g) and int(g["open"].sum()):
        worst = ", ".join(f"{r.dataset.replace('_', ' ')} {int(r.open)}" for r in g[g["open"] > 0].itertuples())
        s.add("open", "Known holes in the data", worst, "", None, "completeness ledger")
        s.say("Known holes: {data.open}.")
    moves = c.px("tr").dropna().pct_change().abs()
    if len(moves) and moves.max() > 0.4:
        day = pd.Timestamp(moves.idxmax()).date()
        s.add(
            "jump",
            "Largest one-day move in the price history",
            100 * float(moves.max()),
            "%",
            day,
            "adjusted prices",
            "may be a corporate action the price source did not adjust for",
        )
        s.add("jump_day", "Day of that move", day, "date", day, "adjusted prices")
        s.say(
            "A one-day move of {data.jump} on {data.jump_day} may be an unadjusted corporate action; "
            "returns across it are doubtful."
        )
    s.add("missing", "Values that could not be shown", len(d.gaps()), "n", a, "this report")
    s.say(
        "There is no usable news feed. {data.missing} values are missing; each is listed with its reason "
        "in its section."
    )
    return s


def quarter_or_year(kind: str, dates: pd.Series | list, years: pd.Series | list) -> str:
    if kind == "annual_report":
        return f"FY{int(years.max()) % 100:02d}" if len(years) else ""
    if not len(dates):
        return ""
    x = max(dates)
    return f"{x:%b %Y}"
