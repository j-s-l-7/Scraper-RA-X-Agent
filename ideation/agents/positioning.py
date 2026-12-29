# ruff: noqa: E501
"""What others expect and do: analysts' estimates, insiders and named holders, futures and options positions.

All three rest on thin or vendor data, so each says what it could not verify. Rules found in the data:

* ``eps_trend`` is sometimes on another basis than the estimate itself (RELIANCE, Dec 2026: half), so it is used
  only where its current value equals the consensus.
* the insider feed gives ``value`` and the price in its text in US dollars, so rupee values are recomputed as
  shares times that day's NSE close.
* a row that says "acquisition" can be a transfer inside the promoter group, so only trades that look like market
  trades are counted.
* option rows are totals per expiry, without strikes or prices.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ideation.agents.context import Company, fy
from ideation.agents.facts import Gap, Section, Table

# ── what analysts expect ────────────────────────────────────────────────────────────────────────────────────────
ESTIMATES = "Yahoo Finance analyst estimates"
YEARS = (("0y", "fy0", "this financial year"), ("+1y", "fy1", "next financial year"))
MIN_ANALYSTS = 3
REVISION = 3.0
"""Change of the consensus, in percent, from which estimates count as raised or cut; 8 or more weighs most."""
LEAD = 1.5
"""and at least two estimates, half as many again as the other way, moved the same way."""
SAME_BASIS = (0.6, 1.6)
"""Vendor's last-year EPS against the company's own: outside this it is another currency, basis or share count."""


def _change(new: float | None, old: float | None, price: float | None) -> float | None:
    """Percent change; None across a sign change or from a base too small to divide by."""
    if new is None or old is None or old <= 0 or new <= 0 or (price and old / price < 0.002):
        return None
    return 100 * (new / old - 1)


def basis_fault(vendor: float | None, own: float | None, estimate: float | None, price: float | None) -> str | None:
    """Why the vendor's per-share figures cannot be set beside the company's, or None when they can."""
    if vendor is not None and own is not None and abs(own) >= 1:
        ratio = vendor / own
        if not SAME_BASIS[0] <= ratio <= SAME_BASIS[1]:
            return "the vendor's last-year earnings per share do not match the company's accounts"
        return None
    if estimate is not None and own is not None and own >= 1 and not 0.2 <= estimate / own <= 5:
        return "the estimate is implausible against the company's last earnings per share"
    if estimate is not None and price and estimate > 0 and not 2 <= price / estimate <= 500:
        return "the estimate is implausible against the share price"
    return None


def expectations(c: Company, prices: bool = True) -> Section:
    s, rows = Section("expectations", "What analysts expect"), c.rows("estimates")
    if rows.empty:
        s.add("analysts", "Analysts", None, reason="no analyst estimate collected in the last 45 days")
        return s
    found = {
        (int(r.ago), r.estimate_type, r.period, r.field): float(r.value) for r in rows.itertuples() if pd.notna(r.value)
    }
    days = {int(a): d for a, d in zip(rows["ago"], rows["as_of"], strict=True)}
    day = days[0]

    def get(kind: str, period: str, field: str, ago: int = 0) -> float | None:
        return found.get((ago, kind, period, field))

    def add(key: str, label: str, value: object, unit: str, reason: str = "") -> None:
        s.add(key, label, value, unit, day, ESTIMATES, reason=reason)

    price = c.number("close")
    count = get("eps", "0y", "numberOfAnalysts") or get("eps", "+1y", "numberOfAnalysts")
    add("analysts", "Analysts with an estimate", count, "n", "no analyst has an earnings estimate")
    add("day", "Estimates read on", day, "date")
    own = c.years["eps"].dropna() if len(c.years) and "eps" in c.years else pd.Series(dtype=float)
    fault = basis_fault(get("eps", "0y", "yearAgoEps"), float(own.iloc[-1]) if len(own) else None,
                        get("eps", "0y", "avg"), price)  # fmt: skip
    if fault:
        s.gaps.append(Gap("expectations.eps", "Earnings estimates", fault))
    elif count:
        _earnings(c, s, get, days, add, price, own)
    if count and count < MIN_ANALYSTS:
        s.check("few", "Too few analysts to lean on", "neutral", "{expectations.analysts} with an estimate", 1)
    _recommendations(s, get, add, day)
    if prices and price:
        _target(s, get, add, price, count)
    if s.lines:
        s.say(
            "Estimates and price targets are opinions, and often too hopeful; a target alone counts neither for nor against."
        )
    return s


def _earnings(c: Company, s: Section, get, days, add, price: float | None, own: pd.Series) -> None:
    if len(own) and get("eps", "0y", "yearAgoEps") is not None:
        end = own.index[-1]
        add("year0", "This financial year", fy(date(end.year + 1, end.month, 1)), "text")
    up = down = 0.0
    counted = False
    table = []
    for period, key, label in YEARS:
        avg, ya = get("eps", period, "avg"), get("eps", period, "yearAgoEps")
        add(f"eps_{key}", f"Expected earnings per share, {label}", avg, "inr", "no estimate")
        base = ya if period == "0y" else get("eps", "0y", "avg")
        add(f"growth_{key}", f"Expected earnings growth, {label}", _change(avg, base, price), "%+",
            "no figure for the year before" if base is None else "not meaningful: a loss, or a very small base")  # fmt: skip
        n, hi, lo = (get("eps", period, f) for f in ("numberOfAnalysts", "high", "low"))
        spread = (
            100 * (hi - lo) / abs(avg)
            if n and n >= MIN_ANALYSTS and avg and hi is not None and lo is not None
            else None
        )
        add(f"spread_{key}", f"Spread between the highest and lowest estimate, {label}", spread, "%",
            "too few analysts, or no range")  # fmt: skip
        chg = {}
        for ago in (30, 60):
            moved = None
            then = get("eps", "0y", "yearAgoEps", ago)
            now = get("eps", "0y", "yearAgoEps")
            # a different "last year" means the financial year has rolled over: "0y" names another year
            if then is not None and now is not None and abs(then - now) <= 0.01 * max(abs(now), 1):
                moved = _change(avg, get("eps", period, "avg", ago), price)
            if moved is not None:
                chg[ago] = moved
                add(
                    f"chg{ago}_{key}",
                    f"Change in the estimate since about {'a month' if ago == 30 else 'two months'} ago, {label}",
                    moved,
                    "%+",
                )
                if s.get(f"then{ago}") is None:
                    add(
                        f"then{ago}",
                        f"Earlier estimate used, about {'a month' if ago == 30 else 'two months'} ago",
                        days[ago],
                        "date",
                    )
        current = get("eps_trend", period, "current")
        if current is not None and avg and abs(current / avg - 1) <= 0.02:
            for ago in (30, 90):
                add(f"trend{ago}_{key}", f"Vendor's own record: change over {ago} days, {label}",
                    _change(current, get("eps_trend", period, f"{ago}daysAgo"), price), "%+")  # fmt: skip
        elif current is not None:
            s.gaps.append(Gap(f"expectations.trend_{key}", f"Vendor's record of past estimates, {label}",
                              "it is on a different basis from the estimate itself"))  # fmt: skip
        u, d = get("eps_revisions", period, "upLast30days"), get("eps_revisions", period, "downLast30days")
        if u is not None and d is not None:
            up, down, counted = up + u, down + d, True
        table.append([label.capitalize(), avg, lo, hi, n, chg.get(30), chg.get(60), u, d])
    s.tables.append(Table("estimates", "Earnings per share estimates",
                          ["Year", "Consensus", "Lowest", "Highest", "Analysts", "Change, ~1 month", "Change, ~2 months", "Raised", "Lowered"],
                          table, ["text", "inr", "inr", "inr", "n", "%+", "%+", "n", "n"], days[0], ESTIMATES,
                          "raised and lowered count estimate changes in the last 30 days"))  # fmt: skip
    if counted:
        add("up", "Estimates raised in the last 30 days, both years", up, "n")
        add("down", "Estimates lowered in the last 30 days, both years", down, "n")
    s.say(
        "The consensus expects earnings of {expectations.eps_fy0} a share this financial year and {expectations.eps_fy1} the year after "
        "(analysts with an estimate: {expectations.analysts})."
    )
    if not s.say(
        "That is {expectations.growth_fy0} on the last reported year, then {expectations.growth_fy1} more the year after."
    ):
        s.say("That is {expectations.growth_fy0} on the last reported year.")
    moved = _revision(s)
    if moved:
        key, since = moved
        s.say(f"The next-year consensus has moved {{expectations.{key}}} since " + since + ".")
    s.say("Estimate changes by analysts in the last month: raised {expectations.up}, lowered {expectations.down}.")
    s.say(
        "For next year the highest and lowest estimates are {expectations.spread_fy1} apart, as a share of the consensus."
    )
    _revision_check(s, moved, up if counted else None, down if counted else None)


def _revision(s: Section) -> tuple[str, str] | None:
    """The longest comparison available for next year's consensus: our stored snapshots first, then the vendor's."""
    for key, since in (("chg60_fy1", "{expectations.then60}"), ("chg30_fy1", "{expectations.then30}"),
                       ("trend90_fy1", "three months ago, by the vendor's record"),
                       ("trend30_fy1", "a month ago, by the vendor's record")):  # fmt: skip
        if s.get(key) is not None:
            return key, since
    return None


def _revision_check(s: Section, moved: tuple[str, str] | None, up: float | None, down: float | None) -> None:
    """Raised or cut only when the consensus moved and more estimates moved the same way: a consensus also moves
    when an analyst joins or leaves."""
    if moved is None or up is None or down is None or (s.get("analysts") or 0) < MIN_ANALYSTS:
        return
    key, since = moved
    change, month = s.get(key), s.get("chg30_fy1")
    if month is not None and abs(month) >= 1 and month * change < 0:
        return  # the last month has gone the other way
    weight = 3 if abs(change) >= 8 else 2
    text = f"next year's consensus {{expectations.{key}}} since {since}; estimates raised in a month: {{expectations.up}}, lowered: {{expectations.down}}"
    if change >= REVISION and up >= max(2, LEAD * down):
        s.check("raised", "Analysts are raising estimates", "good", text, weight)
    elif change <= -REVISION and down >= max(2, LEAD * up):
        s.check("cut", "Analysts are cutting estimates", "bad", text, weight)


def _recommendations(s: Section, get, add, day: date) -> None:
    kinds = ("strongBuy", "buy", "hold", "sell", "strongSell")
    rows = []
    for period, label in (
        ("0m", "Now"),
        ("-1m", "A month ago"),
        ("-2m", "Two months ago"),
        ("-3m", "Three months ago"),
    ):
        v = [get("recommendation", period, k) for k in kinds]
        if all(x is not None for x in v) and sum(v):
            rows.append([label, *v])
    if not rows or rows[0][0] != "Now":
        add("rec_total", "Recommendations", None, "n", "none collected")
        return
    _, sb, b, h, sl, ss = rows[0]
    add("rec_total", "Recommendations", sb + b + h + sl + ss, "n")
    add("rec_buy", "Buy or strong buy", sb + b, "n")
    add("rec_hold", "Hold", h, "n")
    add("rec_sell", "Sell or strong sell", sl + ss, "n")
    s.tables.append(Table("recommendations", "Recommendations", ["When", "Strong buy", "Buy", "Hold", "Sell", "Strong sell"],
                          rows, ["text", *["n"] * 5], day, ESTIMATES))  # fmt: skip
    s.say(
        "Recommendations: {expectations.rec_total}, of which buy {expectations.rec_buy}, hold {expectations.rec_hold} and sell {expectations.rec_sell}."
    )


def _target(s: Section, get, add, price: float, count: float | None) -> None:
    median, low, high = (get("price_target", "current", k) for k in ("median", "low", "high"))
    voices = max(count or 0, s.get("rec_total") or 0)
    reason = ("no price target" if median is None else "fewer than three analysts" if voices < MIN_ANALYSTS
              else "implausible against the share price" if not 0.3 <= median / price <= 3 else "")  # fmt: skip
    if reason:
        add("target", "Median price target", None, "inr", reason)
        return
    add("target", "Median price target", median, "inr")
    add("target_low", "Lowest price target", low, "inr")
    add("target_high", "Highest price target", high, "inr")
    add("target_gap", "Median target against the last close", 100 * (median / price - 1), "%+")
    s.say(
        "The median price target is {expectations.target}, {expectations.target_gap} from the last close, in a range of {expectations.target_low} to {expectations.target_high}."
    )


# ── insiders and named holders ──────────────────────────────────────────────────────────────────────────────────
FEED = "insider disclosures as listed by Yahoo Finance, valued at that day's NSE close"
VERBS = {"Sale": "sold", "Purchase": "bought", "Acquisition": "bought"}
OTHER = {"Gift": "gift", "Other": "other transfer", "Conversion": "conversion", "Exercise": "options exercised",
         "Disposition": "other transfer"}  # fmt: skip
CORE = re.compile(r"promoter|director|chairman|chief|officer|executive|president", re.I)
PRICE_BANDS = ((0.0095, 0.012), (0.9, 1.1))
"""The row's price over the day's close when it was a market price: the feed quotes dollars (83 to 105 rupees
each), and the second band covers rupees should it ever change."""
BUY_PCT, SELL_PCT = 0.1, 0.5
"""Net market buying or selling, percent of market value, from which it counts. Buying is rarer, so it counts sooner."""
MOVE_PP = 0.5


def classify_trades(rows: pd.DataFrame, mcap: float | None) -> pd.DataFrame:
    """One row per reported transaction with ``what``, ``core`` (promoter or director), ``cr`` and ``side``
    (+1, -1, or 0 when it is not counted as a market trade)."""
    if rows.empty:
        return rows.assign(what=[], core=[], cr=[], side=[])
    t = rows.copy()
    text = t["text"].fillna("").astype(str)
    verb = text.str.split(" ").str[0]
    t["shares"] = pd.to_numeric(t["shares"], errors="coerce")
    close = pd.to_numeric(t["close"], errors="coerce").where(lambda v: v > 0)
    t["cr"] = t["shares"] * close / 1e7
    ratio = pd.to_numeric(t["value"], errors="coerce") / t["shares"].where(t["shares"] > 0) / close
    near = np.logical_or.reduce([ratio.between(*b) for b in PRICE_BANDS])
    t["what"] = verb.map(VERBS).fillna(verb.map(OTHER)).fillna("nature not stated")
    t["core"] = t["position"].fillna("").astype(str).str.contains(CORE)
    t = t.assign(near=near).drop_duplicates(["insider", "start_date", "what", "shares"])
    side = t["what"].map({"sold": -1, "bought": 1}).fillna(0).astype(int)
    t.loc[(side != 0) & ~t["near"], "what"] = "off-market or unpriced"
    side = side.where(t["near"] & t["cr"].notna(), 0)
    # the same number of shares going the other way within a week is a transfer between holders
    day = pd.to_datetime(t["start_date"])
    for i in t.index[side != 0]:
        twin = (
            (side == -side[i])
            & ((t["shares"] / t.at[i, "shares"] - 1).abs() <= 0.01)
            & ((day - day[i]).abs().dt.days <= 7)
        )
        if twin.any():
            t.loc[[i, *t.index[twin]], "what"] = "transfer between holders"
    # a trust is a party to a family arrangement, and so is every promoter who deals on the same day
    trust = t["insider"].fillna("").astype(str).str.contains(r"\btrust\b", case=False) & verb.loc[t.index].isin(VERBS)
    t.loc[trust, "what"] = "family or trust transfer"
    moved = set(t.loc[t["what"].isin(["family or trust transfer", "transfer between holders"]), "start_date"])
    promoter = t["position"].fillna("").astype(str).str.contains("promoter", case=False)
    t.loc[(side != 0) & promoter & t["start_date"].isin(moved) & t["what"].isin(["sold", "bought"]), "what"] = (
        "family or trust transfer"
    )
    side = side.where(t["what"].isin(["sold", "bought"]), 0)
    volume = pd.to_numeric(t["volume"], errors="coerce")
    block = (side != 0) & ((t["shares"] > volume.fillna(0)) | ((side > 0) & (t["cr"] > 0.05 * (mcap or np.inf))))
    t.loc[block, "what"] = "block too large for the market"
    return t.assign(side=side.where(~block, 0)).drop(columns="near")


def insiders(c: Company, own: Section) -> Section:
    s, a = Section("insiders", "What insiders and large holders do"), c.ctx.as_of
    _trades(c, s, own)
    _named_holders(c, s, a)
    _funds(c, s)
    return s


def _trades(c: Company, s: Section, own: Section) -> None:
    a, mcap = c.ctx.as_of, c.number("mcap")
    rows = c.rows("insiders")
    if rows.empty:
        s.add("trades", "Insider transactions", None,
              reason="the feed lists none in the past year; it may be incomplete")  # fmt: skip
        return
    t = classify_trades(rows, mcap)
    last = max(t["start_date"])
    s.add("trades", "Insider transactions listed, past year", len(t), "n", last, FEED)
    s.add(
        "skipped",
        "Of which not counted: gifts, transfers, blocks and unpriced rows",
        int((t["side"] == 0).sum()),
        "n",
        last,
        FEED,
    )
    net = {}
    for days, key, label in ((90, "90", "past 90 days"), (365, "365", "past year")):
        x = t[(t["start_date"] > a - timedelta(days=days)) & (t["side"] != 0)]
        core = x[x["core"]]
        net[key] = float((core["cr"] * core["side"]).sum())
        s.add(f"net_{key}", f"Promoters and directors, market buying less selling, {label}", net[key], "cr", a, FEED)
        if mcap:
            s.add(
                f"net_{key}_pct",
                f"The same as a share of market value, {label}",
                round(100 * net[key] / mcap, 2),
                "%+",
                a,
                FEED,
            )
        if key == "365":
            s.add(
                "bought",
                "Promoters and directors, bought at market prices, past year",
                float(core.loc[core["side"] > 0, "cr"].sum()),
                "cr",
                a,
                FEED,
            )
            s.add(
                "sold",
                "Promoters and directors, sold at market prices, past year",
                float(core.loc[core["side"] < 0, "cr"].sum()),
                "cr",
                a,
                FEED,
            )
            s.add(
                "buyers",
                "Promoters and directors who bought",
                int(core.loc[core["side"] > 0, "insider"].nunique()),
                "n",
                a,
                FEED,
            )
            s.add(
                "sellers",
                "Promoters and directors who sold",
                int(core.loc[core["side"] < 0, "insider"].nunique()),
                "n",
                a,
                FEED,
            )
            rest = x[~x["core"]]
            s.add(
                "others_net",
                "Other reporting holders, buying less selling, past year",
                float((rest["cr"] * rest["side"]).sum()),
                "cr",
                a,
                FEED,
            )
    if (s.get("buyers") or 0) + (s.get("sellers") or 0):
        s.say("In the past year people the feed lists as promoters or directors bought {insiders.bought} and sold {insiders.sold} near the market price "
              "(people buying: {insiders.buyers}; selling: {insiders.sellers}).")  # fmt: skip
    else:
        s.say(
            "No trade near the market price by anyone the feed lists as a promoter or director appears for the past year."
        )
    s.say(
        "Listed transactions: {insiders.trades}; not counted as market trades (gifts, transfers, blocks or unpriced): {insiders.skipped}."
    )
    top = t.sort_values(["cr", "start_date"], ascending=False, na_position="last").head(8)
    s.tables.append(Table("trades", "Largest listed transactions, past year", ["Date", "Who", "Role", "What", "Shares", "Value at close"],
                          [[x.start_date, x.insider, x.position, x.what, x.shares, x.cr] for x in top.itertuples()],
                          ["date", "text", "text", "text", "n", "cr"], last, FEED,
                          "the feed does not say how a trade was made"))  # fmt: skip
    _trade_check(s, own, net, mcap)


def _trade_check(s: Section, own: Section, net: dict[str, float], mcap: float | None) -> None:
    if not mcap:
        return
    for key, when in (("90", "90 days"), ("365", "year")):
        value, pct = net[key], 100 * net[key] / mcap
        buying = value >= 1 and pct >= BUY_PCT
        selling = value <= -1 and pct <= -SELL_PCT
        if not (buying or selling):
            continue
        yoy, qoq = own.get("prom_yoy"), own.get("prom_qoq")
        counted = (selling and ((yoy is not None and yoy <= -2) or (qoq is not None and qoq <= -2))) or (
            buying and yoy is not None and yoy >= 1
        )
        if counted:  # the owners section already judges the same shares through the holding pattern
            s.say(
                "These trades go with the change in promoter holding shown under owners, so they are not counted twice."
            )
            return
        text = f"net {{insiders.net_{key}}} in the past {when}, {{insiders.net_{key}_pct}} of market value"
        if buying:
            s.check("buying", "Promoters or directors are buying", "good", text, 3 if pct >= 0.5 else 2)
        else:
            s.check("selling", "Promoters or directors are selling heavily", "bad", text, 3 if pct <= -2 else 2)
        return


def quarter_end(d: date) -> bool:
    return d.month in (3, 6, 9, 12) and (d + timedelta(days=1)).month != d.month


def house(name: str) -> str:
    """The first word of a holder's name, to spot one holder filed under two names."""
    n = name.lower()
    return "lic" if n.startswith(("life insurance corporation", "lici", "lic ")) else n.split(" ")[0]


def _renamed(moves: list[list]) -> list[list]:
    """Drop a "no longer listed" and a "newly listed" line of one fund house with about the same stake."""
    out, new = list(moves), [m for m in moves if m[4] == "newly listed"]
    for gone in (m for m in moves if m[4] == "no longer listed"):
        twin = next(
            (n for n in new if n[1] == gone[1] and house(n[0]) == house(gone[0]) and abs(n[3] - gone[2]) < MOVE_PP),
            None,
        )
        if twin is not None:
            new.remove(twin)
            out.remove(gone)
            out.remove(twin)
    return out


def holder_moves(rows: pd.DataFrame) -> tuple[date, date, list[list]] | None:
    """(earlier, latest, moves) between a company's last two quarter-end filings; a move is
    [name, type, before, after, what]. None without two comparable filings."""
    if rows.empty:
        return None
    r = rows[rows["period_end"].map(quarter_end) & rows["pct"].notna()]
    ends = sorted(set(r["period_end"]))
    size = r.groupby("period_end")["holder_id"].nunique()
    while len(ends) >= 2 and size[ends[-1]] < 0.5 * size[ends[-2]]:  # a filing that is only partly loaded
        ends.pop()
    ends = ends[-2:]
    if len(ends) < 2 or (ends[1] - ends[0]).days > 100:
        return None
    before, after = (r[r["period_end"] == e].groupby("holder_id").agg(name=("name", "first"), cat=("category", "first"),
                     pct=("pct", "sum")) for e in ends)  # fmt: skip
    out = []
    for h in sorted(set(before.index) | set(after.index)):
        x = before.loc[h] if h in before.index else None
        y = after.loc[h] if h in after.index else None
        row = y if y is not None else x
        old, new = None if x is None else float(x["pct"]), None if y is None else float(y["pct"])
        if abs((new or 0) - (old or 0)) < MOVE_PP:
            continue
        what = "newly listed" if old is None else "no longer listed" if new is None else "added" if new > old else "cut"
        out.append([str(row["name"]), str(row["cat"]), old, new, what])
    out = _renamed(out)
    out.sort(key=lambda m: (-abs((m[3] or 0) - (m[2] or 0)), m[0]))
    return ends[0], ends[1], out


def _named_holders(c: Company, s: Section, a: date) -> None:
    found = holder_moves(c.rows("holders"))
    src = "quarterly shareholding pattern, named holders"
    if found is None:
        s.add("moves", "Named holders who moved", None, reason="no two comparable quarterly filings with named holders")
        return
    then, now, moves = found
    s.add("q_then", "Earlier filing compared", then, "date", then, src)
    s.add("q_now", "Latest filing compared", now, "date", now, src)
    s.add("moves", "Named holders who moved by half a point or more", len(moves), "n", now, src)
    for key, what, label in (("new", "newly listed", "newly listed"), ("gone", "no longer listed", "no longer listed"),
                             ("added", "added", "holding more"), ("cut", "cut", "holding less")):  # fmt: skip
        s.add(f"h_{key}", f"Named holders {label}", sum(m[4] == what for m in moves), "n", now, src)
    if moves:
        s.say("Named holders between {insiders.q_then} and {insiders.q_now}: up half a point or more: {insiders.h_added}; down: "
              "{insiders.h_cut}; newly listed: {insiders.h_new}; no longer listed: {insiders.h_gone}.")  # fmt: skip
        s.tables.append(Table("holders", "Named holders who moved", ["Holder", "Type", "Before", "After", "What"], moves[:12],
                              ["text", "text", "%", "%", "text"], now, src,
                              "small holders are not named, so leaving the list can mean falling below the line; where the stakes match, one fund house filing under a new name is left out"))  # fmt: skip
    else:
        s.say("No named holder moved by half a point or more between {insiders.q_then} and {insiders.q_now}.")


def _funds(c: Company, s: Section) -> None:
    rows, houses = c.rows("funds"), c.ctx.frames.get("fund_houses", pd.DataFrame())
    names = ", ".join(sorted(houses["amc"])) if len(houses) else ""
    src = "monthly mutual fund portfolios"
    if rows.empty:
        s.add("mf_value", "Held by the collected mutual funds", None,
              reason=f"only {names or 'no'} fund portfolios are collected, and they show no shares of it")  # fmt: skip
        return
    month = max(rows["month"])
    x = rows[rows["month"] == month]
    s.add("mf_value", "Held by the collected mutual funds", float(x["value"].sum()), "cr", month, src)
    s.add("mf_schemes", "Collected schemes holding it", int(x["scheme"].nunique()), "n", month, src)
    s.add("mf_house", "Fund houses collected", names, "text", month, src)
    s.say("Mutual funds: only {insiders.mf_house} portfolios are collected; schemes there holding it: {insiders.mf_schemes}, "
          "worth {insiders.mf_value}. This says little about fund ownership as a whole.")  # fmt: skip


# ── futures and options ─────────────────────────────────────────────────────────────────────────────────────────
FO = "NSE futures and options bhavcopy"
FLAT_OI, FLAT_PRICE = 3.0, 1.0
BUILD = {
    (True, True): "more positions while the price rose (long build-up)",
    (False, True): "more positions while the price fell (short build-up)",
    (True, False): "positions closed while the price rose (short covering)",
    (False, False): "positions closed while the price fell (long unwinding)",
}
MIN_DAYS = 7
"""A contract closer to expiry than this is not annualised: a day's noise would become hundreds of percent."""


def build_up(price_pct: float, oi_pct: float) -> str:
    if abs(oi_pct) < FLAT_OI or abs(price_pct) < FLAT_PRICE:
        return "no clear build-up"
    return BUILD[(price_pct > 0, oi_pct > 0)]


def derivatives(c: Company) -> Section:
    s, a = Section("derivatives", "Futures and options positions"), c.ctx.as_of
    rows = c.rows("futures")
    fut = rows[rows["instrument"] == "STF"] if len(rows) else rows
    if fut.empty or max(fut["date"]) < a - timedelta(days=7):
        s.add("oi", "Futures open interest", None, reason="not in the derivatives segment")
        return s
    day = max(fut["date"])
    oi = fut.groupby("date")["oi"].sum()
    s.add("day", "Positions read on", day, "date", day, FO)
    s.add("oi", "Futures open interest, shares, all months", oi.loc[day], "n", day, FO)
    adj = c.px("px")
    acted = c.rows("actions")
    splits = acted[acted["action_type"].isin(["split", "bonus"])]["ex_date"] if len(acted) else []
    for days, key, label in ((7, "1w", "a week"), (30, "1m", "a month")):
        earlier = [d for d in oi.index if d <= day - timedelta(days=days)]
        then = max(earlier) if earlier else None
        rolled = key == "1w" and then is not None and any(then <= e <= day for e in set(fut["expiry"]))
        px_now, px_then = (adj[adj.index <= np.datetime64(d, "D")] if d else adj.iloc[:0] for d in (day, then))
        reason = ("no futures data that far back" if then is None
                  else "a monthly expiry falls in between" if rolled
                  else "a split or bonus in between changes the share count" if any(then < x <= day for x in splits)
                  else "a business was separated in between" if (e := c.price_events.get("demerger")) is not None and then < e["day"] <= day
                  else "")  # fmt: skip
        if reason or not len(px_then) or not oi.loc[then]:
            s.add(f"oi_{key}", f"Change in open interest over {label}", None, "%+", reason=reason or "no earlier price")
            continue
        d_oi = 100 * (oi.loc[day] / oi.loc[then] - 1)
        d_px = 100 * (float(px_now.iloc[-1]) / float(px_then.iloc[-1]) - 1)
        s.add(f"then_{key}", f"Compared with, {label} ago", then, "date", then, FO)
        s.add(f"oi_{key}", f"Change in open interest over {label}", d_oi, "%+", day, FO)
        s.add(f"px_{key}", f"Change in the share price over {label}", d_px, "%+", day, "NSE closes")
        s.add(
            f"build_{key}",
            f"What that combination is called, {label}",
            build_up(d_px, d_oi),
            "text",
            day,
            "price and open interest",
        )
        s.say(f"Since {{derivatives.then_{key}}} the price moved {{derivatives.px_{key}}} and futures open interest "
              f"{{derivatives.oi_{key}}}: {{derivatives.build_{key}}}.")  # fmt: skip
    _premium(c, s, fut[fut["date"] == day], rows, day)
    for key, label in (("strikes", "Strikes with the most open interest"), ("implied_move", "Move priced by options")):
        s.gaps.append(
            Gap(
                f"derivatives.{key}",
                label,
                "the collected file has option totals per expiry only, without strikes or prices",
            )
        )
    if s.lines:
        s.say(
            "This shows how traders are placed; it has not been tested as a signal and does not count for or against."
        )
    key = next((k for k in ("1w", "1m") if s.get(f"build_{k}") not in (None, "no clear build-up")), None)
    if key:
        s.check("position", "Futures positions", "neutral", f"{{derivatives.build_{key}}}", 1)
    return s


def _premium(c: Company, s: Section, now: pd.DataFrame, rows: pd.DataFrame, day: date) -> None:
    far = now[[(e - day).days >= MIN_DAYS for e in now["expiry"]]].sort_values("expiry")
    spot = c.rows("spot")
    spot = spot[spot["date"] == day]["close"] if len(spot) else []
    if far.empty or not len(spot) or not float(spot.iloc[0]) > 0 or not far["close"].iloc[0] > 0:
        s.add("premium", "Futures price against the share price", None, "%+", reason="no matching price")
        return
    x = far.iloc[0]
    expiry, gap = x["expiry"], 100 * (float(x["close"]) / float(spot.iloc[0]) - 1)
    left = (expiry - day).days
    s.add("expiry", "Contract used", expiry, "date", day, FO)
    s.add("premium", "Futures price against the share price", gap, "%+", day, FO)
    s.add("premium_year", "The same, at a yearly rate", gap * 365 / left, "%+", day, FO,
          "a dividend due before expiry lowers it")  # fmt: skip
    s.say(
        "The {derivatives.expiry} future trades {derivatives.premium} from the share price, {derivatives.premium_year} at a yearly rate."
    )
    o = rows[(rows["date"] == day) & (rows["instrument"] == "STO") & (rows["expiry"] == expiry)]
    put, call = (float(o.loc[o["option_type"] == k, "oi"].sum()) for k in ("PE", "CE"))
    s.add("pcr", "Put to call open interest, same expiry", put / call if call > 0 and len(o) else None, "ratio", day, FO,
          reason="no call positions")  # fmt: skip
    s.say("For that expiry there are {derivatives.pcr} put positions for each call position.")
