"""The risk report as one Section: facts, tables, judgements and a few plain sentences."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ideation.agents.facts import Gap, Section, Table, fmt
from ideation.portfolio import alloc
from ideation.portfolio import costs as cm
from ideation.portfolio import engine as pe
from ideation.risk import engine as E
from ideation.risk import stress as S
from ideation.tools.tax import days_to_long_term, first_long_term_date

# (good up to, bad above) unless noted. Judgement calls for a long-only book of Indian equities.
THRESHOLDS = {
    "eff_names": (15.0, 10.0),  # reversed: most single-name risk has gone by 15 equal names; under 10 it dominates
    "top5": (35.0, 50.0),  # % of capital; half the book in five names makes it five bets
    "vol_ratio": (1.10, 1.35),  # book / index volatility; a tenth above the index is normal for a stock book
    "beta": (1.00, 1.20),  # above 1.2 a market fall is amplified by more than a fifth
    "var99": (3.0, 4.5),  # one-day 99% loss, % of capital; a broad index book sits near 2 to 3
    "drawdown_gap": (0.0, 10.0),  # points worse than the index over three years
    "days_slowest": (1.0, 5.0),  # a week to leave one holding is too long for a weekly book
    "avg_corr": (0.25, 0.40),  # average pair; above 0.4 the names mostly move together
    "cluster": (15.0, 30.0),  # % of capital in the largest group of names that move together
    "filled": (5.0, 20.0),  # % of the loss history that is a stand-in; above a fifth the estimates are soft
}
CLUSTER_ABOVE = 0.6
TILT_POINTS = 20.0
LIQUIDITY_PART = 0.10
CAPITAL_MULTIPLES = (1, 10, 100)
CAP_TOLERANCE = 5e-4  # whole shares move a weight by a hair
SUSPECT_MOVE = 0.40  # a one-day move this large is more often an unadjusted corporate action than trading
SUMMARY = (
    "capital",
    "names",
    "cash",
    "herfindahl",
    "eff_names",
    "vol",
    "cov_days",
    "vol_1y",
    "index_vol",
    "beta",
    "tracking_error",
    "var95_1d_inr",
    "var99_1d_inr",
    "es99_1d_inr",
    "sold_1d",
    "capacity_1d",
    "round_trip_inr",
    "round_trip",
    "limits_checked",
    "breaches",
)
TABLE_ORDER = (
    "summary",
    "limits",
    "holdings",
    "groups",
    "size",
    "losses",
    "drawdown",
    "windows",
    "crises",
    "shocks",
    "liquidity",
    "pairs",
    "clusters",
    "tilts",
    "short",
    "suspect",
    "tax",
)
BENCH_NAME = "Nifty 500 price index"
PRICES = "NSE daily prices"
INDEX = "Nifty 500 price index (^CRSLDX)"


def limits(cfg: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The ``profile`` argument of :func:`risk_section`: the profile plus the limits kept elsewhere in the yaml."""
    name = (name or cfg["default_profile"]).lower()
    o = cfg["optimiser"]
    return {
        **cfg["profiles"][name],
        "name": name,
        "sector_cap": cfg["allocation"]["sector_warning"],
        "liquidity_adv_fraction": o["liquidity_adv_fraction"],
        "beta_band": o["beta_band"],
        "turnover_cap": o["turnover_cap"],
        "cap_slack": o["cap_slack"],
        "cov_min_obs": cfg["bl"]["cov_min_obs"],
        "ridge": cfg["bl"]["ridge"],
    }


def grade(x: float, good: float, bad: float) -> str:
    """Lower is better; ``good`` above ``bad`` reverses the direction."""
    if good > bad:
        x, good, bad = -x, -good, -bad
    return "good" if x <= good else "bad" if x > bad else "neutral"


class _Report:
    def __init__(self, book: E.Book, base: Any) -> None:
        self.book, self.base, self.as_of = book, base, base.as_of
        self.s = Section("risk", "Risk of the book")
        w = book.weights.astype(float)
        self.w = w[w > 0].sort_values(ascending=False, kind="stable")
        self.invested = float(self.w.sum())
        self.info = base.table.reindex(self.w.index)
        self.symbol = self.info["symbol"].fillna(pd.Series(self.w.index.astype(str), self.w.index))
        self.group = self.info["industry_group"].fillna("Unclassified")

    def add(self, key: str, label: str, value: Any, unit: str = "", source: str = PRICES, reason: str = "") -> None:
        self.s.add(key, label, value, unit, self.as_of, source, reason=reason)

    def gap(self, key: str, label: str, reason: str) -> None:
        self.s.gaps.append(Gap(f"risk.{key}", label, reason))

    def table(
        self, name: str, title: str, columns: list[tuple[str, str]], rows: list, note: str = "", source: str = PRICES
    ) -> None:
        if rows:
            cols, units = [c for c, _ in columns], [u for _, u in columns]
            self.s.tables.append(Table(name, title, cols, rows, units, self.as_of, source, note))

    def rupees(self, fraction: float) -> float:
        return fraction * self.book.capital


def _concentration(r: _Report) -> None:
    w, inv = r.w, r.invested
    r.add("capital", "Capital", float(r.book.capital), "inr0", "stored book")
    r.add("names", "Names held", len(w), "n", "stored book")
    r.add("cash", "Cash, including what buy costs used", (1 - inv) * 100, "%", "stored book")
    if not len(w):
        r.gap("concentration", "Concentration", "the book holds no shares")
        return
    by_group = w.groupby(r.group).sum().sort_values(ascending=False)
    hhi = float(((w / inv) ** 2).sum())
    r.add("largest_name", "Largest holding", r.symbol[w.index[0]], "text", "stored book")
    r.add("largest_weight", "Largest position", float(w.iloc[0]) * 100, "%", "stored book")
    r.add("top5_weight", "Five largest positions", float(w.iloc[:5].sum()) * 100, "%", "stored book")
    r.add("herfindahl", "Herfindahl of invested money", hhi, "ratio3", "stored book")
    r.add("eff_names", "Effective number of names", alloc.effective_n(w.to_numpy()), "ratio", "stored book")
    r.add("top_group", "Largest industry group", str(by_group.index[0]), "text", "company classification")
    r.add(
        "top_group_weight",
        "Weight of the largest industry group",
        float(by_group.iloc[0]) * 100,
        "%",
        "company classification",
    )
    sizes = E.size_bucket(r.base.table["mcap"]).reindex(w.index).fillna("Market value unknown")
    by_size = w.groupby(sizes).sum()
    order = [n for n, _ in E.SIZE_BUCKETS] + ["Market value unknown"]
    r.table(
        "size",
        "Size of the companies",
        [("By market value", ""), ("Weight", "%"), ("Names", "n")],
        [[n, by_size[n] * 100, int((sizes == n).sum())] for n in order if n in by_size.index],
        "no size limit is set in the profile",
        "company market values",
    )


def _risk_numbers(r: _Report, rets: E.Returns, bench: pd.Series, prof: dict) -> dict[str, Any]:
    """Volatility, beta, tracking error and variance shares."""
    w = r.w
    moves = pd.Series(E.book_moves(rets.filled, w), rets.dates).iloc[-E.LOOKBACK :]
    year = moves.iloc[-E.YEAR :]
    book_r, index_r = E.index_returns(moves.iloc[-E.YEAR - 1 :], bench)
    beta = E.beta_of(book_r, index_r)
    ok = index_r.notna()
    r.add("benchmark", "Benchmark", BENCH_NAME, "text", INDEX)
    r.add("beta", "Beta to the index, one year", beta, "ratio", INDEX, "too few days in common with the index")
    index_vol = float(index_r[ok].std() * np.sqrt(E.YEAR) * 100) if ok.sum() >= E.MIN_BETA_OBS else np.nan
    r.add("index_vol", "Index volatility, one year", index_vol, "%", INDEX, "index history is too short")
    te = float((book_r - index_r)[ok].std() * np.sqrt(E.YEAR) * 100) if np.isfinite(index_vol) else np.nan
    r.add("tracking_error", "Tracking error to the index, one year", te, "%", INDEX, "index history is too short")
    r.add("vol_1y", "Volatility of today's weights, last year", float(year.std() * np.sqrt(E.YEAR) * 100), "%")

    own_beta = pd.Series(
        {c: E.beta_of(*E.index_returns(rets.own[c].dropna().iloc[-E.YEAR - 1 :], bench)) for c in w.index}, dtype=float
    )
    stand_in = pd.Series({c: E.beta_of(*E.index_returns(rets.filled[c].iloc[-E.YEAR - 1 :], bench)) for c in w.index})
    vol = r.info["vol_1y"].astype(float) / 100
    vol = vol.fillna(float(r.base.table["vol_1y"].median()) / 100)
    got = E.covariance(
        rets.own[w.index],
        own_beta.fillna(1.0),
        vol,
        min_obs=prof.get("cov_min_obs", 120),
        ridge=prof.get("ridge", 1e-5),
    )
    shares = pd.Series(np.nan, index=w.index)
    if got is None:
        r.gap("vol", "Volatility from the covariance", "no holding has enough price history")
    else:
        cov, diag = got
        x = w.to_numpy()
        r.add(
            "vol",
            "Volatility, yearly, shrunk covariance over the days all holdings share",
            float(np.sqrt(x @ cov.to_numpy() @ x) * 100),
            "%",
        )
        r.add("cov_days", "Days of common history behind the covariance", diag["T"], "n")
        r.add("cov_short", "Holdings estimated from beta for lack of history", diag["n_short_structured"], "n")
        shares = E.variance_shares(w, cov)
    return {"moves": moves, "beta": beta, "name_beta": own_beta.fillna(stand_in), "shares": shares}


def _filled(r: _Report, rets: E.Returns) -> None:
    """Share of each name's three-year loss history that is a stand-in (0 to 1)."""
    share = rets.own.iloc[-E.LOOKBACK :].isna().mean()
    total = float((share * r.w).sum() / r.invested)
    short = share[share > 0.01]
    r.add("filled_share", "Loss history that is a stand-in, weighted", total * 100, "%")
    r.add("short_names", "Holdings with a short or broken history", len(short), "n")
    r.table(
        "short",
        "Short price histories",
        [("Name", ""), ("Days filled", "%"), ("Weight", "%")],
        [[r.symbol[c], v * 100, r.w[c] * 100] for c, v in short.sort_values(ascending=False).items()],
        "missing days take the industry group's median return, which is calmer than a single share, so the loss, "
        "drawdown and stress figures are probably too low for these names",
    )
    odd = rets.own.iloc[-E.LOOKBACK :]
    r.table(
        "suspect",
        "Price moves to check before trusting the figures",
        [("Name", ""), ("Date", "date"), ("Move", "%+")],
        [[r.symbol[c], d.date(), x * 100] for c in odd.columns for d, x in odd[c][odd[c].abs() > SUSPECT_MOVE].items()],
        "one-day moves this large are often a corporate action the price series did not adjust for",
    )


def _losses(r: _Report, rets: E.Returns, moves: pd.Series) -> None:
    ten = E.book_moves(rets.filled.iloc[-E.LOOKBACK :], r.w, 10)
    sd = float(moves.std())
    r.add("loss_days", "Days of returns behind the loss estimates", len(moves), "n")
    rows = []
    for h, series in ((1, moves.to_numpy()), (10, ten)):
        for level in (95, 99):
            x = E.loss_estimates(series, level / 100, sd, h)
            key = f"{level}_{h}d"
            label = f"{level}% over {h} day{'s' if h > 1 else ''}"
            r.add(f"var{key}", f"Value at risk, {label}", x["var"] * 100, "%")
            r.add(f"var{key}_inr", f"Value at risk in rupees, {label}", r.rupees(x["var"]), "inr0")
            r.add(f"es{key}", f"Expected shortfall, {label}", x["es"] * 100, "%")
            r.add(f"es{key}_inr", f"Expected shortfall in rupees, {label}", r.rupees(x["es"]), "inr0")
            r.add(f"nvar{key}", f"Value at risk if returns were normal, {label}", x["normal_var"] * 100, "%")
            rows.append(
                [
                    f"{h} day{'s' if h > 1 else ''}",
                    f"{level}%",
                    x["var"] * 100,
                    r.rupees(x["var"]),
                    x["es"] * 100,
                    r.rupees(x["es"]),
                    x["normal_var"] * 100,
                    r.rupees(x["normal_var"]),
                    x["normal_es"] * 100,
                    r.rupees(x["normal_es"]),
                ]
            )
    r.table(
        "losses",
        "Loss estimates, percent of capital",
        [
            ("Horizon", ""),
            ("Confidence", ""),
            ("Value at risk", "%"),
            ("In rupees", "inr0"),
            ("Expected shortfall", "%"),
            ("In rupees", "inr0"),
            ("Normal value at risk", "%"),
            ("In rupees", "inr0"),
            ("Normal shortfall", "%"),
            ("In rupees", "inr0"),
        ],
        rows,
        f"today's positions applied to {len(moves)} past days; the ten-day figures use overlapping windows, so "
        "they rest on far fewer independent periods; the normal columns take the mean as zero and the daily spread of "
        "the same days, times the square root of ten for ten days",
    )


def _drawdowns(r: _Report, rets: E.Returns, bench: pd.Series) -> None:
    daily = pd.Series(E.book_moves(rets.filled, r.w), rets.dates)
    level = bench.reindex(rets.dates.union(bench.index)).ffill()
    rows = []
    for years in (3, 5):
        n = min(years * E.YEAR, len(daily))
        x = daily.iloc[-n:]
        book, peak, trough = E.drawdown(x)
        index_moves = level.pct_change().reindex(x.index)
        idx, ipeak, itrough = E.drawdown(index_moves) if index_moves.notna().all() else (np.nan, None, None)
        r.add(f"dd{years}", f"Worst fall of today's weights, {years} years", book * 100, "%+")
        r.add(
            f"index_dd{years}",
            f"Worst fall of the index, {years} years",
            idx * 100,
            "%+",
            INDEX,
            "index history is too short",
        )
        rows.append(
            [
                f"{years} years",
                book * 100,
                peak.date(),
                trough.date(),
                idx * 100,
                ipeak and ipeak.date(),
                itrough and itrough.date(),
            ]
        )
    r.table(
        "drawdown",
        "Worst peak-to-trough fall",
        [
            ("Period", ""),
            ("Book", "%+"),
            ("Peak", "date"),
            ("Trough", "date"),
            ("Index", "%+"),
            ("Index peak", "date"),
            ("Index trough", "date"),
        ],
        rows,
        "today's weights applied to the past, which flatters names that have done well; weights held constant "
        "by daily rebalancing",
    )


def _recent_stress(r: _Report, rets: E.Returns, bench: pd.Series) -> None:
    sessions = pd.DatetimeIndex(r.base.prices.sessions)
    level = bench.reindex(sessions.union(bench.index)).ffill().reindex(sessions).dropna()
    offset = len(sessions) - len(level)
    own = rets.own.to_numpy()
    rows = []
    for h in S.WINDOWS:
        moves = E.book_moves(rets.filled, r.w, h) if len(rets.dates) >= h else np.array([])
        for k, (i, j, idx) in enumerate(S.worst_windows(level.to_numpy(), h)):
            a, b = i + offset, j + offset  # sessions a..b; returns a..b-1 of the panel without its first day
            book = float(moves[a])
            missing = np.isnan(own[a:b]).mean(axis=0)
            filled = float((missing * r.w.reindex(rets.own.columns).to_numpy()).sum() / r.invested)
            rows.append(
                [
                    f"{h} day{'s' if h > 1 else ''}",
                    sessions[a].date(),
                    sessions[b].date(),
                    idx * 100,
                    book * 100,
                    r.rupees(book),
                    filled * 100,
                ]
            )
            if k == 0:
                r.add(f"worst{h}d_index", f"Worst {h}-day index move, five years", idx * 100, "%+", INDEX)
                r.add(f"worst{h}d_book", f"Today's book in that window ({h} days)", book * 100, "%+")
                r.add(f"worst{h}d_inr", f"Today's book in that window, rupees ({h} days)", r.rupees(book), "inr0")
    r.table(
        "windows",
        "The index's worst windows of the last five years, applied to today's book",
        [
            ("Window", ""),
            ("From close", "date"),
            ("To close", "date"),
            ("Index", "%+"),
            ("Book", "%+"),
            ("Change in value", "inr0"),
            ("Filled", "%"),
        ],
        rows,
        "windows of one length do not overlap; Filled is the weighted share of days that use a stand-in return",
    )


def _old_stress(r: _Report, bench: pd.Series, beta: float) -> None:
    start = pd.Timestamp(r.base.prices.sessions[0])
    old = S.old_falls(bench, start) if len(bench) else []
    if not old:
        r.gap("crises", "Older crises", "the index history holds no deep fall before the stock prices begin")
        return
    if not np.isfinite(beta):
        r.gap("crises", "Older crises", "the book has no beta to scale the index fall with")
        return
    rows = []
    for k, (name, peak, trough, fall) in enumerate(old):
        loss = max(beta * fall, -r.invested)
        rows.append([name, peak.date(), trough.date(), fall * 100, loss * 100, r.rupees(loss)])
        if k == 0:
            r.add("crisis_name", "Deepest older fall", name, "text", INDEX)
            r.add("crisis_index", "Index move in the deepest older fall", fall * 100, "%+", INDEX)
            r.add("crisis_loss", "Estimated book move in that fall", loss * 100, "%+", INDEX)
            r.add("crisis_inr", "Estimated loss in that fall, rupees", r.rupees(-loss), "inr0", INDEX)
    r.table(
        "crises",
        "Older crises: beta times the index fall (an approximation)",
        [
            ("Episode", ""),
            ("Index peak", "date"),
            ("Index trough", "date"),
            ("Index", "%+"),
            ("Book, estimated", "%+"),
            ("Change in value", "inr0"),
        ],
        rows,
        "the stock prices do not reach these dates; one year's beta is assumed to hold in a crisis, which has "
        "usually been too kind to smaller companies",
        INDEX,
    )


def _shocks(r: _Report, beta: float) -> None:
    by_group = r.w.groupby(r.group).sum()
    rows = []
    for key, name, loss in S.shocks(beta, float(by_group.max()), float(r.w.iloc[0]), r.invested):
        r.add(f"shock_{key}", name, loss * 100, "%")
        r.add(f"shock_{key}_inr", f"{name}, rupees", r.rupees(loss), "inr0")
        rows.append([name, loss * 100, r.rupees(loss)])
    r.table(
        "shocks",
        "Set shocks",
        [("Scenario", ""), ("Loss", "%"), ("In rupees", "inr0")],
        rows,
        "the combined case simply adds the three, so the largest name and group are counted twice over",
        "stored weights and beta to the Nifty 500 price index",
    )


def _days_text(x: float) -> str:
    return "no trading" if not np.isfinite(x) else "under 0.1" if x < 0.1 else f"{x:,.1f}"


def _liquidity(r: _Report) -> pd.Series:
    adv = r.info["adv20"].astype(float)
    days = E.days_to_sell(r.w, r.book.capital, adv, LIQUIDITY_PART)
    for c in r.w.index[days.isna()]:
        r.gap(f"adv_{int(c)}", f"Days to sell {r.symbol[c]}", "no traded value in the last 20 sessions")
    if days.notna().any():
        slow = days.idxmax()
        r.add("slowest_name", "Slowest holding to sell", r.symbol[slow], "text")
        r.add("slowest_days", "Days to sell the slowest holding", float(days[slow]), "ratio")
        capacity = float((LIQUIDITY_PART * adv.where(adv > 0) * pe.CR / r.w).min())
        r.add("capacity_1d", "Largest capital at which every traded holding sells in one day", capacity, "inr0")
    r.add("sold_1d", "Share of the book that can be sold in one day", E.sold_in_one_day(r.w, days) * 100, "%")
    rows = []
    for m in CAPITAL_MULTIPLES:
        d = days * m
        slow = d.idxmax() if d.notna().any() else None
        rows.append(
            [
                r.book.capital * m,
                None if slow is None else r.symbol[slow],
                None if slow is None else _days_text(float(d[slow])),
                E.sold_in_one_day(r.w, d) * 100,
            ]
        )
        if m > 1:
            r.add(
                f"sold_1d_x{m}", f"Share sold in one day at {m} times the capital", E.sold_in_one_day(r.w, d) * 100, "%"
            )
    r.table(
        "liquidity",
        "Selling the book at 10% of average daily traded value",
        [("Capital", "inr0"), ("Slowest holding", ""), ("Days for it", "text"), ("Sold in one day", "%")],
        rows,
        "20-day average; a falling market usually trades less than this",
    )
    return days


def _correlation(r: _Report, rets: E.Returns) -> None:
    if len(r.w) < 2:
        r.gap("correlation", "Correlation between holdings", "needs at least two names")
        return
    corr = E.correlations(rets.own[r.w.index])
    found = E.pairs(corr)
    if not found:
        r.gap("correlation", "Correlation between holdings", "no two names share enough trading days")
        return
    r.add("avg_corr", "Average pairwise correlation, one year", float(np.mean([p[2] for p in found])), "ratio")
    r.add("pairs_measured", "Pairs with enough common days", len(found), "n")
    r.table(
        "pairs",
        "Closest pairs, one year",
        [("Name", ""), ("Name", ""), ("Correlation", "ratio")],
        [[r.symbol[a], r.symbol[b], c] for a, b, c in found[:3]],
    )
    groups = sorted(E.clusters(corr, CLUSTER_ABOVE), key=lambda g: -r.w[g].sum())
    r.add("clusters", "Groups of holdings that move together", len(groups), "n")
    r.add("cluster_weight", "Largest such group, weight", float(r.w[groups[0]].sum()) * 100 if groups else 0.0, "%")
    r.table(
        "clusters",
        f"Holdings linked by a correlation above {CLUSTER_ABOVE}",
        [("Names", ""), ("Combined weight", "%")],
        [[", ".join(r.symbol[c] for c in g), float(r.w[g].sum()) * 100] for g in groups],
        "a name joins a group if it is that close to any one member",
    )


TILT_WORDS = {
    "value": ("Value (earnings yield)", "cheaper than most listed companies", "dearer than most listed companies"),
    "quality": ("Quality (return on equity)", "higher return on equity than most", "lower return on equity than most"),
    "momentum": ("Momentum (twelve-month return)", "recent winners", "recent losers"),
    "size": ("Size (market value)", "larger than most listed companies", "smaller than most listed companies"),
    "volatility": ("Volatility (one year)", "more volatile than most listed shares", "calmer than most listed shares"),
}


def _tilts(r: _Report) -> None:
    got = E.tilt(r.w, r.base.table)
    rows, strong = [], []
    for key, (label, high, low) in TILT_WORDS.items():
        if key not in got:
            r.gap(f"tilt_{key}", f"Tilt: {label}", "no holding has this measure")
            continue
        p, cover = got[key]
        r.add(f"tilt_{key}", f"Tilt: {label}, percentile", p, "score")
        lean = (high if p > 50 else low) if abs(p - 50) > TILT_POINTS else ""
        if lean:
            strong.append(lean)
        rows.append([label, p, lean or "no strong tilt", cover * 100])
    r.add("tilts", "Strong tilts", ", ".join(strong) if strong else "none", "text")
    r.table(
        "tilts",
        "Style against the whole market",
        [("Measure", ""), ("Percentile", "score"), ("Leans to", ""), ("Weight measured", "%")],
        rows,
        f"weighted average percentile, 50 is neutral; a tilt is more than {TILT_POINTS:.0f} points from it. Ranked "
        "among all listed companies, most of them very small and volatile, so a book can read as large or calm "
        "and still hold much of its money in small companies",
        "company statements and NSE daily prices",
    )


def _costs_and_tax(r: _Report, costs: dict, bought: dict[int, date] | None) -> None:
    total = sum(cm.round_trip(float(x) * r.book.capital, costs) for x in r.w)
    r.add("round_trip_inr", "Cost of buying and later selling the book", float(total), "inr0", "cost model")
    r.add("round_trip", "Round-trip cost, percent of capital", total / r.book.capital * 100, "ratio", "cost model")
    if not bought:
        r.gap("tax", "Days to long-term tax treatment", "purchase dates were not given")
        return
    rows = []
    for c in r.w.index:
        if c not in bought:
            r.gap(f"tax_{int(c)}", f"Long-term date of {r.symbol[c]}", "no purchase date")
            continue
        rows.append([r.symbol[c], bought[c], first_long_term_date(bought[c]), days_to_long_term(bought[c], r.as_of)])
    r.table(
        "tax",
        "Holding period for capital gains tax",
        [("Name", ""), ("Bought", "date"), ("Long term from", "date"), ("Days to go", "n")],
        rows,
        "",
        "Income-tax holding rule",
    )


def _limits(r: _Report, prof: dict, costs: dict, beta: float) -> None:
    """Every limit the profile carries, with what the book actually does."""
    rows: list[list[str]] = []
    breaches: list[str] = []
    checked = []

    def row(label: str, allowed: str, actual: str, ok: bool) -> None:
        rows.append([label, allowed, actual, "pass" if ok else "breach"])
        checked.append(label)
        if not ok:
            breaches.append(label)

    def missing(key: str, label: str, reason: str) -> None:
        r.gap(f"limit_{key}", f"Limit: {label}", reason)

    w = r.w
    if "cap" in prof:
        cap = float(prof["cap"])
        if "cap_slack" in prof and prof.get("target_names"):
            ticket = cm.min_ticket(costs)
            k = alloc.cardinality(r.book.capital, prof["target_names"], ticket)
            eff = alloc.effective_cap(cap, r.book.capital, ticket, k, prof["cap_slack"])
            r.add("cap_effective", "Position cap at this capital", eff * 100, "%", "profile")
            label = "Largest position, cap at this capital"
            allowed = fmt(eff * 100, "%")
            if eff > cap:
                allowed += f" (profile {fmt(cap * 100, '%')}, raised for small capital)"
            row(label, allowed, fmt(w.iloc[0] * 100, "%"), w.iloc[0] <= eff + CAP_TOLERANCE)
        else:
            row("Largest position", fmt(cap * 100, "%"), fmt(w.iloc[0] * 100, "%"), w.iloc[0] <= cap + CAP_TOLERANCE)
    else:
        missing("cap", "position cap", "not in the profile")
    if "sector_cap" in prof:
        top = float(w.groupby(r.group).sum().max())
        row(
            "Largest industry group",
            fmt(prof["sector_cap"] * 100, "%"),
            fmt(top * 100, "%"),
            top <= prof["sector_cap"] + CAP_TOLERANCE,
        )
    else:
        missing("sector", "industry group cap", "not in the profile")
    if "liquidity_adv_fraction" in prof:
        frac = float(prof["liquidity_adv_fraction"])
        cap_w = pe.liquidity_cap(r.info["adv20"].astype(float).fillna(0.0), r.book.capital, frac)
        over = int((w > cap_w + 1e-9).sum())
        row(
            "Position against average daily traded value",
            f"at most {fmt(frac * 100, '%')} of a day",
            f"{over} above",
            over == 0,
        )
    else:
        missing("liquidity", "liquidity cap", "not in the profile")
    if "names_range" in prof:
        lo, hi = prof["names_range"]
        allowed = f"{lo} to {hi}"
        most = alloc.cardinality(r.book.capital, hi, cm.min_ticket(costs))
        if most < lo:
            allowed += f" (this capital can hold at most {most})"
        row("Number of names", allowed, str(len(w)), lo <= len(w) <= hi)
    if "beta_band" in prof and np.isfinite(beta):
        band = float(prof["beta_band"])
        row("Beta to the index", f"{1 - band:.2f} to {1 + band:.2f}", f"{beta:.2f}", abs(beta - 1) <= band)
    else:
        missing("beta", "beta band", "not in the profile" if "beta_band" not in prof else "the book has no beta")
    if "vol_target" in prof and r.s.get("vol") is not None:
        row(
            "Volatility",
            fmt(prof["vol_target"] * 100, "%"),
            fmt(r.s.get("vol"), "%"),
            r.s.get("vol") <= prof["vol_target"] * 100,
        )
    if "turnover_cap" in prof:
        missing("turnover", "turnover cap", "no earlier book is given to compare with")
    r.table(
        "limits",
        f"Limits of the {prof.get('name', 'given')} profile",
        [("Limit", ""), ("Allowed", "text"), ("Actual", "text"), ("Result", "")],
        rows,
        "",
        "profile settings",
    )
    if checked:
        r.add("limits_checked", "Limits checked", len(checked), "n", "profile")
        r.add("breaches", "Limits breached", len(breaches), "n", "profile")
        r.add(
            "breach_list",
            "Which limits are breached",
            "; ".join(x.lower() for x in breaches) or "none",
            "text",
            "profile",
        )


def _holdings(r: _Report, shares: pd.Series, beta: pd.Series, days: pd.Series) -> None:
    by_group = r.w.groupby(r.group).sum().sort_values(ascending=False)
    var = shares.groupby(r.group).sum(min_count=1)
    r.table(
        "groups",
        "Industry groups",
        [("Industry group", ""), ("Weight", "%"), ("Share of variance", "%"), ("Names", "n")],
        [[g, x * 100, var.get(g, np.nan) * 100, int((r.group == g).sum())] for g, x in by_group.items()],
        source="company classification and NSE daily prices",
    )
    vol = r.info["vol_1y"]
    r.table(
        "holdings",
        "Holdings",
        [
            ("Name", ""),
            ("Industry group", ""),
            ("Weight", "%"),
            ("Share of variance", "%"),
            ("Volatility", "%"),
            ("Beta", "ratio"),
            ("Days to sell", "text"),
            (f"At {CAPITAL_MULTIPLES[-1]} times the capital", "text"),
        ],
        [
            [
                r.symbol[c],
                r.group[c],
                x * 100,
                shares[c] * 100,
                vol[c],
                beta[c],
                _days_text(float(days[c])),
                _days_text(float(days[c]) * CAPITAL_MULTIPLES[-1]),
            ]
            for c, x in r.w.items()
        ],
    )
    if shares.notna().any():
        top = shares.idxmax()
        r.add("top_risk_name", "Largest source of variance", r.symbol[top], "text")
        r.add("top_risk_share", "Its share of the book's variance", float(shares[top]) * 100, "%")


def _judge(r: _Report) -> None:
    s, t = r.s, THRESHOLDS

    def check(key: str, label: str, value: float | None, text: str, weight: int = 1, status: str = "") -> None:
        if value is not None:
            s.check(key, label, status or grade(float(value), *t[key]), text, weight)

    check("eff_names", "Spread across names", s.get("eff_names"), "Effective number of names is {risk.eff_names}.", 2)
    check(
        "top5",
        "Weight of the five largest",
        s.get("top5_weight"),
        "The five largest positions are {risk.top5_weight} of capital.",
    )
    if s.get("breaches") is not None:
        s.check(
            "limits",
            "Profile limits",
            "bad" if s.get("breaches") else "good",
            "Limits breached: {risk.breach_list}.",
            3,
        )
    if s.get("vol_1y") is not None and s.get("index_vol"):  # same year for both; the covariance window differs
        check(
            "vol_ratio",
            "Volatility against the index",
            s.get("vol_1y") / s.get("index_vol"),
            "Last year's volatility {risk.vol_1y} against {risk.index_vol} for the index.",
            2,
        )
    check("beta", "Sensitivity to the market", s.get("beta"), "Beta {risk.beta}.", 2)
    check(
        "var99",
        "One-day loss in a bad case",
        s.get("var99_1d"),
        "One day in a hundred loses at least {risk.var99_1d}.",
        2,
    )
    if s.get("dd3") is not None and s.get("index_dd3") is not None:
        check(
            "drawdown_gap",
            "Past fall against the index",
            s.get("index_dd3") - s.get("dd3"),
            "Worst three-year fall {risk.dd3} against {risk.index_dd3}.",
        )
    check(
        "days_slowest",
        "Ease of selling",
        s.get("slowest_days"),
        "{risk.sold_1d} of the book can be sold in one day; the slowest holding is {risk.slowest_name}.",
        2,
    )
    check("avg_corr", "Names moving together", s.get("avg_corr"), "Average pair correlation {risk.avg_corr}.")
    check(
        "cluster",
        "Largest linked group",
        s.get("cluster_weight"),
        "Weight in the largest group of closely linked names: {risk.cluster_weight}.",
    )
    check(
        "filled",
        "Quality of the price history",
        s.get("filled_share"),
        "Stand-in returns make up {risk.filled_share} of the loss history.",
    )
    if s.get("tilts") is not None:
        s.check(
            "tilts", "Style tilts", "good" if s.get("tilts") == "none" else "neutral", "Strong tilts: {risk.tilts}."
        )


def _say(r: _Report) -> None:
    s = r.s
    if not len(r.w):
        s.say("The book holds no shares; cash is {risk.cash} of capital.")
        return
    s.say(
        "Names held: {risk.names}. The largest, {risk.largest_name}, is {risk.largest_weight} of capital; the five "
        "largest are {risk.top5_weight}."
    )
    s.say(
        "Over the last year today's book had a volatility of {risk.vol_1y} against {risk.index_vol} for the "
        "{risk.benchmark}, and a beta of {risk.beta}."
    )
    s.say(
        "On one day in a hundred the book has lost {risk.var99_1d} of capital or more ({risk.var99_1d_inr}); the "
        "average of those days is {risk.es99_1d_inr}."
    )
    s.say(
        "Worst fall over three years: today's weights {risk.dd3}, the index {risk.index_dd3}. Today's weights "
        "applied to the past flatter names that have done well."
    )
    s.say(
        "A repeat of the {risk.crisis_name} (index {risk.crisis_index}) would cost roughly {risk.crisis_inr}, "
        "judged from beta alone."
    )
    s.say(
        "The share of the book that can be sold in a day is {risk.sold_1d} now, {risk.sold_1d_x10} at ten times "
        "the capital and {risk.sold_1d_x100} at a hundred times."
    )
    if s.get("breaches"):
        s.say("Outside the profile limits: {risk.breach_list}.")
    if s.get("short_names"):
        s.say(
            "Holdings with short or broken price histories: {risk.short_names}; loss and drawdown figures are "
            "probably understated."
        )


def _summary(r: _Report) -> None:
    """The headline numbers that no other table carries, then the tables in reading order."""
    facts = {f.key: f for f in r.s.facts}
    rows = [[f.label, f.text()] for f in (facts.get(f"risk.{k}") for k in SUMMARY) if f is not None]
    r.table(
        "summary",
        "Headline numbers",
        [("Measure", ""), ("Value", "text")],
        rows,
        "cash is what the stored weights leave over, so it includes money spent on buy costs; the index is a "
        "price index while share returns include dividends",
        "stored book, NSE daily prices, Nifty 500 price index and cost model",
    )
    r.s.tables.sort(key=lambda t: TABLE_ORDER.index(t.name))


def risk_section(
    book: E.Book, base: Any, bench: pd.Series, profile: dict, costs: dict, *, bought: dict[int, date] | None = None
) -> Section:
    """Risk report of ``book`` at ``base.as_of``. ``bench``: index closes by date. ``profile``: see :func:`limits`."""
    r = _Report(book, base)
    bench = pd.Series(np.asarray(bench, dtype=float), index=pd.DatetimeIndex(pd.to_datetime(bench.index))).dropna()
    bench = bench[bench.index <= pd.Timestamp(base.as_of)].sort_index()
    _concentration(r)
    if not len(r.w):
        r.gap("market_risk", "Volatility, loss, stress, liquidity and tilt figures", "the book holds no shares")
        _summary(r)
        _say(r)
        return r.s
    rets = E.book_returns(base, [int(c) for c in r.w.index])
    got = _risk_numbers(r, rets, bench, profile)
    _filled(r, rets)
    _losses(r, rets, got["moves"])
    _drawdowns(r, rets, bench)
    _recent_stress(r, rets, bench)
    _old_stress(r, bench, got["beta"])
    _shocks(r, got["beta"])
    days = _liquidity(r)
    _correlation(r, rets)
    _tilts(r)
    _costs_and_tax(r, costs, bought)
    _limits(r, profile, costs, got["beta"])
    _holdings(r, got["shares"], got["name_beta"], days)
    _summary(r)
    _judge(r)
    _say(r)
    return r.s
