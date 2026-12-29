"""Sections from the accounts: growth, earnings quality, balance sheet and, for lenders, asset quality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ideation.agents.context import Company, core_profit, fy, quarter
from ideation.agents.facts import Section, Table
from ideation.agents.universe import cagr

SRC = "company accounts via screener.in"
NEUTRAL_TAX = 0.2517
"""Company tax rate of the regime most firms use: 22% plus surcharge and cess."""


def pct(new: pd.Series, old: pd.Series) -> pd.Series:
    """Percent change, absent when the base is zero or negative."""
    return 100 * (new / old.where(old > 0) - 1)


def safe(a: pd.Series, b: pd.Series, scale: float = 1.0) -> pd.Series:
    return scale * a / b.where(b > 0)


def last(s: pd.Series, k: int = 1) -> float | None:
    return float(s.iloc[-k]) if len(s) >= k and pd.notna(s.iloc[-k]) else None


# ── growth ──────────────────────────────────────────────────────────────────────────────────────────────────────
def growth(c: Company) -> Section:
    s, q, y = Section("gr", "Growth and results"), c.quarters, c.years
    if not len(q) and not len(y):
        s.add("rev_yoy", "Revenue growth, latest quarter", None, reason="no accounts in the lake")
        return s
    src = f"{SRC}, {c.basis}"
    end = q.index[-1] if len(q) else None
    for m, label, unit in (
        ("rev_yoy", "Revenue growth, latest quarter", "%+"),
        ("np_yoy", "Profit growth, latest quarter", "%+"),
        ("rev_ttm_g", "Revenue growth, last four quarters", "%+"),
        ("np_ttm_g", "Profit growth, last four quarters", "%+"),
    ):
        s.add(m, label, c.number(m), unit, end, src, reason="a quarter is missing or the base was a loss")
    for m, label in (("rev_cagr3", "Revenue growth a year, 3 years"), ("rev_cagr5", "Revenue growth a year, 5 years"),
                     ("np_cagr3", "Profit growth a year, 3 years"), ("np_cagr5", "Profit growth a year, 5 years"),
                     ("eps_cagr3", "Growth in earnings per share a year, 3 years"),
                     ("eps_cagr5", "Growth in earnings per share a year, 5 years")):  # fmt: skip
        s.add(
            m,
            label,
            c.number(m),
            "%+",
            y.index[-1] if len(y) else None,
            src,
            reason="too few years or a loss at either end",
        )
    if len(q):
        s.add("quarter", "Latest quarter", quarter(end), "text", end, src)
        _quarters(c, s, q, src)
        _bridge(c, s, q, src)
    if len(y) >= 2:
        _years(c, s, y, src)
    _growth_checks(s)
    return s


def _quarters(c: Company, s: Section, q: pd.DataFrame, src: str) -> None:
    f = q.reset_index()
    same = f["period_end"].map({d: i for i, d in enumerate(f["period_end"])})
    ago = [
        next(
            (j for j in range(i) if (d.year - f["period_end"][j].year) * 12 + d.month - f["period_end"][j].month == 12),
            None,
        )
        for i, d in enumerate(f["period_end"])
    ]
    prof = core_profit(q).to_numpy()
    rev = q["rev"].to_numpy()

    def yoy(x: np.ndarray) -> list[float]:
        return [100 * (x[i] / x[j] - 1) if j is not None and x[j] > 0 else np.nan for i, j in enumerate(ago)]

    g_rev, g_np = yoy(rev), yoy(prof)
    margin = 100 * q["ebitda"].to_numpy() / np.where(rev > 0, rev, np.nan)
    rows = [
        [quarter(f["period_end"][i]), rev[i], g_rev[i], margin[i], prof[i], g_np[i], q["eps"].iloc[i]] for i in same
    ][-9:]
    cols = ["Quarter", "Revenue", "Growth on a year ago", "EBITDA margin", "Profit", "Growth on a year ago", "EPS"]
    s.tables.append(
        Table(
            "quarters",
            "Quarterly results",
            cols,
            rows,
            ["text", "cr", "%+", "%", "cr", "%+", "inr"],
            q.index[-1],
            src,
            "profit is for shareholders, one-off items left out where reported",
        )
    )
    prev = [x for x in g_rev[-5:-1] if np.isfinite(x)]
    if np.isfinite(g_rev[-1]) and len(prev) == 4:
        s.add(
            "accel",
            "Revenue growth against its average of the four quarters before",
            g_rev[-1] - np.mean(prev),
            "pp+",
            q.index[-1],
            src,
        )
    streak = 0
    for x in reversed(g_np):
        if not np.isfinite(x) or x <= 0:
            break
        streak += 1
    s.add("np_streak", "Quarters in a row with higher profit than a year before", streak, "n", q.index[-1], src)


def _bridge(c: Company, s: Section, q: pd.DataFrame, src: str) -> None:
    """Why the latest quarter's profit differs from a year ago. The parts add up exactly; the rest is the last line."""
    if len(q) < 5 or c.row["np_q4"] is None or pd.isna(c.number("np_q4")):
        return
    new, old = q.iloc[-1], q.iloc[-5]
    total = c.number("np_q") - c.number("np_q4")
    z = lambda r, k: 0.0 if pd.isna(r[k]) else float(r[k])  # noqa: E731
    other = (z(new, "oi") - z(new, "exc")) - (z(old, "oi") - z(old, "exc"))
    if c.lender:
        parts = [
            ["Income after interest paid", (z(new, "rev") - z(new, "int")) - (z(old, "rev") - z(old, "int"))],
            ["Other income", other],
            ["Operating costs and provisions", -(z(new, "exp") - z(old, "exp"))],
        ]
    else:
        if pd.isna(new["ebitda"]) or pd.isna(old["ebitda"]) or not old["rev"] > 0 or not new["rev"] > 0:
            return
        m0, m1 = old["ebitda"] / old["rev"], new["ebitda"] / new["rev"]
        parts = [
            ["Higher or lower revenue at last year's margin", (new["rev"] - old["rev"]) * m0],
            ["Change in EBITDA margin", (m1 - m0) * new["rev"]],
            ["Other income", other],
            ["Depreciation", -(z(new, "dep") - z(old, "dep"))],
            ["Interest", -(z(new, "int") - z(old, "int"))],
        ]
        s.add("from_rev", "Profit change from revenue", parts[0][1], "cr", q.index[-1], src)
        s.add("from_margin", "Profit change from margins", parts[1][1], "cr", q.index[-1], src)
    parts.append(["Tax, minority share and one-off items", total - sum(p[1] for p in parts)])
    s.add("np_change", "Profit change on a year ago", total, "cr", q.index[-1], src)
    s.tables.append(
        Table(
            "bridge",
            "Why the quarter's profit changed from a year ago",
            ["Source", "Effect on profit"],
            [*parts, ["Total change", total]],
            ["text", "cr"],
            q.index[-1],
            src,
            "before tax except the last line",
        )
    )


def _years(c: Company, s: Section, y: pd.DataFrame, src: str) -> None:
    prof = core_profit(y)
    eq = y["eqcap"] + y["reserves"]
    step = pd.Series(
        [np.nan, *[(b.year - a.year) for a, b in zip(y.index[:-1], y.index[1:], strict=True)]], index=y.index
    )
    g_rev, g_np = pct(y["rev"], y["rev"].shift()).where(step == 1), pct(prof, prof.shift()).where(step == 1)
    roe = safe(y["np_own"].fillna(y["np"]), (eq + eq.shift()) / 2, 100)
    df = pd.DataFrame(
        {
            "y": [fy(d) for d in y.index],
            "rev": y["rev"],
            "gr": g_rev,
            "m": safe(y["ebitda"], y["rev"], 100),
            "np": prof,
            "gn": g_np,
            "eps": y["eps"],
            "roe": roe,
            "roce": y["roce"],
            "cfo": y["cfo"],
            "fcf": y["fcf"],
        }
    ).tail(10)
    cols = [
        "Year",
        "Revenue",
        "Growth",
        "EBITDA margin",
        "Profit",
        "Growth",
        "EPS",
        "Return on equity",
        "Return on capital",
        "Operating cash flow",
        "Free cash flow",
    ]
    s.tables.append(
        Table(
            "years",
            "Ten years",
            cols,
            df.to_numpy(dtype=object).tolist(),
            ["text", "cr", "%+", "%", "cr", "%+", "inr", "%", "%", "cr", "cr"],
            y.index[-1],
            src,
        )
    )
    up = g_np.dropna().tail(10)
    s.add("np_up", "Years with higher profit, of the last ten or fewer", int((up > 0).sum()), "n", y.index[-1], src)
    s.add("np_years", "Years compared", len(up), "n", y.index[-1], src)
    if len(y) >= 11 and step.tail(10).eq(1).all():
        s.add(
            "rev_cagr10",
            "Revenue growth a year, 10 years",
            float(cagr(y["rev"].iloc[-1:].to_numpy(), y["rev"].iloc[-11:-10].to_numpy(), 10)[0]),
            "%+",
            y.index[-1],
            src,
        )
        s.add(
            "np_cagr10",
            "Profit growth a year, 10 years",
            float(cagr(prof.iloc[-1:].to_numpy(), prof.iloc[-11:-10].to_numpy(), 10)[0]),
            "%+",
            y.index[-1],
            src,
            reason="a loss at either end",
        )


def _growth_checks(s: Section) -> None:
    g = s.get
    r, n, a = g("rev_yoy"), g("np_yoy"), g("accel")
    if r is not None:
        status = "good" if r >= 15 else "bad" if r <= 0 else "neutral"
        label = {
            "good": "Sales are growing fast",
            "bad": "Sales are shrinking",
            "neutral": "Sales are growing moderately",
        }
        s.check("rev", label[status], status, "{gr.rev_yoy} in {gr.quarter}, {gr.rev_cagr5} a year over five years"
                if g("rev_cagr5") is not None else "{gr.rev_yoy} in {gr.quarter}", 2)  # fmt: skip
    if n is not None:
        status = "good" if n >= 15 else "bad" if n <= -10 else "neutral"
        label = {"good": "Profit is growing fast", "bad": "Profit is falling", "neutral": "Profit is roughly steady"}
        s.check("np", label[status], status, "{gr.np_yoy} in {gr.quarter}, {gr.np_ttm_g} over four quarters"
                if g("np_ttm_g") is not None else "{gr.np_yoy} in {gr.quarter}", 2)  # fmt: skip
    if a is not None and abs(a) >= 5:
        s.check("accel", "Growth is speeding up" if a > 0 else "Growth is slowing", "good" if a > 0 else "bad",
                "revenue growth is {gr.accel} from the average of the four quarters before", 1)  # fmt: skip
    r5, e5 = g("rev_cagr5"), g("eps_cagr5")
    if r5 is not None and e5 is not None:  # per share, so growth bought with new shares or a merger does not count
        if r5 >= 12 and e5 >= 12:
            text = "revenue {gr.rev_cagr5} and earnings per share {gr.eps_cagr5} a year over five years"
            s.check("long", "Long record of growth", "good", text, 2)
        elif e5 < 3:
            s.check(
                "long", "Little growth per share in five years", "bad", "earnings per share {gr.eps_cagr5} a year", 1
            )
    s.say("In {gr.quarter} revenue changed {gr.rev_yoy} and profit {gr.np_yoy} on a year ago.")
    s.say(
        "Profit changed by {gr.np_change} on a year ago: {gr.from_rev} from revenue and {gr.from_margin} from margins, "
        "before other income, depreciation, interest and tax."
    )
    s.say("Profit rose in {gr.np_up} of the last {gr.np_years} years.")


# ── earnings quality ────────────────────────────────────────────────────────────────────────────────────────────
def beneish(y: pd.DataFrame) -> float | None:
    """Beneish (1999) eight-factor score on the last two years. Selling costs are not reported separately, so that
    factor is held at its neutral value of 1. Above -1.78 the accounts resemble those of past manipulators."""
    need = ["rev", "recv", "ta", "fa", "dep", "np", "cfo", "eqcap", "reserves"]
    if len(y) < 2 or y.iloc[-2:][need].isna().any().any():
        return None
    p, t = y.iloc[-2], y.iloc[-1]
    if min(p["rev"], t["rev"], p["ta"], t["ta"]) <= 0 or p["recv"] <= 0:
        return None
    z = lambda r, k: 0.0 if pd.isna(r[k]) else float(r[k])  # noqa: E731

    def soft(r: pd.Series) -> float:
        return 1 - (z(r, "recv") + z(r, "stock") + z(r, "cash") + r["fa"]) / r["ta"]

    def gross(r: pd.Series) -> float:
        return 1 - z(r, "mat_pct") / 100

    def dep(r: pd.Series) -> float:
        return r["dep"] / (r["dep"] + r["fa"]) if r["dep"] + r["fa"] > 0 else np.nan

    def debt(r: pd.Series) -> float:
        return 1 - (r["eqcap"] + r["reserves"] + z(r, "nci")) / r["ta"]

    def over(a: float, b: float) -> float:
        """Ratio held between 0.2 and 5: a tiny base would swamp the score."""
        return float(np.clip(a / b, 0.2, 5)) if b > 0 and np.isfinite(a / b) else 1.0

    score = (-4.84 + 0.920 * over(t["recv"] / t["rev"], p["recv"] / p["rev"]) + 0.528 * over(gross(p), gross(t))
             + 0.404 * over(soft(t), soft(p)) + 0.892 * over(t["rev"], p["rev"]) + 0.115 * over(dep(p), dep(t)) - 0.172
             + 4.679 * (t["np"] - t["cfo"]) / t["ta"] - 0.327 * over(debt(t), debt(p)))  # fmt: skip
    return float(score)


def shares(y: pd.DataFrame) -> pd.Series:
    """Average number of shares (crore), restated for splits and bonuses because the reported EPS is.
    Absent when EPS is too small for its rounding."""
    return (y["np_own"].fillna(y["np"]) / y["eps"]).where(y["eps"].abs() >= 1)


def piotroski(y: pd.DataFrame) -> list[tuple[str, bool]] | None:
    """Eight of Piotroski's nine tests; the current ratio cannot be computed from the data."""
    if len(y) < 3 or y.iloc[-3:][["np", "ta", "rev"]].isna().any().any() or y.iloc[-1:][["cfo"]].isna().any().any():
        return None
    ta = (y["ta"] + y["ta"].shift()) / 2
    roa, turn = y["np"] / ta, y["rev"] / ta
    gross = (1 - y["mat_pct"] / 100) if y["mat_pct"].iloc[-2:].gt(0).all() else y["ebitda"] / y["rev"]
    lev, n = y["debt"].fillna(0) / y["ta"], shares(y)
    grew = n.iloc[-1] / n.iloc[-2] - 1 if pd.notna(n.iloc[-1]) and pd.notna(n.iloc[-2]) else 0.0
    return [
        ("made a profit", bool(roa.iloc[-1] > 0)),
        ("operating cash flow was positive", bool(y["cfo"].iloc[-1] > 0)),
        ("return on assets rose", bool(roa.iloc[-1] > roa.iloc[-2])),
        ("cash flow exceeded profit", bool(y["cfo"].iloc[-1] > y["np"].iloc[-1])),
        ("debt fell against assets", bool(lev.iloc[-1] <= lev.iloc[-2])),
        ("no new shares", bool(grew < 0.01)),
        ("gross margin rose", bool(gross.iloc[-1] > gross.iloc[-2])),
        ("sales rose against assets", bool(turn.iloc[-1] > turn.iloc[-2])),
    ]


def quality(c: Company) -> Section:
    s, y = Section("qual", "Profitability and earnings quality"), c.years
    src, end = f"{SRC}, {c.basis}", c.years.index[-1] if len(c.years) else None
    if len(y) < 2:
        s.add("roe", "Return on equity, last year", None, reason="fewer than two years of accounts")
        return s
    for m, label, unit in (
        ("roe", "Return on equity, last year", "%"),
        ("roe_3y", "Return on equity, three-year average", "%"),
        ("roa", "Return on assets, last year", "%"),
        ("npm_ttm", "Net margin, last four quarters", "%"),
    ):
        s.add(m, label, c.number(m), unit, end, src)
    eq, prof = y["eqcap"] + y["reserves"], y["np_own"].fillna(y["np"])
    avg_eq, avg_ta = (eq + eq.shift()) / 2, (y["ta"] + y["ta"].shift()) / 2
    d = pd.DataFrame(
        {
            "y": [fy(x) for x in y.index],
            "m": safe(prof, y["rev"], 100),
            "t": safe(y["rev"], avg_ta),
            "l": safe(avg_ta, avg_eq),
            "roe": safe(prof, avg_eq, 100),
        }
    ).tail(5)
    s.tables.append(
        Table(
            "dupont",
            "Where the return on equity comes from",
            ["Year", "Net margin", "Sales to assets", "Assets to equity", "Return on equity"],
            d.to_numpy(dtype=object).tolist(),
            ["text", "%", "ratio", "ratio", "%"],
            end,
            src,
            "return on equity is the product of the three",
        )
    )
    r3 = s.get("roe_3y")
    if c.lender:
        return s
    for m, label, unit in (
        ("roce", "Return on capital employed, last year", "%"),
        ("roce_3y", "Return on capital employed, three-year average", "%"),
        ("opm_ttm", "EBITDA margin, last four quarters", "%"),
        ("opm_5y", "EBITDA margin, five-year average", "%"),
        ("opm_q_bp", "EBITDA margin, change on a year ago", "bp+"),
        ("cfo_ebitda_3y", "Operating cash flow to EBITDA, three years", "ratio"),
        ("cfo_np_3y", "Operating cash flow to profit, three years", "ratio"),
        ("fcf_np_3y", "Free cash flow to profit, three years", "ratio"),
        ("accruals", "Accruals to assets", "%+"),
        ("oi_pbt", "Other income as a share of pre-tax profit", "%"),
        ("debtor_days", "Debtor days", "days"),
        ("debtor_chg", "Debtor days, change in a year", "n+"),
        ("ccc", "Cash conversion cycle", "days"),
    ):
        s.add(m, label, c.number(m), unit, end, src, reason="not computable from the reported lines")
    s.add(
        "m_score",
        "Beneish score",
        beneish(y),
        "ratio+",
        end,
        src,
        "selling-cost factor held neutral",
        reason="a needed line is missing",
    )
    f = piotroski(y)
    if f:
        s.add(
            "f_score",
            "Piotroski tests passed, of eight",
            sum(ok for _, ok in f),
            "n",
            end,
            src,
            "current-ratio test left out",
        )
        miss = [t for t, ok in f if not ok]
        s.add("f_missed", "Piotroski tests failed", "; ".join(miss) or "none", "text", end, src)
        s.say("Passes {qual.f_score} of eight Piotroski tests. Not met: {qual.f_missed}.")
    tax = y["tax_pct"].iloc[-1]
    if pd.notna(tax) and y["pbt"].iloc[-1] > 0:
        s.add("tax", "Tax rate, last year", tax, "%", end, src)
    _quality_checks(s, r3)
    return s


def _quality_checks(s: Section, r3: float | None) -> None:
    g = s.get
    roce, conv, acc = g("roce_3y"), g("cfo_ebitda_3y"), g("accruals")
    if roce is not None:
        status = "good" if roce >= 18 else "bad" if roce <= 10 else "neutral"
        label = {
            "good": "Earns high returns on capital",
            "bad": "Earns less than a normal cost of capital",
            "neutral": "Earns fair returns on capital",
        }
        s.check(
            "roce", label[status], status, "{qual.roce_3y} a year on average over three years, {qual.roce} last year", 3
        )
    if conv is not None:
        status = "good" if conv >= 0.7 else "bad" if conv <= 0.4 else "neutral"
        label = {
            "good": "Profit turns into cash",
            "bad": "Profit does not turn into cash",
            "neutral": "Cash conversion is middling",
        }
        s.check(
            "cash",
            label[status],
            status,
            "operating cash flow is {qual.cfo_ebitda_3y} of EBITDA over three years",
            3 if conv <= 0.4 else 2,
        )
    if acc is not None and acc >= 8:
        s.check(
            "accruals", "Much of last year's profit was not cash", "bad", "accruals were {qual.accruals} of assets", 2
        )
    if (g("oi_pbt") or 0) >= 30:
        s.check("oi", "Leans on other income", "bad", "{qual.oi_pbt} of pre-tax profit last year", 1)
    if (g("debtor_chg") or 0) >= 20:
        s.check(
            "debtors",
            "Customers are paying more slowly",
            "bad",
            "debtor days rose {qual.debtor_chg} to {qual.debtor_days}",
            2,
        )
    bp = g("opm_q_bp")
    if bp is not None and abs(bp) >= 150:
        s.check("margin", "Margins are widening" if bp > 0 else "Margins are shrinking", "good" if bp > 0 else "bad",
                "{qual.opm_q_bp} in the latest quarter on a year ago", 1 if bp > 0 else 2)  # fmt: skip
    m = g("m_score")
    if m is not None and m > -1.78:
        s.check(
            "beneish",
            "Accounting screen asks for a closer look",
            "bad",
            "Beneish score {qual.m_score}; it flags unusual "
            "patterns such as fast growth in receivables, not wrongdoing",
            1,
        )
    f = g("f_score")
    if f is not None and (f >= 7 or f <= 3):
        s.check(
            "piotroski",
            "Finances are improving" if f >= 7 else "Finances are weakening",
            "good" if f >= 7 else "bad",
            "passes {qual.f_score} of eight Piotroski tests",
            1,
        )
    if (g("tax") or 25) < 12:
        s.check("tax", "Unusually low tax", "neutral", "{qual.tax} of pre-tax profit; find out whether it lasts", 1)


# ── balance sheet ───────────────────────────────────────────────────────────────────────────────────────────────
def balance(c: Company) -> Section:
    s, y = Section("bs", "Balance sheet and use of cash"), c.years
    src = f"{SRC}, {c.basis}"
    b = c.interim if c.interim is not None else (y.iloc[-1] if len(y) else None)
    if b is None:
        s.add("debt", "Debt", None, reason="no balance sheet in the lake")
        return s
    end = b.name
    debt, cash = 0.0 if pd.isna(b["debt"]) else b["debt"], 0.0 if pd.isna(b["cash"]) else b["cash"]
    s.add("debt", "Debt, leases included", debt, "cr", end, src)
    s.add("cash", "Cash", cash, "cr", end, src)
    s.add("net_debt", "Net debt", debt - cash, "cr", end, src)
    s.add("invest", "Investments", b["invest"], "cr", end, src)
    for m, label, unit in (
        ("de", "Debt to equity", "ratio"),
        ("nd_ebitda", "Net debt to EBITDA", "x"),
        ("icov", "Interest cover, last four quarters", "x"),
    ):
        s.add(m, label, c.number(m), unit, end, src, reason="no positive EBITDA, equity or interest to divide by")
    n = shares(y)
    if len(y) >= 4 and pd.notna(n.iloc[-1]) and pd.notna(n.iloc[-4]):
        s.add(
            "dilution",
            "Number of shares, change in three years",
            100 * (n.iloc[-1] / n.iloc[-4] - 1),
            "%+",
            y.index[-1],
            src,
            "restated for splits and bonuses",
        )
    if len(y) >= 6:
        _cash_use(s, y, src)
    t = y.tail(5)
    rows = [
        [fy(d), r["debt"], r["cash"], r["debtor_days"], r["inventory_days"], r["payable_days"], r["ccc"]]
        for d, r in t.iterrows()
    ]
    s.tables.append(
        Table(
            "wc",
            "Debt and working capital",
            ["Year", "Debt", "Cash", "Debtor days", "Inventory days", "Payable days", "Cash cycle"],
            rows,
            ["text", "cr", "cr", "n", "n", "n", "n"],
            y.index[-1] if len(y) else end,
            src,
        )
    )
    _balance_checks(s)
    return s


def _cash_use(s: Section, y: pd.DataFrame, src: str) -> None:
    """Five years added up: what operations earned in cash and where it went."""
    w = y.iloc[-5:]
    if w[["cfo", "capex"]].isna().any().any():
        return
    div = (w["payout"].fillna(0) / 100 * w["np_own"].fillna(w["np"])).clip(lower=0).sum()
    chg = float(y["debt"].fillna(0).iloc[-1] - y["debt"].fillna(0).iloc[-6])
    cfo, capex = float(w["cfo"].sum()), float(-w["capex"].sum())
    end = y.index[-1]
    s.add("cfo5", "Operating cash flow, five years", cfo, "cr", end, src)
    s.add("capex5", "Capital spending, five years", capex, "cr", end, src)
    s.add("div5", "Dividends, five years", float(div), "cr", end, src, "payout ratio times profit")
    s.add("debt5", "Change in debt, five years", chg, "cr", end, src)
    s.add("free5", "Cash left after capital spending, five years", cfo - capex, "cr", end, src)
    s.say(
        "Over five years operations brought in {bs.cfo5}; {bs.capex5} went into fixed assets and "
        "{bs.div5} to shareholders, "
        "and debt changed by {bs.debt5}."
    )


def _balance_checks(s: Section) -> None:
    g = s.get
    nd, icov, net = g("nd_ebitda"), g("icov"), g("net_debt")
    if net is not None and net <= 0:
        s.check("debt", "More cash than debt", "good", "cash {bs.cash} against debt {bs.debt}", 2)
    elif nd is not None:
        status = "bad" if nd >= 3 else "good" if nd <= 1 else "neutral"
        label = {"bad": "Heavily indebted", "good": "Low debt", "neutral": "Moderate debt"}[status]
        s.check("debt", label, status, "net debt is {bs.nd_ebitda} EBITDA", 3 if status == "bad" else 1)
    if icov is not None and (g("debt") or 0) > 0:
        if icov <= 2.5:
            s.check("cover", "Interest takes much of the profit", "bad", "interest is covered {bs.icov}", 3)
        elif icov >= 8:
            s.check("cover", "Interest is easily covered", "good", "covered {bs.icov}", 1)
    if (g("dilution") or 0) >= 10:
        s.check("dilution", "Shareholders have been diluted", "bad", "{bs.dilution} more shares in three years", 2)
    free = g("free5")
    if free is not None and free < 0:
        s.check(
            "free", "Spends more than it earns in cash", "bad", "{bs.free5} after capital spending over five years", 2
        )


# ── lenders ─────────────────────────────────────────────────────────────────────────────────────────────────────
def lender(c: Company) -> Section:
    s, q, y = Section("bank", "Lending"), c.quarters, c.years
    src, end = f"{SRC}, {c.basis}", q.index[-1] if len(q) else None
    s.add("roa", "Return on assets, last year", c.number("roa"), "%", y.index[-1] if len(y) else None, src)
    s.add("roe", "Return on equity, three-year average", c.number("roe_3y"), "%", y.index[-1] if len(y) else None, src)
    s.add("eq_assets", "Equity to assets", c.number("eq_assets"), "%", end, src)
    s.add("deposit_g", "Deposit growth, last year", c.number("deposit_g"), "%+", y.index[-1] if len(y) else None, src,
          reason="takes no deposits or not reported")  # fmt: skip
    for m, label, unit in (
        ("gnpa", "Gross bad loans", "%"),
        ("nnpa", "Net bad loans", "%"),
        ("gnpa_yoy", "Gross bad loans, change in a year", "pp+"),
    ):
        s.add(m, label, c.number(m), unit, end, src, reason="not in the quarterly data")
    g, n = s.get("gnpa"), s.get("nnpa")
    if g and n is not None:
        s.add(
            "cover",
            "Share of bad loans already provided for",
            100 * (1 - n / g),
            "%",
            end,
            src,
            "approximation from the two ratios",
        )
    if len(q) >= 5:
        nii = q["rev"] - q["int"]
        prev = nii.shift(4)
        s.add("nii_yoy", "Income after interest paid, growth on a year ago", last(pct(nii, prev)), "%+", end, src)
        rows = [
            [quarter(d), nii[d], pct(nii, prev)[d], r["oi"], core_profit(q)[d], r["gnpa"], r["nnpa"]]
            for d, r in q.tail(8).iterrows()
        ]
        s.tables.append(
            Table(
                "lending",
                "Lending by quarter",
                [
                    "Quarter",
                    "Income after interest",
                    "Growth on a year ago",
                    "Other income",
                    "Profit",
                    "Gross bad loans",
                    "Net bad loans",
                ],
                rows,
                ["text", "cr", "%+", "cr", "cr", "%", "%"],
                end,
                src,
            )
        )
    if c.basis == "consolidated":
        s.say(
            "These are group accounts, so insurance and other subsidiaries are included and a "
            "cost-to-income ratio would mislead."
        )
    _lender_checks(s)
    return s


def _lender_checks(s: Section) -> None:
    g = s.get
    npa, chg, roa, eq = g("gnpa"), g("gnpa_yoy"), g("roa"), g("eq_assets")
    if npa is not None:
        status = "good" if npa <= 2 else "bad" if npa >= 5 else "neutral"
        label = {"good": "Few bad loans", "bad": "Many bad loans", "neutral": "Average bad loans"}[status]
        s.check("npa", label, status, "gross {bank.gnpa}, net {bank.nnpa}", 3 if status == "bad" else 2)
    if chg is not None and abs(chg) >= 0.5:
        s.check(
            "npa_trend",
            "Bad loans are rising" if chg > 0 else "Bad loans are falling",
            "bad" if chg > 0 else "good",
            "{bank.gnpa_yoy} in a year",
            2,
        )
    if roa is not None:
        status = "good" if roa >= 1.5 else "bad" if roa <= 0.7 else "neutral"
        label = {"good": "High return on assets", "bad": "Low return on assets", "neutral": "Average return on assets"}[
            status
        ]
        s.check("roa", label, status, "{bank.roa}", 2)
    if eq is not None and eq < 6:
        s.check("capital", "Thin equity cushion", "bad", "equity is {bank.eq_assets} of assets", 2)
    s.say("Income after interest paid grew {bank.nii_yoy} on a year ago.")
