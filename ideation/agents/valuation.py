# ruff: noqa: E501
"""What the price implies: multiples against history and peers, the growth or return it assumes, and scenarios.

Discount rates follow the portfolio's own settings (``config/profiles.yaml``: 7% risk-free rate, 5% equity premium).
Everything here is arithmetic on stated assumptions. None of it is a forecast.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ideation.agents import technical as T
from ideation.agents.context import Company, core_profit
from ideation.agents.facts import Section, Table
from ideation.agents.fundamentals import NEUTRAL_TAX, SRC
from ideation.agents.universe import METRICS

RF, ERP = 7.0, 5.0
"""Percent; the same numbers as config/profiles.yaml (a test compares them)."""
DEBT_COST = 8.5
"""Percent before tax: a typical borrowing rate for a mid-sized Indian company."""
YEARS, LATER = 10, 5.0
"""Ten years of the implied growth, then 5% a year for ever (below the risk-free rate, so the sum converges)."""
LENDER_GROWTH = 12.0
"""Percent a year for ten years: roughly the long-run growth of Indian bank credit."""
MULTIPLES = (("pe", "P/E", "pe"), ("pb", "Price to book", "pb"), ("ev_ebitda", "EV/EBITDA", "ev"))


def solve(f: Callable[[float], float], lo: float, hi: float) -> float | None:
    """Root of an increasing function by bisection; None when it lies outside [lo, hi]."""
    a, b = f(lo), f(hi)
    if not (np.isfinite(a) and np.isfinite(b)) or a > 0 or b < 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def cost_of_equity(beta: float | None) -> float:
    """Percent. Beta is pulled a third of the way to 1 because one-year estimates are noisy, then held in 0.6 to 1.6."""
    b = 1.0 if beta is None else 0.67 * beta + 0.33
    return RF + ERP * float(np.clip(b, 0.6, 1.6))


def firm_value(growth: float, roic: float, wacc: float) -> float:
    """Enterprise value per rupee of this year's after-tax operating profit. All arguments in percent.
    Growth g needs g / ROIC of each year's profit to be reinvested; the rest is free cash."""
    g, r, w, late = growth / 100, roic / 100, wacc / 100, LATER / 100
    t = np.arange(1, YEARS + 1)
    profit = (1 + g) ** t
    pv = (profit * (1 - g / r) / (1 + w) ** t).sum()
    end = profit[-1] * (1 + late) * (1 - late / r) / (w - late) / (1 + w) ** YEARS
    return float(pv + end)


def implied_growth(multiple: float, roic: float, wacc: float) -> float | None:
    """Ten-year profit growth (percent a year) at which ``firm_value`` equals the price. Only meaningful when returns
    clearly exceed the cost of capital: otherwise growth destroys value and no growth rate justifies a high price."""
    if roic <= wacc + 1:
        return None
    return solve(lambda g: firm_value(g, roic, wacc) - multiple, -10.0, min(40.0, 0.95 * roic))


def implied_return(price_to_capital: float, wacc: float) -> float:
    """Return on capital (percent) that justifies the price at 5% steady growth: P/IC = (ROIC - g) / (WACC - g)."""
    return LATER + price_to_capital * (wacc - LATER)


def implied_roe(pb: float, coe: float) -> float:
    """Return on equity (percent) a lender must earn to justify its price to book, from the residual income model."""
    g, k, late = LENDER_GROWTH / 100, coe / 100, LATER / 100
    t = np.arange(1, YEARS + 1)
    annuity = ((1 + g) ** (t - 1) / (1 + k) ** t).sum() + (1 + g) ** YEARS / (1 + k) ** YEARS / (k - late)
    return coe + 100 * (pb - 1) / float(annuity)


def one_year_change(pe: pd.Series) -> pd.Series:
    """Ratio of each weekly multiple to the one a year before (within ten days of it). Index: dates."""
    pe = pe.dropna()
    day = pd.DatetimeIndex(pd.to_datetime(pe.index)).as_unit("us")
    old = pd.DataFrame({"at": day + pd.Timedelta(days=364), "old": pe.to_numpy()})
    new = pd.DataFrame({"at": day, "new": pe.to_numpy()})
    m = pd.merge_asof(new, old, on="at", tolerance=pd.Timedelta(days=10), direction="nearest")
    return (m["new"] / m["old"]).set_axis(pe.index).dropna()


def scenarios(pe_now: float, growths: np.ndarray, rerate: np.ndarray, usual: float) -> list[list[float | str]]:
    """Next year's change in value per share: growth in earnings per share and the change in the multiple, each at the
    lower quartile, middle or upper quartile of the company's own record. The multiple starts from today's, because
    an old higher multiple coming back is a hope, not a poor case. Rows: name, growth, multiple, change in value."""
    g = np.quantile(growths, [0.25, 0.5, 0.75])
    k = np.clip(np.quantile(rerate, [0.25, 0.75]), 0.5, 1.6)
    cases = [
        ("Poor year", g[0], pe_now * min(k[0], 1.0)),
        ("Normal year, multiple unchanged", g[1], pe_now),
        ("Good year", g[2], pe_now * max(k[1], 1.0)),
        ("Normal year, back to the usual multiple", g[1], usual),
    ]
    return [[n, float(a), float(m), 100 * ((1 + a / 100) * m / pe_now - 1)] for n, a, m in cases]


SPLIT_OFF = "the accounts still include a business that was separated in the last year"


def valuation(c: Company) -> Section:
    s, a = Section("val", "Valuation"), c.ctx.as_of
    src = f"last close and {SRC}, {c.basis}"
    for m in ("pe", "pb", "ps", "ev_ebitda", "fcf_yield", "div_yield", "peg"):
        spec = METRICS[m]
        if spec.lenders or not c.lender:
            s.add(m, spec.label, c.number(m), spec.unit, a, src, reason=SPLIT_OFF if "demerger" in c.price_events else
                  "no positive figure to divide by")  # fmt: skip
    if "demerger" in c.price_events:
        s.say("A business left the company in the last year, so the price is for a smaller company than the accounts "
              "describe. No multiple is shown until four quarters without it have been reported.")  # fmt: skip
        return s
    _history(c, s)
    if c.lender:
        _priced_in_lender(c, s, src)
    else:
        _priced_in(c, s, src)
    _scenarios(c, s)
    _cycle(c, s, src)
    _checks(s, c.lender)
    return s


def own_history(c: Company) -> pd.DataFrame:
    """Weekly multiples on the basis of the accounts used, else on the other one. Index: dates."""
    h = c.rows("valuation")
    if h.empty:
        return pd.DataFrame(columns=["pe", "pb", "ev"])
    want = "C" if c.basis == "consolidated" else "S"
    mine = h[h["basis"] == want]
    return (mine if len(mine) else h).set_index("obs_date")[["pe", "pb", "ev"]]


MIN_WEEKS = 150
MIN_YEARS = 3
"""a shorter record says nothing about what is usual; rows can be daily, so their number alone does not settle it"""


def long_enough(past: pd.Series) -> bool:
    return len(past) >= MIN_WEEKS and (pd.Timestamp(past.index[-1]) - pd.Timestamp(past.index[0])).days >= 365 * MIN_YEARS


def _history(c: Company, s: Section) -> None:
    h = own_history(c)
    src = "weekly multiples from screener.in, five years"
    rows = []
    for m, label, col in MULTIPLES:
        if c.lender and not METRICS[m].lenders:
            continue
        now, st, past = c.number(m), c.standing(m), h[col].dropna().astype(float)
        med = hist = None
        if long_enough(past):
            med, hist, seen = float(past.median()), 100 * float((past < past.iloc[-1]).mean()), past.index[-1]
            s.add(f"{m}_median", f"{label}, own five-year median", med, "x", seen, src)
            s.add(f"{m}_hist", f"{label}, position in its own five years (0 cheapest)", hist, "score", seen, src)
        if st:
            group = f"the {len(c.group[2])} companies in {c.group[1]}"
            s.add(f"{m}_peers", f"{label}, median of {c.group[1]}", st["median"], "x", None, group)
            s.add(f"{m}_rank", f"{label}, cheaper than this share of its group", st["rank"], "%", None, group)
        rows.append([label, now, med, hist, st["median"] if st else None, st["rank"] if st else None])
    cols = ["Multiple", "Now", "Own 5-year median", "Position in own history (0 cheapest)", "Group median",
            "Cheaper than this share of the group"]  # fmt: skip
    s.tables.append(Table("multiples", "Multiples", cols, rows, ["text", "x", "x", "score", "x", "%"], c.ctx.as_of, SRC,
                          f"group: {c.group[1]}, {len(c.group[2])} companies"))  # fmt: skip


def capital(c: Company) -> dict[str, float] | None:
    """Enterprise value, after-tax operating profit and invested capital, all from the latest figures."""
    q, mcap = c.quarters, c.number("mcap")
    b = c.interim if c.interim is not None else (c.years.iloc[-1] if len(c.years) else None)
    if b is None or mcap is None or c.number("ebitda_ttm") is None or q["dep"].tail(4).isna().any():
        return None
    z = lambda k: 0.0 if pd.isna(b[k]) else float(b[k])  # noqa: E731
    nopat = (c.number("ebitda_ttm") - float(q["dep"].tail(4).sum())) * (1 - NEUTRAL_TAX)
    idle = z("cash") + z("invest")  # their income is not in operating profit, so they leave both sides at book value
    invested = b["eqcap"] + b["reserves"] + z("nci") + z("debt") - idle
    ev = mcap + z("debt") + z("nci") - idle
    if not (nopat > 0 and invested > 0 and ev > 0):
        return None
    beta = T.beta(c.px("tr"), c.ctx.bench)
    coe, share = cost_of_equity(beta), z("debt") / (z("debt") + mcap)
    wacc = (1 - share) * coe + share * DEBT_COST * (1 - NEUTRAL_TAX)
    return {
        "ev": ev,
        "nopat": nopat,
        "invested": float(invested),
        "roic": 100 * nopat / float(invested),
        "coe": coe,
        "wacc": wacc,
    }


def _priced_in(c: Company, s: Section, src: str) -> None:
    k = capital(c)
    if k is None:
        s.add(
            "implied", "Growth the price assumes", None, reason="no positive operating profit or capital to work from"
        )
        return
    a = c.ctx.as_of
    s.add(
        "wacc", "Discount rate used", k["wacc"], "%", a, "7% risk-free rate, 5% equity premium, beta pulled towards 1"
    )
    s.add("roic", "Return on invested capital, after tax", k["roic"], "%", a, src)
    later = (
        "5% growth after year ten; growth is paid for at today's return on capital; cash and investments left out "
        "at book value"
    )
    g = implied_growth(k["ev"] / k["nopat"], min(k["roic"], 60.0), k["wacc"])
    if g is not None:
        s.add("implied", "Profit growth a year for ten years that the price assumes", g, "%+", a, src, later)
        for d, key in ((-1, "low"), (1, "high")):
            s.add(
                f"implied_{key}",
                f"The same with a discount rate one point {'lower' if d < 0 else 'higher'}",
                implied_growth(k["ev"] / k["nopat"], min(k["roic"], 60.0), k["wacc"] + d),
                "%+",
                a,
                src,
                later,
            )
        s.say(
            "At a discount rate of {val.wacc}, the price assumes profit growth of {val.implied} a year for ten years "
            "({val.implied_low} to {val.implied_high} if the rate is a point lower or higher)."
        )
    else:
        r = implied_return(k["ev"] / k["invested"], k["wacc"])
        s.add("implied_roic", "Return on capital the price assumes", r, "%", a, src, "at 5% steady growth")
        s.say(
            "Returns on capital ({val.roic} after tax) are not above the {val.wacc} discount rate by "
            "enough for growth to add "
            "value. To justify the price at modest growth the return would have to be {val.implied_roic}."
        )


def _priced_in_lender(c: Company, s: Section, src: str) -> None:
    pb = c.number("pb")
    if pb is None:
        s.add("implied_roe", "Return on equity the price assumes", None, reason="no positive book value")
        return
    coe = cost_of_equity(T.beta(c.px("tr"), c.ctx.bench))
    a = c.ctx.as_of
    s.add("coe", "Discount rate used", coe, "%", a, "7% risk-free rate, 5% equity premium, beta pulled towards 1")
    s.add(
        "implied_roe",
        "Return on equity the price assumes",
        implied_roe(pb, coe),
        "%",
        a,
        src,
        "12% growth in book value for ten years, 5% afterwards",
    )
    s.add("roe_now", "Return on equity, three-year average", c.number("roe_3y") or c.number("roe"), "%", a, src)
    s.say(
        "At a discount rate of {val.coe}, the price assumes a return on equity of {val.implied_roe}; it "
        "earned {val.roe_now} "
        "on average over three years."
    )


def _scenarios(c: Company, s: Section) -> None:
    y, pe, past = c.years, c.number("pe"), own_history(c)["pe"].astype(float)
    eps = y["eps"].where(y["eps"].abs() >= 1)
    g = (100 * (eps / eps.shift().where(eps.shift() > 0) - 1)).dropna().tail(10).to_numpy()
    turn = one_year_change(past)
    if pe is None or len(turn) < MIN_WEEKS or len(g) < 6:
        why = "needs a profit now, six years of earnings growth and four years of P/E history"
        s.add("up", "Scenarios for the next year", None, reason=why)
        return
    if np.quantile(g, 0.25) < -40 or np.quantile(g, 0.75) > 60:
        s.add(
            "up",
            "Scenarios for the next year",
            None,
            reason="earnings swing too widely for this arithmetic to mean anything",
        )
        return
    rows = scenarios(pe, g, turn.to_numpy(), float(past.median()))
    a, own = c.ctx.as_of, "own quartiles: yearly growth in earnings per share, one-year changes in P/E"
    cols = ["Case", "Growth in earnings per share", "P/E", "Change in value"]
    s.tables.append(
        Table(
            "cases",
            "Arithmetic for the next twelve months",
            cols,
            rows,
            ["text", "%+", "x", "%+"],
            a,
            own,
            "arithmetic on its own past, not a forecast; dividends left out",
        )
    )
    for key, i in (("down", 0), ("mid", 1), ("up", 2), ("usual", 3)):
        s.add(key, f"{rows[i][0]}: change in value", rows[i][3], "%+", a, own)
    s.say("On its own record, a poor year from here means {val.down} and a good year {val.up}.")


def _checks(s: Section, lender: bool) -> None:
    g = s.get
    hist = g("pb_hist") if lender else g("pe_hist")
    key = "pb" if lender else "pe"
    if hist is not None and (hist <= 25 or hist >= 80):
        cheap = hist <= 25
        s.check(
            "history",
            "Cheap against its own history" if cheap else "Expensive against its own history",
            "good" if cheap else "bad",
            f"at {{val.{key}}} it sits at {{val.{key}_hist}} on a 0 to 100 scale of its last five "
            f"years, whose median is {{val.{key}_median}}",
            2,
        )
    fcf = g("fcf_yield")
    if fcf is not None and fcf >= 5:
        s.check("fcf", "High free cash flow for the price", "good", "{val.fcf_yield} of market value a year", 2)
    elif fcf is not None and fcf < 0:
        s.check(
            "fcf", "No free cash flow", "bad", "{val.fcf_yield} of market value a year on average over three years", 1
        )


PEAK, SLUMP = 1.8, 0.6


def _cycle(c: Company, s: Section, src: str) -> None:
    """Warn when a cyclical company earns far more than usual: its P/E looks low exactly then."""
    past = core_profit(c.years).dropna().tail(5) if len(c.years) else pd.Series(dtype=float)
    now, mcap = c.number("np_ttm"), c.number("mcap")
    if len(past) < 5 or not now or not mcap or past.mean() <= 0:
        return
    fell = bool((past.to_numpy()[1:] < SLUMP * past.to_numpy()[:-1]).any())
    if fell and now >= PEAK * past.mean():
        s.add("peak", "Profit of the last four quarters against its five-year average", now / past.mean(), "x", c.ctx.as_of, src)
        s.add("pe_avg", "P/E on the average profit of five years", mcap / past.mean(), "x", c.ctx.as_of, src)
        s.check("cycle", "Profit may be at a peak", "bad", "{val.peak} its five-year average in a business whose profit has "
                "slumped before; on average profit the P/E is {val.pe_avg}", 2)  # fmt: skip


def judge_implied(s: Section, delivered: float | None, roic_3y: float | None = None) -> None:
    """Compare what the price assumes with what the company has delivered (five-year growth per share, or returns)."""
    g = s.get
    if g("implied") is not None and delivered is not None:
        s.add("delivered", "Growth in earnings per share a year, 5 years", delivered, "%+", None, SRC)
        gap = g("implied") - delivered
        if gap >= 5:
            s.check(
                "implied",
                "The price assumes faster growth than it has delivered",
                "bad",
                "{val.implied} a year assumed, {val.delivered} delivered over five years",
                3,
            )
        elif gap <= -3:
            s.check(
                "implied",
                "The price assumes slower growth than it has delivered",
                "good",
                "{val.implied} a year assumed, {val.delivered} delivered over five years",
                3,
            )
    elif g("implied_roic") is not None and g("roic") is not None:
        if g("implied_roic") >= 1.5 * g("roic"):
            s.check(
                "implied",
                "The price assumes much better returns on capital",
                "bad",
                "{val.implied_roic} assumed, {val.roic} earned",
                2,
            )
        elif g("implied_roic") <= g("roic"):
            s.check(
                "implied",
                "The price assumes no improvement in returns",
                "good",
                "{val.implied_roic} assumed, {val.roic} earned",
                2,
            )
    elif g("implied_roe") is not None and g("roe_now") is not None:
        gap = g("implied_roe") - g("roe_now")
        if abs(gap) >= 2:
            s.check("implied", "The price assumes a higher return on equity than it has earned" if gap > 0 else
                    "The price assumes a lower return on equity than it has earned", "bad" if gap > 0 else "good",
                    "{val.implied_roe} assumed, {val.roe_now} earned", 2 if gap < 5 else 3)  # fmt: skip
