"""One row of comparable measures per company, for every company: the base of peer tables, sector medians and breadth.

All market values use the same close (the anchor's), whatever day each company's page was last read. Ratios that have
no meaning are absent, never zero or negative: P/E of a loss, growth from a loss, EV/EBITDA of a lender.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from ideation.agents.lines import BALANCE, LINES
from ideation.agents.prices import Prices

YEARS, QUARTERS = 11, 13
SESSIONS = {"5d": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252}


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    better: int
    """1 higher is better, -1 lower is better, 0 no direction."""
    group: str
    lenders: bool = True


M = Metric
METRICS: dict[str, Metric] = {
    "mcap": M("Market value", "cr", 0, "size"),
    "adv20": M("Average daily traded value, 20 days", "cr", 0, "size"),
    "pe": M("P/E, last four quarters, one-offs excluded", "x", -1, "valuation"),
    "pb": M("Price to book", "x", -1, "valuation"),
    "ps": M("Price to sales", "x", -1, "valuation"),
    "ev_ebitda": M("EV/EBITDA, last four quarters", "x", -1, "valuation", False),
    "fcf_yield": M("Free cash flow yield, three-year average", "%", 1, "valuation", False),
    "div_yield": M("Dividend yield", "%", 1, "valuation"),
    "peg": M("P/E to three-year growth in earnings per share", "x", -1, "valuation"),
    "rev_yoy": M("Revenue growth, latest quarter", "%+", 1, "growth"),
    "ebitda_yoy": M("EBITDA growth, latest quarter", "%+", 1, "growth", False),
    "np_yoy": M("Profit growth, latest quarter", "%+", 1, "growth"),
    "rev_ttm_g": M("Revenue growth, last four quarters", "%+", 1, "growth"),
    "np_ttm_g": M("Profit growth, last four quarters", "%+", 1, "growth"),
    "rev_cagr3": M("Revenue growth a year, 3 years", "%+", 1, "growth"),
    "rev_cagr5": M("Revenue growth a year, 5 years", "%+", 1, "growth"),
    "np_cagr3": M("Profit growth a year, 3 years", "%+", 1, "growth"),
    "np_cagr5": M("Profit growth a year, 5 years", "%+", 1, "growth"),
    "eps_cagr3": M("Growth in earnings per share a year, 3 years", "%+", 1, "growth"),
    "eps_cagr5": M("Growth in earnings per share a year, 5 years", "%+", 1, "growth"),
    "opm_q": M("Operating margin, latest quarter", "%", 1, "profitability", False),
    "opm_q_bp": M("Operating margin change on a year ago", "bp+", 1, "profitability", False),
    "opm_ttm": M("Operating margin, last four quarters", "%", 1, "profitability", False),
    "opm_5y": M("Operating margin, five-year average", "%", 0, "profitability", False),
    "npm_ttm": M("Net margin, last four quarters", "%", 1, "profitability"),
    "roe": M("Return on equity, last year", "%", 1, "profitability"),
    "roe_3y": M("Return on equity, three-year average", "%", 1, "profitability"),
    "roce": M("Return on capital employed, last year", "%", 1, "profitability", False),
    "roce_3y": M("Return on capital employed, three-year average", "%", 1, "profitability", False),
    "roa": M("Return on assets, last year", "%", 1, "profitability"),
    "cfo_np_3y": M("Operating cash flow to profit, three years", "ratio", 1, "cash", False),
    "cfo_ebitda_3y": M("Operating cash flow to EBITDA, three years", "ratio", 1, "cash", False),
    "fcf_np_3y": M("Free cash flow to profit, three years", "ratio", 1, "cash", False),
    "accruals": M("Accruals to assets, last year", "%+", -1, "cash", False),
    "oi_pbt": M("Other income share of pre-tax profit", "%", -1, "cash", False),
    "de": M("Debt to equity", "ratio", -1, "balance", False),
    "nd_ebitda": M("Net debt to EBITDA", "x", -1, "balance", False),
    "icov": M("Interest cover", "x", 1, "balance", False),
    "cash_mcap": M("Cash as a share of market value", "%", 1, "balance", False),
    "ccc": M("Cash conversion cycle", "days", -1, "balance", False),
    "debtor_days": M("Debtor days", "days", -1, "balance", False),
    "debtor_chg": M("Debtor days, change on the year before", "n+", -1, "balance", False),
    "capex_sales": M("Capital spending to sales, last year", "%", 0, "balance", False),
    "gnpa": M("Gross bad loans", "%", -1, "lender"),
    "nnpa": M("Net bad loans", "%", -1, "lender"),
    "gnpa_yoy": M("Gross bad loans, change on a year ago", "pp+", -1, "lender"),
    "deposit_g": M("Deposit growth, last year", "%+", 1, "lender"),
    "eq_assets": M("Equity to assets", "%", 1, "lender"),
    "prom": M("Promoter holding", "%", 0, "ownership"),
    "prom_qoq": M("Promoter holding, change in the quarter", "pp+", 1, "ownership"),
    "prom_yoy": M("Promoter holding, change in a year", "pp+", 1, "ownership"),
    "fii": M("Foreign institutions' holding", "%", 0, "ownership"),
    "fii_qoq": M("Foreign institutions, change in the quarter", "pp+", 1, "ownership"),
    "fii_yoy": M("Foreign institutions, change in a year", "pp+", 1, "ownership"),
    "dii": M("Domestic institutions' holding", "%", 0, "ownership"),
    "dii_qoq": M("Domestic institutions, change in the quarter", "pp+", 1, "ownership"),
    "dii_yoy": M("Domestic institutions, change in a year", "pp+", 1, "ownership"),
    "ret_5d": M("Return, 1 week", "%+", 1, "price"),
    "ret_1m": M("Return, 1 month", "%+", 1, "price"),
    "ret_3m": M("Return, 3 months", "%+", 1, "price"),
    "ret_6m": M("Return, 6 months", "%+", 1, "price"),
    "ret_12m": M("Return, 12 months", "%+", 1, "price"),
    "dist_high": M("Distance from the 52-week high", "%+", 1, "price"),
    "sma50_gap": M("Distance from the 50-day average", "%+", 0, "price"),
    "sma200_gap": M("Distance from the 200-day average", "%+", 1, "price"),
    "vol_1y": M("Volatility, 1 year", "%", -1, "price"),
}


def _months(d: np.ndarray) -> np.ndarray:
    m = d.astype("datetime64[M]").astype("float64")
    return np.where(np.isnat(d), np.nan, m)


class Cube:
    """values[alias][company, k]; k = 0 is the latest period that has a profit figure."""

    def __init__(self, rows: pd.DataFrame, kind: str, ids: np.ndarray, depth: int, step: int) -> None:
        r = rows[rows["kind"] == kind]
        pos = {int(c): i for i, c in enumerate(ids)}
        base = r.loc[r["alias"] == "np", ["company_id", "period_end"]].drop_duplicates()
        base = base.sort_values(["company_id", "period_end"], ascending=[True, False], kind="stable")
        base["k"] = base.groupby("company_id").cumcount()
        base = base[base["k"] < depth]
        self.ends = np.full((len(ids), depth), np.datetime64("NaT", "D"))
        ci = base["company_id"].map(pos).to_numpy()
        self.ends[ci, base["k"].to_numpy()] = np.asarray(base["period_end"].tolist(), dtype="datetime64[D]")
        m = _months(self.ends)
        self.ok = np.zeros((len(ids), depth), dtype=bool)
        """ok[c, k]: the periods 0..k are consecutive."""
        self.ok[:, 0] = np.isfinite(m[:, 0])
        for k in range(1, depth):
            self.ok[:, k] = self.ok[:, k - 1] & (m[:, k - 1] - m[:, k] == step)
        j = r.merge(base, on=["company_id", "period_end"], how="inner")
        aliases = list(LINES[kind])
        cube = np.full((len(aliases), len(ids), depth), np.nan)
        ai = j["alias"].map({a: i for i, a in enumerate(aliases)}).to_numpy()
        cube[ai, j["company_id"].map(pos).to_numpy(), j["k"].to_numpy()] = j["value"].to_numpy(dtype=float)
        self.v = {a: cube[i] for i, a in enumerate(aliases)}

    def __getitem__(self, alias: str) -> np.ndarray:
        return self.v[alias]

    def at(self, alias: str, k: int) -> np.ndarray:
        """Value k periods back, absent when a period in between is missing."""
        return np.where(self.ok[:, k], self.v[alias][:, k], np.nan)

    def total(self, alias: str, start: int, n: int) -> np.ndarray:
        x = self.v[alias][:, start : start + n].sum(axis=1)
        return np.where(self.ok[:, start + n - 1], x, np.nan)

    def mean(self, alias: str, n: int, need: int) -> np.ndarray:
        x = np.where(self.ok[:, :n], self.v[alias][:, :n], np.nan)
        cnt = np.isfinite(x).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt >= need, np.nansum(x, axis=1) / np.maximum(cnt, 1), np.nan)


def ratio(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """a / b where b > 0, else absent."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, scale * a / b, np.nan)


def growth(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    return ratio(new - old, old, 100.0)


def cagr(new: np.ndarray, old: np.ndarray, years: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((old > 0) & (new > 0), (np.power(new / old, 1.0 / years) - 1) * 100, np.nan)


def latest_balance(rows: pd.DataFrame, ids: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
    """Newest balance sheet per company, interim ones included. Returns (lines, date)."""
    r = rows[(rows["kind"] == "A") & rows["alias"].isin(BALANCE)]
    last = r.loc[r["alias"] == "eqcap"].groupby("company_id")["period_end"].max()
    r = r[r["period_end"] == r["company_id"].map(last)]
    return r.pivot(index="company_id", columns="alias", values="value").reindex(
        index=ids, columns=list(BALANCE)
    ), last.reindex(ids)


DEMERGER_HIDES = ("pe", "pb", "ps", "ev_ebitda", "fcf_yield", "div_yield")
ODD_HIDES = ("ret_1m", "ret_3m", "ret_6m", "ret_12m", "dist_high", "vol_1y")
"""Measures that would mislead: left out of tables, screens and group medians, and named as gaps on the page."""


def market_value(snap: pd.DataFrame, prices: Prices, ids: np.ndarray) -> pd.Series:
    """Market value at the anchor's close: the page's market value moved by the price change since the page was read."""
    s = snap.drop_duplicates("company_id").set_index("company_id")
    out = {}
    sess = prices.sessions
    for cid in ids:
        if cid not in s.index or not prices.has(cid):
            continue
        row = s.loc[cid]
        px = prices.of(cid, "px")
        if not len(px) or not np.isfinite(row["market_cap_cr"]):
            continue
        day = np.datetime64(row["as_of"], "D")
        if day <= sess[-1]:
            then = px[px.index <= day]
            base = then.iloc[-1] if len(then) else np.nan
        else:  # read after the anchor: use the price printed on the page
            base = row["price"]
        if np.isfinite(base) and base > 0:
            left = prices.event(cid, "demerger", least=0)  # the company is smaller once a business has left it
            gone = float(left["factor"]) if left is not None and np.datetime64(left["day"], "D") > day else 1.0
            out[cid] = float(row["market_cap_cr"]) * float(px.iloc[-1]) / float(base) * gone
    return pd.Series(out, dtype=float).reindex(ids)


def holdings(own: pd.DataFrame, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Latest quarter, change on the quarter before and on a year before, for promoters, FIIs and DIIs."""
    out: dict[str, np.ndarray] = {}
    who = np.arange(len(ids))
    for cat, name in (("promoters", "prom"), ("fii", "fii"), ("dii", "dii")):
        g = own[own["category"] == cat]
        w = g.pivot(index="company_id", columns="period_end", values="value").reindex(ids)
        arr = w.to_numpy(dtype=float)
        if not arr.size:
            out |= {k: np.full(len(ids), np.nan) for k in (name, f"{name}_qoq", f"{name}_yoy")}
            continue
        month = [c.year * 12 + c.month for c in w.columns]
        col = {m: i for i, m in enumerate(month)}
        seen = np.isfinite(arr)
        last = np.where(seen.any(axis=1), arr.shape[1] - 1 - seen[:, ::-1].argmax(axis=1), -1)
        value = {}
        for back in (0, 3, 12):
            j = np.array([col.get(month[i] - back, -1) if i >= 0 else -1 for i in last])
            value[back] = np.where(j >= 0, arr[who, j], np.nan)
        out[name], out[f"{name}_qoq"], out[f"{name}_yoy"] = value[0], value[0] - value[3], value[0] - value[12]
    return out


def _mean_last(px: np.ndarray, n: int) -> np.ndarray:
    enough = np.isfinite(px[-n:]).sum(axis=0) >= 0.8 * n
    return np.where(enough, pd.DataFrame(px[-n:]).mean().to_numpy(), np.nan)


def price_metrics(p: Prices, ids: np.ndarray) -> dict[str, np.ndarray]:
    col = np.array([p._col.get(int(c), -1) for c in ids])

    def pick(a: np.ndarray) -> np.ndarray:
        return np.where(col[None, :] >= 0, np.asarray(a, dtype=float)[:, np.maximum(col, 0)], np.nan)

    px = pd.DataFrame(pick(p.px[-253:])).ffill(limit=5).to_numpy()
    tr = pd.DataFrame(pick(p.tr[-253:])).ffill(limit=5).to_numpy()
    out = {f"ret_{k}": (tr[-1] / tr[-1 - n] - 1) * 100 for k, n in SESSIONS.items() if len(tr) > n}
    n_ok = np.isfinite(px).sum(axis=0)
    with np.errstate(invalid="ignore"):
        out["dist_high"] = np.where(n_ok > 200, (px[-1] / pd.DataFrame(px).max().to_numpy() - 1) * 100, np.nan)
        out["sma50_gap"] = (px[-1] / _mean_last(px, 50) - 1) * 100
        out["sma200_gap"] = (px[-1] / _mean_last(px, 200) - 1) * 100
        r = np.diff(np.log(tr), axis=0)
        vol = pd.DataFrame(r).std().to_numpy() * np.sqrt(252) * 100
        out["vol_1y"] = np.where(np.isfinite(r).sum(axis=0) > 200, vol, np.nan)
    out["adv20"] = np.where(col >= 0, np.nan_to_num(pick(p.value_cr[-20:])).mean(axis=0), np.nan)
    out["close"] = pd.DataFrame(pick(p.close_raw[-21:])).ffill().to_numpy()[-1]
    return out


def build_table(
    info: pd.DataFrame, rows: pd.DataFrame, prices: Prices, snap: pd.DataFrame, own: pd.DataFrame
) -> pd.DataFrame:
    """``info``: company_id, symbol, name, sector, industry_group, industry, sub_industry (labels already repaired)."""
    ids = info["company_id"].to_numpy(dtype=int)
    a, q = Cube(rows, "A", ids, YEARS, 12), Cube(rows, "Q", ids, QUARTERS, 3)
    bal, bal_end = latest_balance(rows, ids)
    b = {c: bal[c].to_numpy(dtype=float) for c in bal.columns}
    lender = np.isfinite(a["fin_profit"][:, 0]) | np.isfinite(q["fin_profit"][:, 0])
    for c in (a, q):  # profit for the company's own shareholders; ``core`` also leaves out one-off items
        c.v["own"] = np.where(np.isfinite(c["np_own"]), c["np_own"], c["np"])
        c.v["core"] = np.where(np.isfinite(c["np_pe"]), c["np_pe"], c["own"])
    eq = a["eqcap"] + a["reserves"]
    a.v["eq"] = eq
    a.v["roe"] = np.full_like(eq, np.nan)
    a.v["roe"][:, :-1] = ratio(a["own"][:, :-1], (eq[:, :-1] + eq[:, 1:]) / 2, 100)
    a.v["opm"] = ratio(a["ebitda"], a["rev"], 100)
    q.v["opm"] = ratio(q["ebitda"], q["rev"], 100)
    zero = np.nan_to_num

    def eps(k: int) -> np.ndarray:
        """Earnings per share k years back; absent below Rs 1, where rounding swamps growth rates."""
        x = a.at("eps", k)
        return np.where(np.abs(x) >= 1, x, np.nan)

    ttm = {x: q.total(x, 0, 4) for x in ("rev", "ebitda", "np", "own", "core", "pbt", "int")}
    prev = {x: q.total(x, 4, 4) for x in ("rev", "core")}
    mcap = market_value(snap, prices, ids).to_numpy()
    net_worth = b["eqcap"] + b["reserves"]
    sn = snap.drop_duplicates("company_id").set_index("company_id").reindex(ids)
    np3, eb3 = a.total("np", 0, 3), a.total("ebitda", 0, 3)
    assets = (a["ta"][:, 0] + a["ta"][:, 1]) / 2
    t: dict[str, Any] = {
        "mcap": mcap,
        "pe": ratio(mcap, ttm["core"]),
        "pb": ratio(mcap, net_worth),
        "ps": ratio(mcap, ttm["rev"]),
        "ev_ebitda": ratio(mcap + zero(b["debt"]) + zero(b["nci"]) - zero(b["cash"]), ttm["ebitda"]),
        "fcf_yield": ratio(a.mean("fcf", 3, 2), mcap, 100),
        "div_yield": sn["dividend_yield_pct"].to_numpy(dtype=float)
        * ratio(sn["market_cap_cr"].to_numpy(dtype=float), mcap),
        "rev_yoy": growth(q.at("rev", 0), q.at("rev", 4)),
        "ebitda_yoy": growth(q.at("ebitda", 0), q.at("ebitda", 4)),
        "np_yoy": growth(q.at("core", 0), q.at("core", 4)),
        "rev_ttm_g": growth(ttm["rev"], prev["rev"]),
        "np_ttm_g": growth(ttm["core"], prev["core"]),
        "opm_q": q.at("opm", 0),
        "opm_q_bp": (q.at("opm", 0) - q.at("opm", 4)) * 100,
        "opm_ttm": ratio(ttm["ebitda"], ttm["rev"], 100),
        "opm_5y": a.mean("opm", 5, 4),
        "npm_ttm": ratio(ttm["np"], ttm["rev"], 100),
        "roe": np.where(a.ok[:, 1], a["roe"][:, 0], np.nan),
        "roe_3y": np.where(a.ok[:, 3], a.mean("roe", 3, 3), np.nan),
        "roce": a.at("roce", 0),
        "roce_3y": a.mean("roce", 3, 3),
        "roa": np.where(a.ok[:, 1], ratio(a["np"][:, 0], assets, 100), np.nan),
        "cfo_np_3y": ratio(a.total("cfo", 0, 3), np3),
        "cfo_ebitda_3y": ratio(a.total("cfo", 0, 3), eb3),
        "fcf_np_3y": ratio(a.total("fcf", 0, 3), np3),
        "accruals": np.where(
            a.ok[:, 1], ratio(a["np"][:, 0] - a["cfo"][:, 0], (a["ta"][:, 0] + a["ta"][:, 1]) / 2, 100), np.nan
        ),
        "oi_pbt": ratio(a.at("oi", 0) - zero(a.at("exc", 0)), a.at("pbt", 0), 100),
        "de": ratio(np.where(np.isfinite(net_worth), zero(b["debt"]), np.nan), net_worth),
        "nd_ebitda": ratio(zero(b["debt"]) - zero(b["cash"]), ttm["ebitda"]),
        "icov": ratio(ttm["pbt"] + ttm["int"], ttm["int"]),
        "cash_mcap": ratio(b["cash"], mcap, 100),
        "ccc": a.at("ccc", 0),
        "debtor_days": a.at("debtor_days", 0),
        "debtor_chg": a.at("debtor_days", 0) - a.at("debtor_days", 1),
        "capex_sales": ratio(np.abs(a.at("capex", 0)), a.at("rev", 0), 100),
        "gnpa": q.at("gnpa", 0),
        "nnpa": q.at("nnpa", 0),
        "gnpa_yoy": q.at("gnpa", 0) - q.at("gnpa", 4),
        "deposit_g": growth(a.at("deposits", 0), a.at("deposits", 1)),
        "eq_assets": np.where(lender, ratio(net_worth, b["ta"], 100), np.nan),
        **{f"rev_cagr{n}": cagr(a.at("rev", 0), a.at("rev", n), n) for n in (3, 5)},
        **{f"np_cagr{n}": cagr(a.at("core", 0), a.at("core", n), n) for n in (3, 5)},
        **{f"eps_cagr{n}": cagr(eps(0), eps(n), n) for n in (3, 5)},
        **holdings(own, ids),
        **price_metrics(prices, ids),
    }
    split_off = [prices.event(i, "demerger", prices.anchor - timedelta(days=365)) for i in ids]
    odd = [prices.event(i, "odd") for i in ids]
    for k in DEMERGER_HIDES:  # four quarters of accounts still contain the business that left
        t[k] = np.where([x is not None for x in split_off], np.nan, t[k])
    for k in ODD_HIDES:
        t[k] = np.where([x is not None for x in odd], np.nan, t[k])
    t["peg"] = np.where(t["eps_cagr3"] > 0, ratio(t["pe"], t["eps_cagr3"]), np.nan)
    df = pd.DataFrame({k: t[k] for k in METRICS})
    for k, m in METRICS.items():
        if not m.lenders:
            df.loc[lender, k] = np.nan
    extra = {
        "close": t["close"], "lender": lender,
        "fy_end": a.ends[:, 0], "q_end": q.ends[:, 0], "balance_end": bal_end.to_numpy(),
        "np_ttm": ttm["core"], "np_ttm_reported": ttm["own"], "rev_ttm": ttm["rev"],
        "ebitda_ttm": np.where(lender, np.nan, ttm["ebitda"]),
        "np_q": q.at("core", 0), "np_q4": q.at("core", 4), "net_worth": net_worth,
        "page_pe": sn["pe"].to_numpy(dtype=float),
        "page_mcap": sn["market_cap_cr"].to_numpy(dtype=float), "page_date": sn["as_of"].to_numpy(),
        "demerged": [None if x is None else x["day"] for x in split_off],
        "odd_day": [None if x is None else x["day"] for x in odd],
        "odd_move": [np.nan if x is None else (x["factor"] - 1) * 100 for x in odd],
        "years": a.ok.sum(axis=1), "quarters": q.ok.sum(axis=1),
    }  # fmt: skip
    return pd.concat([info.reset_index(drop=True), pd.DataFrame(extra), df], axis=1).set_index("company_id")


# ── comparison ──────────────────────────────────────────────────────────────────────────────────────────────────
LEVELS = (("sub_industry", 6), ("industry", 6), ("industry_group", 6))


FLOORS = {"mcap": 500.0, "adv20": 2.0, "close": 20.0}
"""Market value (Rs crore), traded value a day (Rs crore) and price: the floors of ideas.select.IdeasConfig."""


def tradable(table: pd.DataFrame) -> pd.Series:
    """Companies above the liquidity floors; medians over tiny, untraded names would mislead."""
    return (table["mcap"] >= FLOORS["mcap"]) & (table["adv20"] >= FLOORS["adv20"]) & (table["close"] >= FLOORS["close"])


def compare_group(table: pd.DataFrame, company_id: int) -> tuple[str, str, pd.Index]:
    """The narrowest class with enough tradable companies: (level, name, company ids, the company's own included)."""
    row = table.loc[company_id]
    table = table[tradable(table) | (table.index == company_id)]
    for level, need in LEVELS:
        if pd.notna(row[level]):
            ids = table.index[table[level] == row[level]]
            if len(ids) >= need:
                return level, str(row[level]), ids
    return "market", "all companies", table.index


def standing(table: pd.DataFrame, company_id: int, metric: str, ids: pd.Index) -> dict[str, float] | None:
    """Median of the group and the company's rank in it, 100 = best (highest when the metric has no direction)."""
    v = table.loc[ids, metric].dropna()
    x = table.at[company_id, metric]
    if pd.isna(x) or len(v) < 5:
        return None
    better = METRICS[metric].better or 1
    worse = (v * better < x * better).sum() + 0.5 * ((v == x).sum() - 1)
    return {"median": float(v.median()), "rank": float(100 * worse / (len(v) - 1)), "n": len(v)}


def as_dates(table: pd.DataFrame) -> pd.DataFrame:
    for c in ("fy_end", "q_end", "balance_end", "page_date"):
        table[c] = pd.Series([None if pd.isna(x) else pd.Timestamp(x).date() for x in table[c]], table.index, object)
    return table
