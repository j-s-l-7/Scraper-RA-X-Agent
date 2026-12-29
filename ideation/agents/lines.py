"""Canonical names for statement lines, shared by every agent.

Screener names the same line differently for lenders ("Revenue", "Borrowing", "Financing Profit") and other companies
("Sales", "Borrowings", "Operating Profit"). ``A`` lists annual lines, ``Q`` quarterly ones, as
``alias -> [(section, parent, name), ...]``; the first that exists wins.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

PL, QT, BS, CF, RA = "profit-loss", "quarters", "balance-sheet", "cash-flow", "ratios"
Spec = dict[str, list[tuple[str, str | None, str]]]


def _income(sec: str) -> Spec:
    return {
        "rev": [(sec, None, "Sales"), (sec, None, "Revenue")],
        "exp": [(sec, None, "Expenses")],
        "ebitda": [(sec, None, "Operating Profit")],
        "fin_profit": [(sec, None, "Financing Profit")],
        "oi": [(sec, None, "Other Income")],
        "exc": [(sec, "Other Income", "Exceptional items")],
        "int": [(sec, None, "Interest")],
        "dep": [(sec, None, "Depreciation")],
        "pbt": [(sec, None, "Profit before tax")],
        "tax_pct": [(sec, None, "Tax %")],
        "np": [(sec, None, "Net Profit")],
        "np_own": [(sec, "Net Profit", "Profit for EPS")],
        "np_pe": [(sec, "Net Profit", "Profit for PE")],
        "eps": [(sec, None, "EPS in Rs")],
        "mat_pct": [(sec, "Expenses", "Material Cost %")],
        "emp_pct": [(sec, "Expenses", "Employee Cost %")],
    }


A: Spec = {
    **_income(PL),
    "payout": [(PL, None, "Dividend Payout %")],
    "eqcap": [(BS, None, "Equity Capital")],
    "reserves": [(BS, None, "Reserves")],
    "debt": [(BS, None, "Borrowings"), (BS, None, "Borrowing")],
    "lease": [(BS, "Borrowings", "Lease Liabilities")],
    "deposits": [(BS, None, "Deposits")],
    "payables": [(BS, "Other Liabilities", "Trade Payables")],
    "nci": [(BS, "Other Liabilities", "Non controlling int")],
    "ta": [(BS, None, "Total Assets")],
    "fa": [(BS, None, "Fixed Assets")],
    "cwip": [(BS, None, "CWIP")],
    "invest": [(BS, None, "Investments")],
    "cash": [(BS, "Other Assets", "Cash Equivalents")],
    "recv": [(BS, "Other Assets", "Trade receivables")],
    "stock": [(BS, "Other Assets", "Inventories")],
    "loans": [(BS, "Other Assets", "Loans n Advances")],
    "cfo": [(CF, None, "Cash from Operating Activity")],
    "cfi": [(CF, None, "Cash from Investing Activity")],
    "cff": [(CF, None, "Cash from Financing Activity")],
    "fcf": [(CF, None, "Free Cash Flow")],
    "capex": [(CF, "Cash from Investing Activity", "Fixed assets purchased")],
    "wc_flow": [(CF, "Cash from Operating Activity", "Working capital changes")],
    "roce": [(RA, None, "ROCE %")],
    "debtor_days": [(RA, None, "Debtor Days")],
    "inventory_days": [(RA, None, "Inventory Days")],
    "payable_days": [(RA, None, "Days Payable")],
    "ccc": [(RA, None, "Cash Conversion Cycle")],
}
Q: Spec = {**_income(QT), "gnpa": [(QT, None, "Gross NPA %")], "nnpa": [(QT, None, "Net NPA %")]}
BALANCE = tuple(k for k, v in A.items() if v[0][0] == BS)
LINES = {"A": A, "Q": Q}
EITHER_BASIS = ("gnpa", "nnpa")
"""Lenders often publish these only in the standalone quarter; they are taken from whichever basis has them."""


def metric_map(catalogue: pd.DataFrame) -> pd.DataFrame:
    """metric_id -> (period kind, alias, rank); ``catalogue`` has metric_id, section, parent, name."""
    key = {(r.section, None if pd.isna(r.parent) else r.parent, r.name_): r.metric_id
           for r in catalogue.rename(columns={"name": "name_"}).itertuples()}  # fmt: skip
    rows = [(key[t], kind, alias, i) for kind, spec in LINES.items() for alias, options in spec.items()
            for i, t in enumerate(options) if t in key]  # fmt: skip
    return pd.DataFrame(rows, columns=["metric_id", "kind", "alias", "rank"])


def choose_basis(cov: pd.DataFrame) -> pd.DataFrame:
    """Consolidated accounts when they are as recent as the standalone ones and cover the recent years, else
    standalone. (A company that only started consolidating last year has no consolidated history to analyse.)

    ``cov``: company_id, basis, period_type, last_end, n. Returns company_id, basis_a, basis_q."""
    out: dict[int, dict[str, str]] = {}
    seen = {(r.company_id, r.period_type, r.basis): (r.last_end, r.n) for r in cov.itertuples()}
    for cid in cov["company_id"].unique():
        got = {}
        for kind, need in (("A", 4), ("Q", 5)):
            c, s = seen.get((cid, kind, "C")), seen.get((cid, kind, "S"))
            if c and s:
                got[kind] = "C" if c[0] >= s[0] and c[1] >= min(s[1], need) else "S"
            elif c or s:
                got[kind] = "C" if c else "S"
        a = got.get("A") or got["Q"]
        q = got.get("Q") or a
        same = seen.get((cid, "Q", a))
        if q != a and same and same[0] == seen[(cid, "Q", q)][0] and same[1] >= 5:
            q = a  # one basis for years and quarters whenever the quarters allow it
        out[cid] = {"basis_a": a, "basis_q": q}
    return pd.DataFrame.from_dict(out, orient="index").rename_axis("company_id").reset_index()


def canonical(facts: pd.DataFrame, mmap: pd.DataFrame) -> pd.DataFrame:
    """Raw facts -> company_id, kind (A or Q), alias, period_end, value.

    Balance-sheet rows typed 'H' are kept as annual rows: they are interim balance sheets, or yearly ones that the
    scraper typed as half-years when the newest column was a September. ``annual_frame`` sorts them out by date."""
    f = facts.assign(kind=facts["period_type"].map({"A": "A", "H": "A", "Q": "Q"}))
    f = f.merge(mmap, on=["metric_id", "kind"], how="inner")
    f = f[(f["period_type"] != "H") | f["alias"].isin(BALANCE)]
    f = f.assign(h=(f["period_type"] == "H").astype("int8"))
    f = f.sort_values(["company_id", "kind", "alias", "period_end", "h", "rank"], kind="stable")
    f = f.drop_duplicates(["company_id", "kind", "alias", "period_end"], keep="first")
    return f[["company_id", "kind", "alias", "period_end", "value"]].reset_index(drop=True)


def fill_from(rows: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Add rows of ``other`` whose (company, kind, alias, period) is not in ``rows``."""
    key = ["company_id", "kind", "alias", "period_end"]
    return pd.concat([rows, other], ignore_index=True).drop_duplicates(key, keep="first", ignore_index=True)


def frame(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
    """One company's lines: index period_end (ascending), one column per alias (all aliases present)."""
    r = rows[rows["kind"] == kind]
    w = r.pivot(index="period_end", columns="alias", values="value").sort_index()
    return w.reindex(columns=list(LINES[kind]))


def annual_frame(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """(fiscal years, latest interim balance sheet or None). A date is a fiscal year only if it has a profit figure."""
    w = frame(rows, "A")
    fy = w[w["np"].notna()]
    later = w[w["np"].isna() & w["eqcap"].notna()]
    if len(fy):
        later = later[later.index > fy.index[-1]]
    return fy, (later.iloc[-1] if len(later) else None)


def names(kinds: Iterable[str] = ("A", "Q")) -> list[str]:
    return sorted({a for k in kinds for a in LINES[k]})
