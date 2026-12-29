# ruff: noqa: E501
"""Which domestic holders are mutual fund schemes. Shareholding patterns name everyone with 1% or more; smaller
holdings are not named, so a company without a scheme here may still be held in a small way."""

from __future__ import annotations

import re

import pandas as pd

_NOT = re.compile(
    r"insurance|assurance|\bnps\b|pension|provident|gratuity|alternat|\baif\b|\btrustees? of\b|opportunities fund\s*-?\s*[iv\d]"
    r"|\bfund\s*-?\s*(?:i{1,3}|iv|v|\d)\b|series\s*-?\s*\d|venture|private equity|portfolio management|\bpms\b",
    re.I,
)
_HOUSES = (
    "360 one|aditya birla|axis|bajaj finserv|bandhan|bank of india|baroda|canara robeco|capitalmind|dsp|edelweiss|franklin|"
    "groww|hdfc|helios|hsbc|icici prudential|idbi|idfc|invesco|iti|jm|kotak|l&t|lic mf|mahindra manulife|mirae|motilal oswal|"
    "navi|nippon|nj|old bridge|parag parikh|ppfas|pgim|quant|quantum|reliance|samco|sbi|shriram|sundaram|tata|taurus|templeton|trust ?mf|"
    "union|unifi|uti|white ?oak|zerodha"
)
_FUND = re.compile(rf"mutual f|\bmf\b|^(?:{_HOUSES})\b.*(?:\bfund|\betf|\bcap\b|scheme|trustee)", re.I)


def is_scheme(name: str) -> bool:
    return bool(_FUND.search(name)) and not _NOT.search(name)


_SMALL = re.compile(r"small\s*-?\s*cap", re.I)
_PASSIVE = re.compile(r"\bindex\b|nifty|\betf\b|\bbse\b", re.I)


def small_cap_house(name: str) -> str:
    """The fund house, when the name is (or lists) an actively run small cap scheme; else nothing."""
    if not is_scheme(name) or not any(_SMALL.search(x) and not _PASSIVE.search(x) for x in re.split(r"[,&;]| and ", name)):
        return ""
    m = re.search(rf"\b({_HOUSES})\b", name, re.I)
    return m[1].lower() if m else ""


def schemes(holders: pd.DataFrame) -> pd.DataFrame:
    """Per company, from its newest shareholding pattern: ``schemes`` named, their joint holding ``pct``, and
    ``small``, the number of fund houses whose small cap scheme is among them."""
    newest = holders[holders["period_end"] == holders.groupby("company_id")["period_end"].transform("max")]
    ok = {n: is_scheme(n) for n in newest["name"].unique()}
    h = newest[newest["name"].map(ok)]
    house = h["name"].map({n: small_cap_house(n) or None for n in h["name"].unique()})
    return h.assign(house=house).groupby("company_id").agg(schemes=("name", "nunique"), pct=("pct", "sum"), small=("house", "nunique"))
