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


def schemes(holders: pd.DataFrame) -> pd.DataFrame:
    """Per company and quarter: how many schemes are named and what they hold together."""
    ok = {n: is_scheme(n) for n in holders["name"].unique()}
    h = holders[holders["name"].map(ok)]
    return h.groupby(["company_id", "period_end"])["pct"].agg(["size", "sum"]).rename(columns={"size": "schemes", "sum": "pct"}).reset_index()
