"""Everything the market section reads from the lake and disk, as plain frames, so that ``build`` stays pure."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ideation.lake import queries as Q

# code -> label. ^NSMIDCP is Nifty Next 50 and ^NSEMDCP50 is Midcap 50 (macro.series names them so).
BENCHMARKS = {
    "^NSEI": "Nifty 50",
    "^NSMIDCP": "Nifty Next 50",
    "^CNX100": "Nifty 100",
    "^CNX200": "Nifty 200",
    "^CRSLDX": "Nifty 500",
    "^NSEMDCP50": "Nifty Midcap 50",
}
SECTOR_INDICES = {
    "^NSEBANK": "Bank",
    "NIFTY_FIN_SERVICE.NS": "Financial Services",
    "^CNXPSUBANK": "PSU Bank",
    "^CNXIT": "IT",
    "^CNXAUTO": "Auto",
    "^CNXPHARMA": "Pharma",
    "^CNXFMCG": "FMCG",
    "^CNXMETAL": "Metal",
    "^CNXENERGY": "Energy",
    "^CNXREALTY": "Realty",
    "^CNXINFRA": "Infrastructure",
    "^CNXPSE": "Public sector enterprises",
}
INDIA_VIX, US_VIX, US10Y, USDINR, CRUDE, GOLD = "^INDIAVIX", "^VIX", "^TNX", "INR=X", "CL=F", "GC=F"
RATE_CODES = (INDIA_VIX, US_VIX, US10Y, USDINR, CRUDE, GOLD)
CPI = "MOSPI_CPI_2012_GENERAL_GENERALOVERALL_INFL"
IIP = "MOSPI_IIP_201112_GENERAL_GENERAL__GROWTH"
WPI = "MOSPI_WPI_201112_ALL_INDEX"
INDEX_DAYS = 3 * 366 + 40  # three years for the percentiles of the rate series
FLOW_DAYS = 420  # covers the calendar year of fortnightly reports
TONE_COLUMNS = (
    "company_id", "doc_type", "doc_date", "filed_date", "available_from", "read_ok", "tone_net", "guide_net",
)  # fmt: skip


def _empty(*columns: str) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})


@dataclass
class MarketData:
    """Frames of the lake and disk reads; an input that is absent is an empty frame with these columns."""

    series: pd.DataFrame = field(default_factory=lambda: _empty("code", "date", "value"))
    monthly: pd.DataFrame = field(default_factory=lambda: _empty("code", "period", "value"))
    regime: pd.DataFrame = field(default_factory=lambda: _empty("as_of", "run_id", "metrics", "labels"))
    rotation: pd.DataFrame = field(
        default_factory=lambda: _empty("group_code", "rs_ratio", "rs_mom", "quadrant", "n_members", "as_of", "run_id")
    )
    fpi_daily: pd.DataFrame = field(default_factory=lambda: _empty("date", "route", "net_cr"))
    fpi_sector: pd.DataFrame = field(default_factory=lambda: _empty("report_date", "sector", "measure", "inr_cr"))
    earnings: pd.DataFrame = field(default_factory=lambda: _empty("company_id", "event_date"))
    dividends: pd.DataFrame = field(default_factory=lambda: _empty("company_id", "ex_date", "value"))
    tone: pd.DataFrame = field(default_factory=lambda: _empty(*TONE_COLUMNS))


def read_tone(path: Path) -> pd.DataFrame:
    """Transcript rows of the lexicon feature file; an empty frame when the file is not there."""
    if not path.is_file():
        return _empty(*TONE_COLUMNS)
    t = pd.read_parquet(path, columns=list(TONE_COLUMNS))
    return t[t["doc_type"] == "concall_transcript"].reset_index(drop=True)


def parse_regime(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    for c in ("metrics", "labels"):
        out[c] = [json.loads(x) if isinstance(x, str) else x for x in out[c]]
    return out


def load_market(ses: Any, settings: Any, base: Any) -> MarketData:
    """Read every input as of the base's price date (result dates and dividends look forward from it)."""
    as_of: date = base.as_of

    def get(query: Any, **params: Any) -> pd.DataFrame:
        return ses.copy_arrow(query, params).to_pandas()

    codes = [*BENCHMARKS, *SECTOR_INDICES, *RATE_CODES]
    series = get(Q.AGENT_INDEX, codes=codes, since=as_of - timedelta(days=INDEX_DAYS))
    return MarketData(
        series=series[series["date"] <= as_of].reset_index(drop=True),
        monthly=get(Q.MARKET_MONTHLY, codes=[CPI, IIP, WPI], since=as_of - timedelta(days=3 * 366), as_of=as_of),
        regime=parse_regime(get(Q.MARKET_REGIME, as_of=as_of)),
        rotation=get(Q.MARKET_ROTATION, as_of=as_of),
        fpi_daily=get(Q.MARKET_FPI_DAILY, since=as_of - timedelta(days=FLOW_DAYS), as_of=as_of),
        fpi_sector=get(Q.MARKET_FPI_SECTOR, since=as_of - timedelta(days=FLOW_DAYS), as_of=as_of),
        earnings=get(Q.MARKET_EARNINGS, as_of=as_of),
        dividends=get(Q.MARKET_DIVIDENDS, as_of=as_of, until=as_of + timedelta(days=60)),
        tone=read_tone(settings.data_dir / "text" / "doc_features_LEX_V1.parquet"),
    )
