"""Tax reference data for listed equity sold on an exchange with STT paid, resident individual, tax year 2026-27.

Each value carries its source URL and effective date. A new tax year needs these re-checked, not reused.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

_AAPT = "https://www.aaptaxlaw.com/income-tax-guides/tax-on-sale-of-listed-shares-stcg-ltcg-2026-27.html"
_EBIZ = "https://ebizfiling.com/blog/section-196-and-198-short-term-and-long-term-capital-gains/"
_TAXTMI = "https://www.taxtmi.com/tmi_blog_details?id=818137"
_BS = (
    "https://www.business-standard.com/budget/news/"
    "budget-2026-ltcg-tax-rates-unchanged-for-fy27-fm-sitharaman-126020100424_1.html"
)
_CACLUB = (
    "https://www.caclubindia.com/news/"
    "finance-act-2026-notified-new-income-tax-rates-surcharge-structure-key-changes-explained-26385.asp"
)
SOURCES = (_AAPT, _EBIZ, _TAXTMI, _BS, _CACLUB)

TAX_YEAR = "2026-27"
YEAR_START = date(2026, 4, 1)  # source: _AAPT; effective 2026-04-01 (Income-tax Act 2025)
YEAR_END = date(2027, 3, 31)  # source: _AAPT; effective 2026-04-01

LONG_TERM_MONTHS = 12  # held more than this is long term; source: _AAPT; effective 2026-04-01
SHORT_TERM_RATE = Decimal("0.20")  # s.196 (old s.111A); source: _EBIZ, _BS; effective 2026-04-01
LONG_TERM_RATE = Decimal("0.125")  # s.198 (old s.112A), no indexation; source: _EBIZ, _BS; effective 2026-04-01
LONG_TERM_EXEMPTION = Decimal(125000)  # per tax year; s.198; source: _EBIZ, _TAXTMI; effective 2026-04-01

GRANDFATHER_BEFORE = date(2018, 2, 1)  # bought before this date; source: _AAPT; effective 2018-04-01
GRANDFATHER_PRICE_DATE = date(2018, 1, 31)  # source: _AAPT; effective 2018-04-01

# (total income above, surcharge rate); source: _CACLUB; effective 2026-04-01
SURCHARGE_SLABS = (
    (Decimal(50_000_000), Decimal("0.37")),
    (Decimal(20_000_000), Decimal("0.25")),
    (Decimal(10_000_000), Decimal("0.15")),
    (Decimal(5_000_000), Decimal("0.10")),
)
SURCHARGE_CAP_ON_GAINS = Decimal("0.15")  # source: _CACLUB (secondary source); effective 2026-04-01
CESS_RATE = Decimal("0.04")  # on tax plus surcharge; source: _CACLUB; effective 2026-04-01

CARRY_FORWARD_YEARS = 8  # source: _TAXTMI; effective 2026-04-01
