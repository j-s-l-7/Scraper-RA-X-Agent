"""Capital gains tax on listed shares for one tax year: exact Decimal arithmetic, every step shown.

Anything the rules in ``tax_rules`` do not cover is refused, because a plausible wrong number is worse than none.
"""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from ideation.agents.facts import jsonable
from ideation.tools import tax_rules as R

ZERO = Decimal(0)
EXCHANGE = "exchange"  # delivery sale on a stock exchange: the only supported transaction


class TaxError(ValueError):
    """The inputs are outside what this calculator can answer."""


@dataclass(frozen=True)
class Lot:
    """One purchase and (unless still held) its sale. Prices are per share; ``charges`` is the total for the lot."""

    buy_date: date
    quantity: int
    buy_price: Decimal
    sell_date: date | None = None
    sell_price: Decimal | None = None
    charges: Decimal = ZERO
    fmv_31jan2018: Decimal | None = None
    symbol: str = ""
    kind: str = EXCHANGE
    stt_paid: bool = True


@dataclass(frozen=True)
class LotResult:
    symbol: str
    buy_date: date
    sell_date: date
    quantity: int
    days_held: int
    term: str  # "short" | "long"
    sale_value: Decimal
    cost_per_share: Decimal
    cost: Decimal
    charges: Decimal
    gain: Decimal  # negative is a loss
    cost_basis: str


@dataclass(frozen=True)
class TaxResult:
    tax_year: str
    lots: list[LotResult]
    net_short_term: Decimal  # gains less losses within the term, before set-off
    net_long_term: Decimal
    short_term_after_setoff: Decimal
    long_term_after_setoff: Decimal
    exemption_used: Decimal
    basic_exemption_used: Decimal
    taxable_short_term: Decimal
    taxable_long_term: Decimal
    tax_short_term: Decimal
    tax_long_term: Decimal
    surcharge_rate: Decimal
    surcharge: Decimal
    cess: Decimal
    tax_unrounded: Decimal
    tax: int  # rupees
    carry_forward_short_term_loss: Decimal
    carry_forward_long_term_loss: Decimal
    steps: list[str]
    assumptions: list[str]
    sources: list[str]

    def to_json(self) -> dict[str, Any]:
        return jsonable(asdict(self))


@dataclass(frozen=True)
class WhatIf:
    """Selling an open lot on ``on`` compared with selling it at the same price once it is long term."""

    on: date
    long_term_from: date
    days_to_long_term: int
    sell_now: TaxResult
    sell_long_term: TaxResult | None
    saving: int | None  # rupees saved by waiting at an unchanged price; None when it cannot be worked out
    note: str

    def to_json(self) -> dict[str, Any]:
        return jsonable(asdict(self))


# ── holding period ───────────────────────────────────────────────────────────────────────────────────────────
def first_long_term_date(buy_date: date) -> date:
    """The day after the 12-month anniversary. A 29 February purchase takes 28 February as its anniversary."""
    years, months = divmod(buy_date.month - 1 + R.LONG_TERM_MONTHS, 12)
    year, month = buy_date.year + years, months + 1
    anniversary = date(year, month, min(buy_date.day, calendar.monthrange(year, month)[1]))
    return anniversary + timedelta(days=1)


def days_to_long_term(buy_date: date, on: date) -> int:
    """Calendar days from ``on`` until a sale would be long term; 0 once it already is."""
    return max(0, (first_long_term_date(buy_date) - on).days)


# ── inputs ───────────────────────────────────────────────────────────────────────────────────────────────────
def _money(value: Any, name: str, *, positive: bool = False) -> Decimal:
    try:
        out = Decimal(str(value))
    except InvalidOperation:
        raise TaxError(f"{name} is not a number: {value!r}") from None
    if not out.is_finite() or out < 0 or (positive and out == 0):
        raise TaxError(f"{name} must be {'above zero' if positive else 'zero or more'}, got {value!r}")
    return out


def _check_date(value: Any, name: str) -> date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise TaxError(f"{name} must be a date, got {value!r}")
    return value


def _lot_result(lot: Lot) -> LotResult:
    tag = f"{lot.symbol or 'lot'} bought {lot.buy_date}"
    if lot.kind != EXCHANGE:
        raise TaxError(
            f"{tag}: transaction type {lot.kind!r} is not supported (only delivery sales on the exchange; "
            "buyback, gift, off-market, F&O and intraday are not)"
        )
    if not lot.stt_paid:
        raise TaxError(f"{tag}: sales without STT paid are not supported")
    bought = _check_date(lot.buy_date, f"{tag}: buy date")
    if lot.sell_date is None or lot.sell_price is None:
        raise TaxError(f"{tag}: sell date and sell price are both needed")
    sold = _check_date(lot.sell_date, f"{tag}: sell date")
    if sold < bought:
        raise TaxError(f"{tag}: sold before it was bought (short sales are not supported)")
    if sold == bought:
        raise TaxError(f"{tag}: bought and sold the same day is intraday, which is not supported")
    if not R.YEAR_START <= sold <= R.YEAR_END:
        raise TaxError(
            f"{tag}: sale on {sold} is outside tax year {R.TAX_YEAR} ({R.YEAR_START} to {R.YEAR_END}), "
            "the only year covered; rates may differ"
        )
    qty = _money(lot.quantity, f"{tag}: quantity", positive=True)
    if qty != qty.to_integral_value():
        raise TaxError(f"{tag}: quantity must be a whole number of shares, got {lot.quantity!r}")
    buy = _money(lot.buy_price, f"{tag}: buy price")
    sell = _money(lot.sell_price, f"{tag}: sell price")
    charges = _money(lot.charges, f"{tag}: charges")

    cost_per_share, basis = buy, "actual cost"
    if bought < R.GRANDFATHER_BEFORE:
        if lot.fmv_31jan2018 is None:
            raise TaxError(
                f"{tag}: bought before {R.GRANDFATHER_BEFORE}, so the price on {R.GRANDFATHER_PRICE_DATE} "
                "(fmv_31jan2018) is needed"
            )
        fmv = _money(lot.fmv_31jan2018, f"{tag}: price on {R.GRANDFATHER_PRICE_DATE}", positive=True)
        capped = min(fmv, sell)
        if capped > buy:
            cost_per_share = capped
            basis = "31 Jan 2018 price" if fmv <= sell else "31 Jan 2018 price capped at the sale price"

    sale_value, cost = sell * qty, cost_per_share * qty
    return LotResult(
        symbol=lot.symbol,
        buy_date=bought,
        sell_date=sold,
        quantity=int(qty),
        days_held=(sold - bought).days,
        term="long" if sold >= first_long_term_date(bought) else "short",
        sale_value=sale_value,
        cost_per_share=cost_per_share,
        cost=cost,
        charges=charges,
        gain=sale_value - cost - charges,
        cost_basis=basis,
    )


# ── calculation ──────────────────────────────────────────────────────────────────────────────────────────────
def _rs(x: Decimal) -> str:
    return f"Rs {x:,.2f}"


def _pct(x: Decimal) -> str:
    return f"{(x * 100).normalize():f}%"


def _surcharge_rate(total_income: Decimal | None) -> tuple[Decimal, str]:
    if total_income is None:
        return ZERO, "Total income not given: no surcharge assumed."
    slab = next((rate for above, rate in R.SURCHARGE_SLABS if total_income > above), ZERO)
    rate = min(slab, R.SURCHARGE_CAP_ON_GAINS)
    note = f"Surcharge rate {_pct(rate)} for total income {_rs(total_income)}"
    if slab > rate:
        note += f" (the {_pct(slab)} slab is capped on these gains)"
    return rate, note + "."


def _assumptions(total_income: Decimal | None) -> list[str]:
    out = [
        "Resident individual; listed equity shares sold on the exchange with STT paid.",
        f"Covers sales in tax year {R.TAX_YEAR} only.",
        "Bonus and split adjustments to quantity and cost are the caller's responsibility.",
        "Charges are brokerage and exchange charges and are deducted from the gain; they must not include STT, "
        "which is not deductible.",
        "These are all the listed-share sales of the year; losses brought forward from earlier years are not handled.",
        "The unused basic exemption is applied to short-term gains first (higher rate), then to long-term gains "
        "above the yearly exemption.",
        "The s.156 rebate and s.80C-type deductions do not apply to these gains.",
        f"The {_pct(R.SURCHARGE_CAP_ON_GAINS)} surcharge cap on these gains comes from a secondary source.",
        "Marginal relief on surcharge is ignored.",
        f"Unused losses carry forward {R.CARRY_FORWARD_YEARS} years, only if the return is filed on time.",
        "A purchase on 29 February has its 12-month anniversary on 28 February.",
    ]
    if total_income is None:
        out.append("Total income not given, so no surcharge is applied.")
    else:
        out.append("Total income includes these gains.")
    return out


def compute(
    lots: Sequence[Lot],
    total_income: Decimal | int | str | None = None,
    unused_basic_exemption: Decimal | int | str = 0,
) -> TaxResult:
    """Tax on all the year's sales together, since set-off and the exemption work on totals."""
    if not lots:
        raise TaxError("no lots given")
    income = None if total_income is None else _money(total_income, "total income")
    basic = _money(unused_basic_exemption, "unused basic exemption")
    results = [_lot_result(lot) for lot in lots]
    steps = [
        f"{r.symbol or 'Lot'} {r.quantity} shares, {r.buy_date} to {r.sell_date}, {r.term} term: sale "
        f"{_rs(r.sale_value)} - cost {_rs(r.cost)} ({r.cost_basis}) - charges {_rs(r.charges)} = {_rs(r.gain)}"
        for r in results
    ]

    net = {}
    for term in ("short", "long"):
        gains = sum((r.gain for r in results if r.term == term and r.gain > 0), ZERO)
        losses = -sum((r.gain for r in results if r.term == term and r.gain < 0), ZERO)
        net[term] = gains - losses
        steps.append(f"{term.title()}-term gains {_rs(gains)} less losses {_rs(losses)} = {_rs(net[term])}")

    st_after, lt_after = max(net["short"], ZERO), max(net["long"], ZERO)
    st_loss, lt_loss = max(-net["short"], ZERO), max(-net["long"], ZERO)
    set_off = min(st_loss, lt_after)
    if set_off:
        lt_after -= set_off
        st_loss -= set_off
        steps.append(f"Short-term loss set off against long-term gain: {_rs(set_off)}, leaving {_rs(lt_after)}")
    if income is not None and income < st_after + lt_after:
        raise TaxError(f"total income {_rs(income)} is below these gains; it must include them")

    exemption = min(lt_after, R.LONG_TERM_EXEMPTION)
    steps.append(f"Long-term exemption used: {_rs(exemption)} of {_rs(R.LONG_TERM_EXEMPTION)}")
    basic_st = min(basic, st_after)
    basic_lt = min(basic - basic_st, lt_after - exemption)
    if basic:
        steps.append(f"Unused basic exemption used: {_rs(basic_st)} short term, {_rs(basic_lt)} long term")
    taxable_st = st_after - basic_st
    taxable_lt = lt_after - exemption - basic_lt

    tax_st, tax_lt = taxable_st * R.SHORT_TERM_RATE, taxable_lt * R.LONG_TERM_RATE
    steps.append(f"Short-term tax: {_rs(taxable_st)} x {_pct(R.SHORT_TERM_RATE)} = {_rs(tax_st)}")
    steps.append(f"Long-term tax: {_rs(taxable_lt)} x {_pct(R.LONG_TERM_RATE)} = {_rs(tax_lt)}")
    rate, note = _surcharge_rate(income)
    surcharge = (tax_st + tax_lt) * rate
    cess = (tax_st + tax_lt + surcharge) * R.CESS_RATE
    total = tax_st + tax_lt + surcharge + cess
    rupees = int(total.quantize(Decimal(1), rounding=ROUND_HALF_UP))
    steps += [
        note,
        f"Surcharge: {_rs(tax_st + tax_lt)} x {_pct(rate)} = {_rs(surcharge)}",
        f"Cess: {_rs(tax_st + tax_lt + surcharge)} x {_pct(R.CESS_RATE)} = {_rs(cess)}",
        f"Total tax: {_rs(total)}, rounded to Rs {rupees:,}",
    ]
    for label, loss in (("Short", st_loss), ("Long", lt_loss)):
        if loss:
            steps.append(
                f"{label}-term loss carried forward: {_rs(loss)} "
                f"({R.CARRY_FORWARD_YEARS} years, only if the return is filed on time)"
            )

    return TaxResult(
        tax_year=R.TAX_YEAR,
        lots=results,
        net_short_term=net["short"],
        net_long_term=net["long"],
        short_term_after_setoff=st_after,
        long_term_after_setoff=lt_after,
        exemption_used=exemption,
        basic_exemption_used=basic_st + basic_lt,
        taxable_short_term=taxable_st,
        taxable_long_term=taxable_lt,
        tax_short_term=tax_st,
        tax_long_term=tax_lt,
        surcharge_rate=rate,
        surcharge=surcharge,
        cess=cess,
        tax_unrounded=total,
        tax=rupees,
        carry_forward_short_term_loss=st_loss,
        carry_forward_long_term_loss=lt_loss,
        steps=steps,
        assumptions=_assumptions(income),
        sources=list(R.SOURCES),
    )


def tax_if_sold(
    lot: Lot,
    on: date,
    price: Decimal | int | str,
    total_income: Decimal | int | str | None = None,
    unused_basic_exemption: Decimal | int | str = 0,
) -> WhatIf:
    """Tax on this lot alone if sold on ``on`` at ``price``, and what waiting for long-term status would save.

    Alone means the yearly long-term exemption is assumed unused by any other sale.
    """
    sold = replace(lot, sell_date=on, sell_price=price)
    now = compute([sold], total_income, unused_basic_exemption)
    long_from = first_long_term_date(lot.buy_date)
    later, saving = None, None
    if on >= long_from:
        later, saving, note = now, 0, "Already long term."
    elif long_from > R.YEAR_END:
        note = (
            f"Long term from {long_from}, after tax year {R.TAX_YEAR} ends; rates for that year are not loaded, "
            "so the saving is not worked out."
        )
    else:
        later = compute([replace(sold, sell_date=long_from)], total_income, unused_basic_exemption)
        saving = now.tax - later.tax
        note = f"Long term from {long_from}; assumes the same price then."
    note += " Counts this lot only, with no other sales using the yearly exemption."
    return WhatIf(on, long_from, days_to_long_term(lot.buy_date, on), now, later, saving, note)
