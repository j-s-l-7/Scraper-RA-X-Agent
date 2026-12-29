"""Hand-computed cases for each tax rule. All shares and figures are invented."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal as D  # noqa: N817

import pytest
from typer.testing import CliRunner

from ideation.tools.tax import Lot, TaxError, compute, days_to_long_term, first_long_term_date, tax_if_sold

pytestmark = pytest.mark.unit

SOLD = date(2026, 6, 15)


def short(gain: str | int, **kw) -> Lot:
    """One share bought four months before the sale, gaining ``gain``."""
    return Lot(date(2026, 2, 2), 1, D(500000), SOLD, D(500000) + D(gain), **kw)


def long(gain: str | int, **kw) -> Lot:
    return Lot(date(2024, 2, 1), 1, D(500000), SOLD, D(500000) + D(gain), **kw)


def test_short_term_rate_and_cess() -> None:
    r = compute([short(100000)])
    assert (r.tax_short_term, r.surcharge, r.cess, r.tax) == (D(20000), D(0), D(800), 20800)


def test_long_term_exemption_exactly_and_one_rupee_above() -> None:
    at = compute([long(125000)])
    assert (at.taxable_long_term, at.tax) == (D(0), 0)
    above = compute([long(125001)])
    assert above.taxable_long_term == D(1)
    assert above.tax_unrounded == D("0.13")
    assert above.tax == 0
    assert compute([long(225000)]).tax == 13000  # 1,00,000 x 12.5% = 12,500, + 4%


def test_rounding_is_half_up_and_only_at_the_end() -> None:
    # 2.5 x 20% = 0.50, x 1.04 = 0.52 -> 1
    assert compute([short("2.5")]).tax == 1
    # two lots of 1.20 each: 0.2496 rounds to 0 each, 0.4992 together; 1.21 each gives 0.5034 -> 1
    assert compute([short("1.21"), short("1.21")]).tax == 1


def test_short_term_loss_reduces_long_term_gain() -> None:
    r = compute([short(-50000), long(200000)])
    assert r.long_term_after_setoff == D(150000)
    assert r.tax == 3250  # 25,000 x 12.5% = 3,125, + 4%
    assert r.carry_forward_short_term_loss == 0


def test_short_term_loss_uses_short_term_gain_first() -> None:
    r = compute([short(30000), short(-50000), long(200000)])
    assert r.net_short_term == D(-20000)
    assert (r.short_term_after_setoff, r.long_term_after_setoff) == (D(0), D(180000))


def test_long_term_loss_does_not_reduce_short_term_gain() -> None:
    r = compute([short(100000), long(-40000)])
    assert r.tax == 20800
    assert r.carry_forward_long_term_loss == D(40000)
    assert any("8 years" in s for s in r.steps)


def test_unused_short_term_loss_is_carried_forward() -> None:
    r = compute([short(-90000), long(20000)])
    assert (r.tax, r.carry_forward_short_term_loss) == (0, D(70000))


@pytest.mark.parametrize(
    ("fmv", "sell", "cost", "gain"),
    [
        (80, 300, 100, 200),  # actual cost above the 2018 price
        (180, 300, 180, 120),  # 2018 price between cost and sale price
        (400, 300, 300, 0),  # 2018 price above sale price: capped, no gain
        (150, 90, 100, -10),  # sold below cost: the loss stands
    ],
)
def test_grandfathered_cost(fmv: int, sell: int, cost: int, gain: int) -> None:
    lot = Lot(date(2018, 1, 31), 10, D(100), SOLD, D(sell), fmv_31jan2018=D(fmv))
    got = compute([lot]).lots[0]
    assert (got.cost_per_share, got.gain) == (D(cost), D(gain) * 10)


def test_grandfathering_needs_the_2018_price_only_before_february_2018() -> None:
    with pytest.raises(TaxError, match="2018-01-31"):
        compute([Lot(date(2018, 1, 31), 1, D(100), SOLD, D(200))])
    assert compute([Lot(date(2018, 2, 1), 1, D(100), SOLD, D(200))]).lots[0].cost_per_share == D(100)


def test_charges_reduce_the_gain() -> None:
    assert compute([short(100500, charges=D(500))]).tax == 20800


@pytest.mark.parametrize(
    ("income", "gain", "tax"),
    [
        (5_000_000, 100000, 20800),  # not above 50 lakh
        (6_000_000, 100000, 22880),  # 10% surcharge, then cess
        (15_000_000, 1_000_000, 239200),  # 15%
        (60_000_000, 1_000_000, 239200),  # 37% slab capped at 15%
    ],
)
def test_surcharge_and_cap(income: int, gain: int, tax: int) -> None:
    assert compute([short(gain)], total_income=income).tax == tax


def test_cess_is_charged_on_tax_plus_surcharge() -> None:
    r = compute([short(1_000_000)], total_income=60_000_000)
    assert (r.surcharge_rate, r.surcharge, r.cess) == (D("0.15"), D(30000), D(9200))
    assert any("secondary source" in a for a in r.assumptions)
    assert any("Marginal relief" in a for a in r.assumptions)
    assert any("no surcharge" in a for a in compute([short(1)]).assumptions)


def test_unused_basic_exemption_goes_to_short_term_first() -> None:
    r = compute([short(100000), long(225000)], unused_basic_exemption=130000)
    assert (r.taxable_short_term, r.taxable_long_term) == (D(0), D(70000))
    assert r.basic_exemption_used == D(130000)


@pytest.mark.parametrize(
    ("bought", "first_long"),
    [
        (date(2025, 6, 15), date(2026, 6, 16)),
        (date(2024, 2, 29), date(2025, 3, 1)),
        (date(2023, 2, 28), date(2024, 2, 29)),
        (date(2023, 3, 1), date(2024, 3, 2)),
    ],
)
def test_twelve_month_border(bought: date, first_long: date) -> None:
    assert first_long_term_date(bought) == first_long


def test_anniversary_sale_is_short_and_next_day_long() -> None:
    def term(sold: date) -> str:
        return compute([Lot(date(2025, 6, 15), 1, D(10), sold, D(20))]).lots[0].term

    assert term(date(2026, 6, 15)) == "short"
    assert term(date(2026, 6, 16)) == "long"
    assert days_to_long_term(date(2025, 6, 15), date(2026, 6, 15)) == 1
    assert days_to_long_term(date(2025, 6, 15), date(2026, 7, 1)) == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "buyback"}, "not supported"),
        ({"kind": "gift"}, "not supported"),
        ({"kind": "off_market"}, "not supported"),
        ({"kind": "fno"}, "not supported"),
        ({"stt_paid": False}, "STT"),
        ({"sell_date": date(2026, 2, 2)}, "intraday"),
        ({"sell_date": date(2026, 1, 1)}, "before it was bought"),
        ({"sell_date": date(2026, 3, 31)}, "2026-27"),
        ({"sell_date": date(2027, 4, 1)}, "2026-27"),
        ({"sell_date": None}, "needed"),
        ({"quantity": 0}, "above zero"),
        ({"quantity": D("1.5")}, "whole number"),
        ({"charges": D(-1)}, "zero or more"),
        ({"buy_price": D("NaN")}, "zero or more"),
    ],
)
def test_refusals(change: dict, message: str) -> None:
    fields = {"buy_date": date(2026, 2, 2), "quantity": 1, "buy_price": D(10), "sell_date": SOLD, "sell_price": D(20)}
    with pytest.raises(TaxError, match=message):
        compute([Lot(**{**fields, **change})])


def test_year_edges_are_accepted_and_bad_totals_refused() -> None:
    for sold in (date(2026, 4, 1), date(2027, 3, 31)):
        assert compute([Lot(date(2026, 1, 1), 1, D(10), sold, D(20))]).lots
    with pytest.raises(TaxError, match="must include"):
        compute([short(100000)], total_income=50000)
    with pytest.raises(TaxError, match="no lots"):
        compute([])


def test_tax_if_sold_shows_the_saving_from_waiting() -> None:
    lot = Lot(date(2025, 8, 1), 100, D(1000))
    w = tax_if_sold(lot, date(2026, 7, 2), D(3000))
    assert (w.long_term_from, w.days_to_long_term) == (date(2026, 8, 2), 31)
    assert w.sell_now.tax == 41600  # 2,00,000 x 20% x 1.04
    assert w.sell_long_term.tax == 9750  # 75,000 x 12.5% x 1.04
    assert w.saving == 31850
    assert tax_if_sold(lot, date(2026, 9, 1), D(3000)).saving == 0


def test_tax_if_sold_gives_no_saving_across_the_tax_year() -> None:
    w = tax_if_sold(Lot(date(2026, 5, 1), 1, D(100)), date(2027, 1, 4), D(200))
    assert (w.saving, w.sell_long_term) == (None, None)
    assert "not loaded" in w.note


def test_result_serialises_and_cli_runs(tmp_path) -> None:
    from ideation.cli import app

    assert json.loads(json.dumps(compute([short(100000)]).to_json()))["tax"] == 20800
    f = tmp_path / "lots.json"
    lot = {"buy_date": "2026-02-02", "sell_date": "2026-06-15", "quantity": 3, "buy_price": 10.1, "sell_price": 20.2}
    f.write_text(json.dumps([lot]))
    ok = CliRunner().invoke(app, ["tax", str(f), "--json"])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.output)["net_short_term"] == "30.3"
    f.write_text(json.dumps([{**lot, "kind": "buyback"}]))
    bad = CliRunner().invoke(app, ["tax", str(f)])
    assert bad.exit_code == 1
    assert "Refused" in bad.output
