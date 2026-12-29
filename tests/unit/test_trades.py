from datetime import date

import pandas as pd
import pytest

from ideation.ledger import trades as T

COSTS = {"brokerage_per_order_inr": 0.0, "stt_buy": 0.001, "stt_sell": 0.001, "nse_transaction": 0.0, "sebi_per_crore_inr": 0, "stamp_buy": 0.0, "gst": 0.18, "dp_charge_per_scrip_sell_inr": 10.0}  # fmt: skip  # noqa: E501


class Prices:
    """A 1:1 bonus on 3 June: traded prices halve, prices on today's basis do not."""

    days = pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"])
    raw = pd.Series([100.0, 110.0, 55.0, 60.0], index=days)
    px = pd.Series([50.0, 55.0, 55.0, 60.0], index=days)

    def of(self, company_id, name="px"):
        return self.raw if name == "close_raw" else self.px


def book(*rows):
    cols = ["trade_id", "company_id", "symbol", "day", "side", "shares", "price", "charges"]
    return pd.DataFrame([(i, 1, "X", *r) for i, r in enumerate(rows)], columns=cols)


def test_a_bonus_doubles_the_shares_and_leaves_the_money_alone():
    (p,), done = T.positions(book((date(2026, 6, 1), "buy", 10, 100.0, 1.0)), Prices())
    assert (p.shares, p.paid, p.cost, done) == (20, 1001.0, pytest.approx(50.05), 0)
    assert p.profit(COSTS) == pytest.approx(1200 - 1.2 - 10 - 1001)


def test_buying_more_averages_the_cost_and_selling_some_takes_its_share_of_it():
    t = book((date(2026, 6, 1), "buy", 10, 100.0, 0.0), (date(2026, 6, 2), "buy", 10, 110.0, 0.0), (date(2026, 6, 4), "sell", 10, 60.0, 5.0))  # noqa: E501
    (p,), done = T.positions(t, Prices())
    assert p.shares == 30 and p.paid == pytest.approx(2100 * 0.75)
    assert done == pytest.approx(600 - 5 - 525)
    assert T.cash(t, 10_000) == pytest.approx(10_000 - 2100 + 595)


def test_sold_out_and_selling_too_much():
    out = book((date(2026, 6, 1), "buy", 10, 100.0, 0.0), (date(2026, 6, 4), "sell", 20, 60.0, 0.0))
    assert T.positions(out, Prices())[0] == []
    with pytest.raises(ValueError, match="more than were held"):
        T.positions(book((date(2026, 6, 3), "buy", 5, 55.0, 0.0), (date(2026, 6, 4), "sell", 9, 60.0, 0.0)), Prices())
