# ruff: noqa: E501
"""Purchases, sales, and what they add up to. Positions are never stored: they are worked out from the trades.

``model`` is the paper book of the daily decisions; ``own`` holds what the owner typed in. No order is ever placed.
Shares are brought to today's basis with the split and bonus factors of the price store, so a bonus after a purchase
raises the count and lowers the cost a share, and leaves the money paid unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from ideation.portfolio.costs import buy_cost, sell_cost

BOOKS = ("model", "own")
CAPITAL = 1_000_000.0
"""rupees the paper book starts with"""


@dataclass(frozen=True)
class Position:
    company_id: int
    symbol: str
    first: date
    shares: float
    """on today's basis"""
    paid: float
    """rupees still invested, charges included (average cost)"""
    realised: float
    """profit already taken on this holding, after charges"""
    close: float

    @property
    def cost(self) -> float:
        return self.paid / self.shares

    @property
    def value(self) -> float:
        return self.shares * self.close

    def profit(self, costs: dict[str, Any]) -> float:
        """What selling everything at the last close would leave after charges, less what was paid."""
        return self.value - sell_cost(self.value, costs) - self.paid

    def profit_pct(self, costs: dict[str, Any]) -> float:
        return 100 * self.profit(costs) / self.paid


def factor(prices: Any, company_id: int, day: date) -> float:
    """Shares today for one share held on ``day``. Day by day, from prices as traded and prices on today's basis."""
    raw, px = prices.of(company_id, "close_raw"), prices.of(company_id, "px")
    raw, px = raw[raw.index <= pd.Timestamp(day)], px[px.index <= pd.Timestamp(day)]
    return float(raw.iloc[-1] / px.iloc[-1]) if len(raw) and len(px) and px.iloc[-1] > 0 else 1.0


def positions(trades: pd.DataFrame, prices: Any) -> tuple[list[Position], float]:
    """``(open positions, profit realised on everything sold)`` of one book."""
    out, done = [], 0.0
    for cid, g in trades.sort_values(["day", "trade_id"]).groupby("company_id", sort=False):
        shares = paid = realised = 0.0
        first = None
        for r in g.itertuples():
            n = r.shares * factor(prices, int(cid), r.day)
            if r.side == "buy":
                if shares <= 1e-6:
                    first, shares, paid, realised = r.day, 0.0, 0.0, 0.0
                shares, paid = shares + n, paid + r.shares * r.price + r.charges
            else:
                if n > shares + 0.51:
                    raise ValueError(f"{r.symbol}: {r.shares} shares sold on {r.day}, more than were held")
                part = min(1.0, n / shares)
                gain = r.shares * r.price - r.charges - paid * part
                realised, done, paid, shares = realised + gain, done + gain, paid * (1 - part), shares * (1 - part)
        if shares > 0.5 and first is not None:
            px = prices.of(int(cid), "px")
            out.append(Position(int(cid), str(g["symbol"].iloc[-1]), first, shares, paid, realised, float(px.iloc[-1]) if len(px) else paid / shares))
    return out, done


def cash(trades: pd.DataFrame, capital: float = CAPITAL) -> float:
    money = trades["shares"] * trades["price"]
    buy = trades["side"] == "buy"
    return float(capital - (money + trades["charges"])[buy].sum() + (money - trades["charges"])[~buy].sum())


def charges(side: str, amount: float, costs: dict[str, Any]) -> float:
    return buy_cost(amount, costs) if side == "buy" else sell_cost(amount, costs)


def read(conn: Any, book: str) -> pd.DataFrame:
    from ideation.ledger.book import frame

    return frame(conn, "select trade_id, company_id, symbol, day, side, shares, price, charges, rec_id from ideation.trade where book = %s order by day, trade_id", (book,))


def add(conn: Any, book: str, company_id: int, symbol: str, day: date, side: str, shares: int, price: float, paid: float, rec_id: int | None = None) -> int | None:
    row = conn.execute(
        "insert into ideation.trade (book, company_id, symbol, day, side, shares, price, charges, rec_id) values (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
        " on conflict (rec_id) where rec_id is not null do nothing returning trade_id",
        (book, company_id, symbol, day, side, shares, price, paid, rec_id),
    ).fetchone()
    return int(row[0]) if row else None
