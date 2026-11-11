"""Retail cost model for integer-share trades (03 §D2). Rates come from ``config/costs.yaml``; the rate algebra is the
MS3 one (``report.portfolio.buy_rate`` / ``sell_rate``) so portfolio rows and this module cannot drift apart."""

from __future__ import annotations

from typing import Any

from ideation.report.portfolio import buy_rate, sell_rate


def fixed_buy(c: dict[str, Any]) -> float:
    """Per-order fixed cost of a buy: brokerage plus GST on it."""
    return float(c["brokerage_per_order_inr"]) * (1 + float(c["gst"]))


def fixed_sell(c: dict[str, Any]) -> float:
    """Per-scrip fixed cost of a sell: brokerage plus GST on it, plus the DP charge (already GST-inclusive)."""
    return fixed_buy(c) + float(c["dp_charge_per_scrip_sell_inr"])


def min_ticket(c: dict[str, Any]) -> float:
    """``max(floor, fixed_sell_cost / max_fixed_cost_pct)`` (03 §D1.2)."""
    return max(float(c["min_ticket_floor_inr"]), fixed_sell(c) / float(c["max_fixed_cost_pct"]))


def buy_cost(amount: float, c: dict[str, Any]) -> float:
    return amount * buy_rate(c) + fixed_buy(c) if amount > 0 else 0.0


def sell_cost(amount: float, c: dict[str, Any]) -> float:
    return amount * sell_rate(c) + fixed_sell(c) if amount > 0 else 0.0


def round_trip(amount: float, c: dict[str, Any]) -> float:
    """Buy now and sell at the same value later (rupees)."""
    return buy_cost(amount, c) + sell_cost(amount, c)
