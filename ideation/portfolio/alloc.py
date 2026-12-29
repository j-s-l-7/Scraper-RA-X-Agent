"""Cardinality by capital and discrete (integer-share) allocation by MILP (03 §D1.2-D1.4; scipy.optimize.milp / HiGHS)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ideation.portfolio import costs as cm
from ideation.report.portfolio import buy_rate


def cardinality(capital: float, target_names: int, ticket: float) -> int:
    """``K = min(profile_target_names, floor(C / min_ticket))`` (at least 1)."""
    return max(1, min(int(target_names), int(math.floor(capital / ticket))))


def effective_cap(profile_cap: float, capital: float, ticket: float, k: int, slack: float) -> float:
    """Capital-aware per-name cap: the profile cap cannot be below one minimum ticket or the equal share of K names."""
    return float(min(1.0, max(profile_cap, ticket / capital, slack / k)))


def effective_n(w: np.ndarray) -> float:
    """Inverse Herfindahl of the invested weights (1 / sum w^2): the number of equal-sized names it is equivalent to."""
    w = np.asarray(w, float)
    w = w[w > 0] / w[w > 0].sum() if (w > 0).any() else w
    return float(1.0 / np.sum(w**2)) if len(w) else 0.0


@dataclass(frozen=True)
class Allocation:
    shares: np.ndarray
    amount: np.ndarray
    buy_costs: float
    spend: float
    """Shares value plus buy costs (rupees); always <= capital."""
    cash: float
    status: str


def _spend(shares: np.ndarray, price: np.ndarray, c: dict[str, Any]) -> tuple[float, float]:
    amt = shares * price
    bc = float(sum(cm.buy_cost(float(a), c) for a in amt))
    return float(amt.sum()), bc


def allocate(
    w: np.ndarray, price: np.ndarray, capital: float, cap_eff: float, c: dict[str, Any], *, lambda_cash: float = 0.1,
    time_limit_s: float = 60.0,
) -> Allocation:  # fmt: skip
    """Integer shares ``n_i >= 0`` minimising ``sum|n_i p_i - w_i C| + lambda_cash * cash`` subject to
    ``sum n_i p_i (1 + buy_rate) + fixed_buy * sum b_i <= C``, ``n_i p_i <= cap_eff C``, ``n_i p_i >= min_ticket b_i`` and
    the linking ``n_i <= U_i b_i`` (``U_i = floor(cap_eff C / p_i)``; a name above the cap drops out)."""
    w, price = np.asarray(w, float), np.asarray(price, float)
    n = len(w)
    ticket = cm.min_ticket(c)
    ub = np.floor(cap_eff * capital / price + 1e-9)
    ub = np.where(price <= cap_eff * capital, ub, 0.0)
    ok = ub * price >= ticket - 1e-9  # a name that can never reach the minimum ticket cannot be held
    ub = np.where(ok, ub, 0.0)
    br, fb = buy_rate(c), cm.fixed_buy(c)
    # variables: n (n), b (n), d (n), cash (1)
    nv = 3 * n + 1
    cost = np.concatenate([np.zeros(2 * n), np.ones(n), [lambda_cash]])
    A = lil_matrix((3 * n + 1 + n, nv))
    lo, hi = np.full(A.shape[0], -np.inf), np.full(A.shape[0], np.inf)
    r = 0
    for i in range(n):  # d_i >= (n_i p_i - w_i C) and d_i >= -(n_i p_i - w_i C)
        A[r, i], A[r, 2 * n + i] = price[i], -1.0
        hi[r] = w[i] * capital
        r += 1
        A[r, i], A[r, 2 * n + i] = -price[i], -1.0
        hi[r] = -w[i] * capital
        r += 1
        A[r, i], A[r, n + i] = price[i], -ticket  # n p >= ticket * b
        lo[r] = 0.0
        r += 1
    for i in range(n):  # linking n_i <= U_i b_i
        A[r, i], A[r, n + i] = 1.0, -ub[i]
        hi[r] = 0.0
        r += 1
    for i in range(n):  # budget with cash slack: sum n p (1+br) + fb sum b + cash = C
        A[r, i] = price[i] * (1 + br)
        A[r, n + i] = fb
    A[r, 3 * n] = 1.0
    lo[r] = hi[r] = capital - 1e-6
    r += 1
    A = A[:r].tocsr()
    lo, hi = lo[:r], hi[:r]
    integrality = np.concatenate([np.ones(2 * n), np.zeros(n + 1)])
    ubs = np.concatenate([ub, np.where(ub > 0, 1.0, 0.0), np.full(n, np.inf), [np.inf]])
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(np.zeros(nv), ubs),
               options={"time_limit": float(time_limit_s), "mip_rel_gap": 1e-6})  # fmt: skip
    if res.x is None:
        return Allocation(np.zeros(n, dtype=int), np.zeros(n), 0.0, 0.0, capital, f"infeasible:{res.message}")
    shares = np.round(res.x[:n]).astype(int)
    shares = np.where(ok, shares, 0)
    # exact rupee check after rounding: shares + buy costs <= C (repair by dropping one share of the largest holding)
    while True:
        amt, bc = _spend(shares, price, c)
        if amt + bc <= capital + 1e-9 or shares.sum() == 0:
            break
        j = int(np.argmax(shares * price))
        shares[j] -= 1
    amt, bc = _spend(shares, price, c)
    return Allocation(
        shares, shares * price, bc, amt + bc, capital - amt - bc, "optimal" if res.success else str(res.message)
    )
