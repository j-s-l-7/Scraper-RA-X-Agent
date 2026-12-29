# ruff: noqa: E501
"""Accounting, turnover cap, nulls, statistics and the planted-signal check of the portfolio/pick replay (synthetic data)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ideation.portfolio import alloc
from ideation.portfolio import backtest as bt
from ideation.portfolio import costs as cm
from ideation.portfolio.config import load_costs, load_profiles, profile
from ideation.report.portfolio import buy_rate

CFG, COSTS = load_profiles(), load_costs()
YEARS = (2020, 2021, 2022, 2023)
N = 90


def world(signal: str, seed: int = 3) -> tuple[list[bt.Decision], list[bt.Outcome]]:
    """Ninety names whose yearly return is common noise plus a name effect. ``signal``: 'perfect' ranks by the coming
    return, 'shuffled' by a random permutation of it."""
    rng = np.random.default_rng(seed)
    beta, vol = rng.uniform(0.7, 1.3, N), rng.uniform(0.25, 0.45, N)
    price = rng.uniform(50, 1500, N)
    ids = pd.Index(range(100, 100 + N))
    dec, out = [], []
    for y in YEARS:
        a = date(y, 6, 30)
        months = [date(y + (m > 12), (m - 1) % 12 + 1, 28) for m in range(7, 18)] + [date(y + 1, 6, 30)]
        swap = date(y + 1, 7, 1) if y != YEARS[-1] else None
        year_ret = 0.10 + rng.normal(0, 0.30, N)
        steps = np.outer(np.arange(1, 13) / 12, np.log1p(np.clip(year_ret, -0.8, None))) + rng.normal(0, 0.03, (12, N))
        steps[-1] = np.log1p(np.clip(year_ret, -0.8, None))
        growth = pd.DataFrame(np.exp(steps), index=months, columns=ids)
        if swap:
            growth.loc[swap] = growth.iloc[-1] * 1.001
        score = pd.Series(year_ret, index=ids).rank(pct=True) * 0.98
        if signal == "shuffled":
            score = pd.Series(rng.permutation(score.to_numpy()), index=ids)
        pool = pd.DataFrame({
            "symbol": [f"S{i}" for i in ids], "group": [f"G{i % 9}" for i in ids], "price": price * rng.uniform(0.9, 1.1, N),
            "adv20_cr": 50.0, "beta": beta, "vol": vol, "neutral_p": score, "p_raw": score, "c_conf": 1.0, "band_sd": 0.4,
            "security_id": ids, "ood": False, "flags": [[] for _ in ids],
        }, index=ids)  # fmt: skip
        market = rng.normal(0, 0.01, 260)
        noise = rng.normal(0, 1, (260, N)) * vol / np.sqrt(252)
        rets = pd.DataFrame(market[:, None] * beta + noise, columns=ids)
        short = [int(i) for i in score.sort_values(ascending=False).index[:40]]
        # the same confident coefficient for both signals: only the information in the ranks differs
        dec.append(bt.Decision(a, pool, short, short[:25], rets, 0.9, []))
        out.append(bt.Outcome(a, a + timedelta(days=1), months, swap, growth, list(ids)))
    return dec, out


@pytest.fixture(scope="module")
def shuffled() -> tuple[list[bt.Decision], list[bt.Outcome]]:
    return world("shuffled")


def _run(w: tuple, capital: float, *, views: bool = True) -> bt.Walk:
    return bt.walk(w[1], bt.bl_weigher(w[0], capital, profile(CFG, "balanced"), CFG, COSTS, views=views), capital, COSTS)


# ── accounting ──────────────────────────────────────────────────────────────────────────────────────────────────
def test_settle_charges_only_the_increments() -> None:
    old, new = pd.Series({1: 4000.0, 2: 3000.0, 3: 2000.0}), pd.Series({1: 5000.0, 2: 3000.0, 4: 1500.0})
    t = bt.settle(old, new, 10_000, COSTS)
    want = cm.buy_cost(1000, COSTS) + cm.buy_cost(1500, COSTS) + cm.sell_cost(2000, COSTS)
    assert (t.bought, t.sold, t.turnover) == (2500, 2000, 0.25)
    assert t.cost == pytest.approx(want)


@pytest.mark.parametrize("capital", [10_000, 100_000])
def test_costs_and_budget_add_up_to_the_rupee(shuffled: tuple, capital: int) -> None:
    dec, outs = shuffled
    weigh, books = bt.bl_weigher(dec, capital, profile(CFG, "balanced"), CFG, COSTS, views=True), []

    def spy(j: int, old: pd.Series | None) -> tuple[pd.Series, dict]:
        new, info = weigh(j, old)
        books.append((old, new))
        return new, info

    w = bt.walk(outs, spy, capital, COSTS)
    for j, (row, (old, new)) in enumerate(zip(w.rows, books, strict=True)):
        shares = new / dec[j].pool.loc[new.index, "price"]
        assert np.allclose(shares, shares.round())
        delta = new.sub(0 if old is None else old, fill_value=0).fillna(0)
        cost = sum(cm.buy_cost(x, COSTS) for x in delta[delta > bt.PAISA]) + sum(cm.sell_cost(-x, COSTS) for x in delta[delta < -bt.PAISA])
        assert row["cost"] == pytest.approx(cost)
        assert new.sum() + row["cash"] + cost == pytest.approx(capital, abs=0.01)
        assert row["cash"] >= 0


def test_walk_by_hand() -> None:
    """Two years, one stock each, no costs: the old stock's swap-day move belongs to the old book, and cash stays idle."""
    d = [date(2020, 7, 31), date(2021, 6, 30), date(2021, 7, 1), date(2021, 7, 30), date(2022, 6, 30)]
    o1 = bt.Outcome(date(2020, 6, 30), date(2020, 7, 1), d[:2], d[2], pd.DataFrame({1: [1.1, 1.2, 1.5]}, index=d[:3]), [1])
    o2 = bt.Outcome(date(2021, 6, 30), d[2], d[3:], None, pd.DataFrame({2: [2.0, 1.0]}, index=d[3:]), [2])
    w = bt.walk([o1, o2], lambda j, _old: (pd.Series({j + 1: 50.0}), {}), 100, None)
    level = (1 + w.monthly["net"]).cumprod()
    # half invested: 1.05, 1.10, then 1.25 on the swap day times 1.5, then 1.25
    assert level.tolist() == pytest.approx([1.05, 1.10, 1.25 * 1.5, 1.25])
    assert w.rows[1]["sold"] == pytest.approx(100 * 0.6 / 1.1)  # the old book is marked at the anchor, not on the swap day


def test_costs_lower_the_net_return_by_the_trades(shuffled: tuple) -> None:
    _, outs = shuffled
    w = bt.walk(outs[:1], lambda _j, _old: (pd.Series({100: 5000.0}), {}), 10_000, COSTS)
    end = 5000 * outs[0].growth.loc[outs[0].months[-1], 100]
    net = 5000 - cm.buy_cost(5000, COSTS) + end
    assert (1 + w.monthly["gross"]).prod() == pytest.approx((5000 + end) / 1e4)
    sold = cm.sell_cost(end * 1e4 / net, COSTS) / 1e4
    assert (1 + w.monthly["net"]).prod() == pytest.approx(net / 1e4 * (1 - sold))


# ── turnover cap ────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("capital", [100_000, 1_000_000])
def test_turnover_cap_holds_against_the_drifted_book(shuffled: tuple, capital: int) -> None:
    rows = _run(shuffled, capital).rows[1:]
    cap = CFG["optimiser"]["turnover_cap"]
    assert any(r["turnover_live_rule"] > cap for r in rows)  # otherwise the test proves nothing
    assert all(r["turnover"] <= cap for r in rows)
    assert all(r["cap_met"] for r in rows)


def test_penalty_search_returns_the_smallest_tested_pass_or_the_least_turnover() -> None:
    hit = bt._smallest_passing(lambda m: (1 / m, m, {}), (1.0, 1.0, {}), 0.3)
    assert hit[0] <= 0.3
    assert hit[1] < 4  # doubling alone would stop at 4
    assert bt._smallest_passing(lambda m: (0.9 if m == 8 else 0.95, m, {}), (1.0, 1.0, {}), 0.6)[1] == 8


# ── nulls and intervals ─────────────────────────────────────────────────────────────────────────────────────────
def test_random_books_are_reproducible_and_shaped_like_the_model(shuffled: tuple) -> None:
    dec, outs = shuffled
    prof, shape = profile(CFG, "balanced"), [(20, 0), (20, 9), (18, 8), (20, 10)]
    a, b, c = (bt.random_books(dec, outs, shape, 1e6, prof, CFG, COSTS, draws=4, seed=s) for s in (7, 7, 8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    w = bt.walk(outs, bt.random_weigher(dec, shape, 1e6, prof, CFG, COSTS, np.random.default_rng(1)), 1e6, COSTS)
    assert [r["names"] for r in w.rows] == [20, 20, 18, 20]
    assert all(r["carried"] >= s[1] for r, s in zip(w.rows, shape, strict=True))


def test_equal_lots_stay_in_budget_and_close_to_the_integer_programme() -> None:
    rng = np.random.default_rng(0)
    ticket, cap, capital, n = cm.min_ticket(COSTS), 0.08, 1e5, 20
    for _ in range(5):
        price = rng.uniform(50, 1500, n)
        lo, hi = bt.lot_bounds(price, capital, cap, ticket)
        shares = bt.equal_lots(price, capital, lo, hi, buy_rate(COSTS))
        spent = float((shares * price).sum()) * (1 + buy_rate(COSTS))
        assert spent <= capital
        assert ((shares == 0) | ((shares >= lo) & (shares <= hi))).all()
        exact = alloc.allocate(np.full(n, 1 / n), price, capital, cap, COSTS)
        miss = lambda s, p=price: np.abs(s * p - capital / n).sum()  # noqa: E731
        assert miss(shares) <= miss(exact.shares) + 0.04 * capital


def test_intervals_are_reproducible_and_paired() -> None:
    r = pd.Series(np.random.default_rng(1).normal(0.01, 0.05, 60))
    a, b = (bt.Resampler.build(60, 3, 500, 7) for _ in range(2))
    assert a.ci(bt.cagr, r) == b.ci(bt.cagr, r)
    d = a.cagr_diff(r, r)  # the same series resampled together never differs from itself
    assert d == {"diff": 0.0, "ci90": [0.0, 0.0], "p_gt0": 0.0}


# ── signal ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _versus_no_view_and_chance(w: tuple) -> tuple[float, float]:
    book, base = _run(w, 1_000_000), _run(w, 1_000_000, views=False)
    shape = [(r["names"], r["carried"]) for r in book.rows]
    null = bt.random_books(*w, shape, 1e6, profile(CFG, "balanced"), CFG, COSTS, draws=40, seed=7)
    gap = bt.cagr(book.monthly["net"].to_numpy()) - bt.cagr(base.monthly["net"].to_numpy())
    return float(gap), bt.null_position(book.monthly["net"], null, 0.07)["cagr"]["pct"]


def test_planted_signal_beats_the_no_view_book_and_a_shuffled_one_does_not() -> None:
    gap, pct = _versus_no_view_and_chance(world("perfect"))
    assert gap > 0.10
    assert pct == 100
    noise = np.array([_versus_no_view_and_chance(world("shuffled", seed)) for seed in (3, 4, 5)])
    assert abs(noise[:, 0].mean()) < 0.03
    assert 20 < noise[:, 1].mean() < 80


def test_ic_uses_only_finished_earlier_outcomes() -> None:
    a = [date(2020, 6, 30), date(2021, 6, 30), date(2022, 6, 30)]
    p = np.linspace(0, 1, 40)
    oos = pd.concat([pd.DataFrame({"anchor": pd.Timestamp(d), "p": p, "excess_univ_med": s * p}) for d, s in zip(a, (1, -1, 1), strict=True)])
    ends = {a[0]: a[1], a[1]: a[2], a[2]: date(2023, 6, 30)}
    assert bt.ic_at(oos, a[0], ends, 0.03) == (0.03, [])
    assert bt.ic_at(oos, a[1], ends, 0.03) == (pytest.approx(1.0), ["2020-06-30"])
    assert bt.ic_at(oos, a[2], ends, 0.03)[0] == pytest.approx(0.0)
    assert bt.ic_at(oos, a[1], {**ends, a[0]: date(2021, 7, 1)}, 0.03) == (0.03, [])  # ends a day too late


def test_marks_in_the_sealed_holdout_are_refused() -> None:
    late = date(2025, 7, 1)
    with pytest.raises(ValueError, match="sealed holdout"):
        bt.Outcome(date(2024, 6, 28), date(2024, 7, 1), [late], None, pd.DataFrame({1: [1.0]}, index=[late]), [1])


# ── metrics ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_metrics_match_a_hand_computed_series() -> None:
    idx = range(4)
    net = pd.Series([0.10, -0.10, 0.20, 0.00], index=idx)
    n500, ew = pd.Series([0.05, -0.05, 0.10, 0.00], index=idx), pd.Series([0.0, 0.0, 0.10, 0.0], index=idx)
    w = bt.Walk(pd.DataFrame({"net": net, "gross": net + 0.01}), [{"turnover": None}, {"turnover": 0.4}, {"turnover": 0.6}])
    m = bt.book_stats(w, n500, ew, 0.0, bt.Resampler.build(4, 3, 50, 7))
    sd = np.sqrt((0.05**2 + 0.15**2 + 0.15**2 + 0.05**2) / 3)
    assert m["cagr"] == pytest.approx((1.1 * 0.9 * 1.2) ** 3 - 1)
    assert m["vol"] == pytest.approx(sd * np.sqrt(12))
    assert m["sharpe"] == pytest.approx(0.05 / sd * np.sqrt(12))
    assert m["sortino"] == pytest.approx(0.05 / 0.05 * np.sqrt(12))  # downside: sqrt(0.1^2 / 4)
    assert m["beta"] == pytest.approx(2.0)
    assert m["treynor"] == pytest.approx(0.05 * 12 / 2)
    assert m["ir_n500"] == pytest.approx(0.025 / (sd / 2) * np.sqrt(12))
    assert m["max_dd"] == pytest.approx(-0.10)
    assert m["turnover"] == pytest.approx(0.5)
    assert m["cost_drag"] == pytest.approx((1.11 * 0.91 * 1.21 * 1.01) ** 3 - (1.1 * 0.9 * 1.2) ** 3)
    assert m["m2"] == pytest.approx(m["sharpe"] * n500.std(ddof=1) * np.sqrt(12))


# ── pick ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_pick_net_return_by_hand() -> None:
    paid = 2 * 400.0
    want = (paid * 1.1 - cm.sell_cost(paid * 1.1, COSTS)) / (paid + cm.buy_cost(paid, COSTS)) - 1
    assert bt.net_return(400, 1000, 0.1, COSTS) == pytest.approx(want)
    assert bt.net_return(400, 1000, -1.0, COSTS) == -1.0  # a wiped-out holding has nothing left to sell


def test_pick_replay_uses_ideas_above_the_threshold_and_reports_sizes(shuffled: tuple) -> None:
    dec, outs = shuffled
    ret = [o.growth.loc[o.months[-1]] - 1 for o in outs]
    r = bt.pick_replay(dec, ret, [0.1] * 4, 10_000, CFG, COSTS, top=5)
    assert r == bt.pick_replay(dec, ret, [0.1] * 4, 10_000, CFG, COSTS, top=5)
    assert (r["picks"]["n"], r["top"]["n"], r["null"]["n"]) == (4, 20, 4 * CFG["backtest"]["null_draws"])
    ranked = bt.ranked_picks(dec[0], 10_000, CFG, COSTS)
    assert set(ranked.index) <= set(dec[0].ideas)
    assert (dec[0].pool.loc[ranked.index, "p_raw"] >= CFG["backtest"]["pick_eligible_p"]).all()
    flagged = dec[0].pool.copy()
    flagged.at[ranked.index[0], "flags"] = ["high_leverage_p90"]
    d = bt.Decision(dec[0].anchor, flagged, dec[0].shortlist, dec[0].ideas, dec[0].rets, 0.0, [])
    assert ranked.index[0] not in bt.ranked_picks(d, 10_000, CFG, COSTS).index
    assert ranked.index[0] not in bt.chance_pool(d, 10_000, CFG, COSTS).index
