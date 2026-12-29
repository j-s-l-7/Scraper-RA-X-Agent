# ruff: noqa: E501
import numpy as np
import pytest

from ideation.portfolio import exits as X
from ideation.portfolio import grid as G


def month(n=12, days=6, move=None, p=None):
    path = np.full((days, n), 100.0)
    if move is not None:
        path = path * move
    rank = np.linspace(1, 0.1, n) if p is None else p
    return G.Month(np.arange(n), {("shipped", 0.0): rank}, np.full(n, 0.3), np.ones(n, bool), np.array(["a", "b", "c"] * 4),
                   np.array([0] * 4 + [1] * 4 + [2] * 4), np.full(n, 0.1), path)  # fmt: skip


def book(**kw):
    base = dict(score="shipped", year=0.0, names=6, keep=0.5, sizing="equal", industry=1.0, mix="free", trend=False, stop=False)
    return G.Book(**(base | kw))


def test_grid_is_the_size_the_plan_states():
    assert len(G.books()) == len(set(G.books())) == 10_800


def test_places_add_up():
    for mix in G.GRID["mix"][1:]:
        for n in G.GRID["names"]:
            assert sum(G.places(mix, n)) == n


def test_limits_on_industry_and_size():
    m = month()
    assert list(G.choose(book(), m, set())) == [0, 1, 2, 3, 4, 5]
    ind = G.choose(book(industry=0.34), m, set())
    assert max(np.unique(m.group[ind], return_counts=True)[1]) == 2
    mix = G.choose(book(mix="34/33/33"), m, set())
    assert list(np.bincount(m.size[mix])) == [2, 2, 2]


def test_a_held_name_stays_until_its_rank_falls_under_the_line():
    m = month()
    assert 6 in G.choose(book(keep=0.5), m, {6})
    assert 6 not in G.choose(book(keep=0.9), m, {6})


def test_flat_prices_cost_exactly_the_trades():
    r = G.run(book(), [month(), month()], 0.01)
    assert r[0] == pytest.approx(-0.01)
    assert abs(r[1]) < 1e-3  # nothing to trade; weights drifted back to equal


def test_stop_sells_at_the_next_close_and_not_before_the_fall():
    move = np.ones((6, 12))
    move[2:, 0] = 0.8  # one name gaps through its 10% stop
    move[3:, 0] = 0.7
    move[4:, 0] = 0.2
    none, stop = (G.run(book(stop=s), [month(move=move)], 0.0)[0] for s in (False, True))
    assert none == pytest.approx(-0.8 / 6)
    assert stop == pytest.approx(-0.3 / 6, abs=1e-3)


def test_the_best_of_many_random_books_is_not_called_a_find():
    rng = np.random.default_rng(0)
    p = G.best_of_all(rng.normal(0, 0.05, (300, 120)), G.draws(120, 1000))
    assert p.min() > 0.05


def test_exit_rules_sell_the_session_after_the_trigger():
    px = np.array([[100.0], [85.0], [70.0], [70.0]])
    ret, early = X.outcome(px, np.ones(4), np.array([0.2]), X.Rule("s", 0.10))
    assert early[0] and ret[0] == pytest.approx(0.7 * (1 + X.RF) ** (1 / 252) - 1)
