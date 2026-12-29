"""The risk report on small invented books whose answers can be worked out by hand."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ideation.agents.facts import Dossier, Section
from ideation.agents.render import section_md
from ideation.portfolio.config import load_costs, load_profiles
from ideation.risk import engine as E
from ideation.risk import stress as S
from ideation.risk.section import grade, limits, risk_section

N = 800
DAYS = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + np.timedelta64(N, "D"))
AS_OF = pd.Timestamp(DAYS[-1]).date()
COSTS = load_costs()
PROFILE = limits(load_profiles(), "balanced")


def levels(returns: np.ndarray) -> np.ndarray:
    """Price levels starting at 100 whose daily returns are ``returns``."""
    return 100 * np.vstack([np.ones(returns.shape[1]), np.cumprod(1 + returns, axis=0)])


def make_base(returns: np.ndarray, groups: list[str], adv: list[float] | None = None) -> SimpleNamespace:
    n = returns.shape[1]
    ids = np.arange(1, n + 1)
    table = pd.DataFrame(
        {
            "symbol": [f"INVENTED{i}" for i in ids],
            "industry_group": groups,
            "mcap": [1000.0 * (n - i + 1) for i in ids],
            "adv20": adv or [50.0] * n,
            "np_ttm": 50.0,
            "roe": np.linspace(5, 30, n),
            "ret_12m": np.linspace(-10, 40, n),
            "vol_1y": np.linspace(15, 45, n),
        },
        index=ids,
    )
    prices = SimpleNamespace(sessions=DAYS, company_ids=ids, tr=levels(returns))
    return SimpleNamespace(as_of=AS_OF, table=table, prices=prices)


def bench_for(seed: int = 1) -> pd.Series:
    """An index from 2008 with one deep old fall, ending on the last session."""
    days = pd.date_range("2008-01-01", AS_OF)
    r = np.random.default_rng(seed).normal(0.0003, 0.008, len(days))
    r[100:150] = -0.015
    return pd.Series(1000 * np.cumprod(1 + r), index=[d.date() for d in days])


def noise(n: int, seed: int = 0, sd: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, sd, (N - 1, n))


def book(weights: dict[int, float], capital: float = 1_000_000) -> E.Book:
    return E.Book("invented", capital, pd.Series(weights, dtype=float))


def render(section: Section) -> str:
    doc = Dossier(0, "BOOK", "Invented book", AS_OF)
    doc.put(section)
    return section_md(section, doc)


def test_uncorrelated_assets_split_variance_by_squared_weighted_volatility() -> None:
    cov = pd.DataFrame(np.diag([0.04, 0.16]), index=[1, 2], columns=[1, 2])
    shares = E.variance_shares(pd.Series({1: 0.5, 2: 0.5}), cov)
    assert shares.tolist() == pytest.approx([0.2, 0.8])


def test_value_at_risk_and_shortfall_on_a_known_series() -> None:
    moves = np.arange(-50, 51) / 1000  # -5.0% to +5.0%, one each
    got = E.loss_estimates(moves, 0.95, daily_sd=0.01, h=4)
    assert got["var"] == pytest.approx(0.045)
    assert got["es"] == pytest.approx(np.mean([0.050, 0.049, 0.048, 0.047, 0.046, 0.045]))
    assert got["normal_var"] == pytest.approx(1.6448536 * 0.02)
    assert got["normal_es"] == pytest.approx(2.0627128 * 0.02)


def test_holding_periods_compound_each_name_before_weighting() -> None:
    filled = pd.DataFrame({1: [0.10, 0.10], 2: [-0.10, -0.10]})
    got = E.book_moves(filled, pd.Series({1: 0.5, 2: 0.3}), 2)
    assert got.tolist() == pytest.approx([0.5 * 0.21 - 0.3 * 0.19])


def test_missing_days_take_the_industry_median_never_zero() -> None:
    r = noise(3)
    r[:, 1] = 0.02  # the only other member of group "a"
    base = make_base(r, ["a", "a", "b"])
    base.prices.tr[:400, 0] = np.nan  # name 1 listed half way
    got = E.book_returns(base, [1])
    assert got.own[1].iloc[:400].isna().all()
    assert got.filled[1].iloc[:399].tolist() == pytest.approx([0.02] * 399)
    assert got.filled[1].iloc[-1] == pytest.approx(r[-1, 0])


def test_a_hole_keeps_the_whole_move_on_the_next_day() -> None:
    got = E.daily_returns(np.array([[100.0], [np.nan], [121.0]]))
    assert np.isnan(got[0, 0]) and got[1, 0] == pytest.approx(0.21)


def test_a_hole_inside_a_history_is_not_counted_twice() -> None:
    levels = np.array([100.0, 100.0, np.nan, np.nan, 121.0])
    own = E.daily_returns(levels[:, None])[:, 0]
    got = E.fill(own, levels, np.full(4, 0.03))
    assert got[1:3].tolist() == pytest.approx([0.03, 0.03])
    assert np.prod(1 + got) == pytest.approx(1.21)


def test_days_before_listing_are_not_netted_off() -> None:
    levels = np.array([np.nan, np.nan, 100.0, 110.0])
    got = E.fill(E.daily_returns(levels[:, None])[:, 0], levels, np.full(3, 0.03))
    assert got.tolist() == pytest.approx([0.03, 0.03, 0.10])


def test_short_history_is_flagged_and_lowers_no_figure_to_zero() -> None:
    base = make_base(noise(3), ["a", "a", "b"])
    base.prices.tr[: N - 190, 0] = np.nan  # 189 returns of its own
    s = risk_section(book({1: 0.3, 3: 0.3}), base, bench_for(), PROFILE, COSTS)
    assert s.get("short_names") == 1
    short = next(t for t in s.tables if t.name == "short")
    assert short.rows[0][0] == "INVENTED1"
    assert short.rows[0][1] == pytest.approx((756 - 189) / 756 * 100)
    assert s.get("cov_days") == 189


def test_worst_windows_do_not_overlap() -> None:
    level = np.full(40, 100.0)
    level[10:] = 80.0  # one crash: several 5-day windows contain it
    level[30:] = 76.0
    got = S.worst_windows(level, 5, n=3)
    assert [round(x, 2) for _, _, x in got] == [-0.2, -0.05]
    assert abs(got[0][0] - got[1][0]) >= 5


def test_old_falls_are_separated_by_recovery_and_end_before_the_panel() -> None:
    level = pd.Series(
        [100, 60, 80, 101, 70, 102, 50], index=pd.date_range("2008-01-01", periods=7, freq="YS"), dtype=float
    )
    got = S.old_falls(level, pd.Timestamp("2012-06-01"))
    assert [round(f[3], 3) for f in got] == [-0.4, -0.307]
    assert got[0][0] == "global financial crisis"  # trough in 2009


def test_drawdown_counts_the_starting_level_as_a_peak() -> None:
    moves = pd.Series([-0.1, -0.1, 0.5], index=pd.date_range("2024-01-01", periods=3))
    fall, peak, trough = E.drawdown(moves)
    assert fall == pytest.approx(-0.19)
    assert (peak, trough) == (moves.index[0], moves.index[1])


def test_clusters_are_connected_components() -> None:
    c = pd.DataFrame(np.eye(4), index=[1, 2, 3, 4], columns=[1, 2, 3, 4])
    for a, b, v in [(1, 2, 0.7), (2, 3, 0.65), (1, 3, 0.1), (3, 4, 0.6)]:
        c.loc[a, b] = c.loc[b, a] = v
    assert E.clusters(c, 0.6) == [[1, 2, 3]]
    assert E.pairs(c)[0] == (1, 2, 0.7)


def test_liquidity_arithmetic() -> None:
    w = pd.Series({1: 0.5, 2: 0.25})
    adv = pd.Series({1: 1.0, 2: 100.0})  # Rs crore a day
    days = E.days_to_sell(w, 1e7, adv, 0.10)  # Rs 50 lakh against Rs 10 lakh a day
    assert days.tolist() == pytest.approx([5.0, 0.025])
    assert E.sold_in_one_day(w, days) == pytest.approx((0.5 / 5 + 0.25) / 0.75)


def test_a_name_that_does_not_trade_is_a_gap_and_counts_as_unsold() -> None:
    base = make_base(noise(2), ["a", "b"], adv=[0.0, 50.0])
    s = risk_section(book({1: 0.4, 2: 0.4}), base, bench_for(), PROFILE, COSTS)
    assert any(g.key == "risk.adv_1" for g in s.gaps)
    assert s.get("sold_1d") == pytest.approx(50.0)


def test_limit_breaches_are_named() -> None:
    base = make_base(noise(2), ["a", "a"])
    s = risk_section(book({1: 0.6, 2: 0.3}), base, bench_for(), PROFILE, COSTS)
    rows = {r[0]: r[3] for r in next(t for t in s.tables if t.name == "limits").rows}
    assert rows["Largest position, cap at this capital"] == "breach"
    assert rows["Largest industry group"] == "breach"
    assert rows["Number of names"] == "breach"
    assert rows["Position against average daily traded value"] == "pass"
    assert s.get("breaches") >= 3
    assert any(c.key == "risk.limits" and c.status == "bad" for c in s.checks)
    assert any(g.key == "risk.limit_turnover" for g in s.gaps)


def test_a_plain_profile_dict_states_the_limits_it_cannot_check() -> None:
    base = make_base(noise(2), ["a", "b"])
    s = risk_section(book({1: 0.5}), base, bench_for(), {"cap": 0.08}, COSTS)
    assert {"risk.limit_sector", "risk.limit_liquidity", "risk.limit_beta"} <= {g.key for g in s.gaps}


def test_tax_days_count_from_the_base_date() -> None:
    base = make_base(noise(1), ["a"])
    s = risk_section(book({1: 0.5}), base, bench_for(), PROFILE, COSTS, bought={1: AS_OF})
    row = next(t for t in s.tables if t.name == "tax").rows[0]
    assert row[1] == AS_OF and row[3] == (row[2] - AS_OF).days > 365


def test_shocks_add_up_and_never_lose_more_than_is_invested() -> None:
    got = dict((k, x) for k, _, x in S.shocks(1.2, 0.5, 0.2, 0.9))
    assert got["market10"] == pytest.approx(0.12)
    assert got["together"] == pytest.approx(0.24 + 0.10 + 0.06)
    assert dict((k, x) for k, _, x in S.shocks(5.0, 0.5, 0.2, 0.9))["together"] == 0.9


@pytest.mark.parametrize("weights", [{}, {1: 1.0}, {1: 0.5}])
def test_empty_and_one_name_books_render(weights: dict[int, float]) -> None:
    s = risk_section(book(weights), make_base(noise(2), ["a", "b"]), bench_for(), PROFILE, COSTS)
    text = render(s)
    assert not re.search(r"\bnan\b|n/a", text)
    assert s.get("names") == len(weights)
    assert any(g.key in ("risk.correlation", "risk.market_risk") for g in s.gaps)


def test_a_book_of_only_new_listings_has_no_covariance_but_still_renders() -> None:
    base = make_base(noise(2), ["a", "b"])
    base.prices.tr[: N - 50, 0] = np.nan
    s = risk_section(book({1: 0.5}), base, bench_for(), PROFILE, COSTS)
    assert any(g.key == "risk.vol" for g in s.gaps)
    assert not re.search(r"\bnan\b", render(s))


@pytest.mark.parametrize("seed", range(6))
def test_shares_sum_to_one_and_the_tail_grows_with_confidence(seed: int) -> None:
    rng = np.random.default_rng(seed)
    r = rng.standard_t(3, (N - 1, 5)) * 0.008 + rng.standard_t(3, (N - 1, 1)) * 0.006
    base = make_base(np.clip(r, -0.3, 0.3), list("aabbc"))
    weights = dict(zip(range(1, 6), rng.dirichlet(np.ones(5)) * 0.95, strict=True))
    s = risk_section(book(weights), base, bench_for(seed), PROFILE, COSTS)
    holdings = next(t for t in s.tables if t.name == "holdings")
    assert sum(r[3] for r in holdings.rows) == pytest.approx(100.0)
    for h in (1, 10):
        assert s.get(f"var99_{h}d") >= s.get(f"var95_{h}d")
        assert s.get(f"es99_{h}d") >= s.get(f"var99_{h}d")
    assert s.lines and len(s.lines) <= 8
    for text in [*s.lines, *(c.text for c in s.checks)]:
        assert not re.search(r"\d", re.sub(r"\{[^}]*\}", "", text)), text


def test_grades_run_both_ways() -> None:
    assert [grade(x, 1.0, 5.0) for x in (1.0, 3.0, 6.0)] == ["good", "neutral", "bad"]
    assert [grade(x, 15.0, 10.0) for x in (20.0, 12.0, 8.0)] == ["good", "neutral", "bad"]
