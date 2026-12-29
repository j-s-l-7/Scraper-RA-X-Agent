# ruff: noqa: E501
"""No price after an anchor may reach that anchor's book: the loader and the live rule on a synthetic snapshot whose future
is blanked, shuffled or inflated."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ideation import backtest_cli as cli
from ideation.portfolio import backtest as bt
from ideation.portfolio.config import load_costs, load_profiles, profile
from tests.unit.p3_store import GROUPS, A, make_store

CFG, COSTS = load_profiles(), load_costs()
IDEAS = {"top_n": 10, "max_per_group": 5, "min_mcap_cr": 500, "min_adv_cr": 0.1, "min_price": 1, "min_feat_complete": 0.6, "series": ["EQ"]}  # fmt: skip
SMALL = {**CFG, "optimiser": {**CFG["optimiser"], "candidates_neutral_top": 25}}


def _stored(n: int = 40) -> tuple[pd.DataFrame, ...]:
    """Frozen research outputs at the anchor: they exist before the replay and do not depend on later prices."""
    rng, sid = np.random.default_rng(5), [c * 10 for c in range(1, n + 1)]
    preds = pd.DataFrame({"security_id": sid, "p": (rng.permutation(n) + 0.5) / n})
    members = pd.DataFrame({"security_id": sid, "symbol": [f"S{s}" for s in sid], "company_id": range(1, n + 1), "mcap_flag": False,
                            "mcap_pit_cr": rng.uniform(600, 9000, n), "adv63_lakh": rng.uniform(40, 60, n), "feature_complete": 1.0})  # fmt: skip
    fund = pd.DataFrame({"security_id": sid, "industry_group": [GROUPS[i % 4] for i in range(n)], "layout": "standard", "c_i": 1.0,
                         "nd_ebitda": 1.0, "cfo_np": 1.0})  # fmt: skip
    tech = pd.DataFrame({"security_id": sid, "beta_252": rng.uniform(0.7, 1.3, n), "rvol_63": rng.uniform(0.2, 0.4, n),
                         "idio_vol": rng.uniform(0.2, 0.4, n), "prom_chg_1y": 0.0})  # fmt: skip
    return preds, members, fund, tech


def _book(store: object, anchor: date) -> pd.Series:
    view = store.as_of(anchor, record=False)  # type: ignore[attr-defined]
    d = cli.live_columns(view, *_stored())
    dec = cli.decision(view, anchor, d, (0.03, []), SMALL, IDEAS)
    old = pd.Series(8000.0, index=dec.pool.index[:12])  # a previous book, so the turnover search runs as well
    amounts, _ = bt.bl_weigher([dec], 1e5, profile(CFG, "balanced"), SMALL, COSTS, views=True)(0, old)
    return amounts


@pytest.mark.parametrize("mode", ["nan", "shuffle", "inflate"])
def test_later_prices_leave_the_book_identical(tmp_path: Path, mode: str) -> None:
    store = make_store(tmp_path)
    clean = _book(store, A)
    assert len(clean) > 5
    pd.testing.assert_series_equal(clean, _book(store.poison_after(A, mode), A), check_exact=True)  # type: ignore[arg-type]


def test_visible_prices_do_change_the_book(tmp_path: Path) -> None:
    """The control: same stored predictions and features, other visible prices. Without it the test above would also pass if
    prices were never read."""
    store = make_store(tmp_path)
    assert not _book(store, A).equals(_book(store, date(2019, 5, 31)))


def test_the_next_book_sees_the_old_one_marked_at_the_anchor_only() -> None:
    """Moving the prices of the swap session (after the anchor) must not change what the next decision receives."""
    d = [date(2021, 6, 30), date(2021, 7, 1), date(2022, 6, 30)]
    seen = []
    for swap_value in (1.0, 9.0):
        o1 = bt.Outcome(date(2020, 6, 30), date(2020, 7, 1), d[:1], d[1], pd.DataFrame({1: [1.5, swap_value]}, index=d[:2]), [1])  # fmt: skip
        o2 = bt.Outcome(d[0], d[1], d[2:], None, pd.DataFrame({1: [1.0]}, index=d[2:]), [1])

        def weigh(j: int, old: pd.Series | None) -> tuple[pd.Series, dict]:
            if j:
                seen.append(old)
            return pd.Series({1: 60.0}), {}

        bt.walk([o1, o2], weigh, 100, None)
    pd.testing.assert_series_equal(seen[0], seen[1], check_exact=True)
