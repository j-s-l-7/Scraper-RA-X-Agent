# ruff: noqa: E501
"""The replay's inputs on the real frozen snapshot, and storage inside a rolled-back transaction. No performance is asserted
or printed."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ideation import backtest_cli as cli
from ideation.config import Settings, load_methodology
from ideation.db.writer import Writer
from ideation.pit.contract import PitStore
from ideation.portfolio import backtest as bt
from ideation.portfolio import render
from ideation.portfolio.config import load_costs, load_profiles
from ideation.portfolio.persist import latest_pick_backtest
from ideation.predict.reference import research_outputs
from tests.unit.test_portfolio_backtest import world

CFG, COSTS = load_profiles(), load_costs()
FEW = {**CFG, "backtest": {**CFG["backtest"], "anchors": [2020, 2021], "null_draws": 5, "bootstrap_draws": 50}}


def test_month_end_marks_chain_to_the_stored_one_year_labels(settings: Settings) -> None:
    with Writer.from_settings(settings).connect() as conn:
        snap, out = research_outputs(conn, settings.data_dir)
    store = PitStore(settings.data_dir / "snapshots" / snap)
    anchors = [date(2020, 6, 30), date(2021, 6, 30)]
    members = pd.read_parquet(out / "universe_member.parquet", filters=[("anchor", "in", anchors)])
    outs = cli.outcomes(store, members, anchors)
    lab = pd.read_parquet(out / "labels.parquet", filters=[("anchor", "in", anchors), ("horizon", "==", "1Y")])
    for o in outs:
        assert len(o.months) == 12
        stored = lab[lab["anchor"] == o.anchor].merge(members[members["anchor"] == o.anchor][["security_id", "company_id", "in_u_score"]])
        stored = stored[stored["in_u_score"]].set_index("company_id")["ret_total"]
        got = o.growth.loc[o.months[-1]] - 1
        assert np.allclose(got.sort_index(), stored.sort_index(), atol=1e-9)
    assert outs[0].months[-1] == anchors[1]
    assert outs[0].swap == outs[1].entry == date(2021, 7, 1)


def test_load_builds_live_shaped_decisions(settings: Settings) -> None:
    with Writer.from_settings(settings).connect() as conn:
        data = cli.load(conn, settings, FEW, load_methodology().data["ideas"], marks=False)
    first, second = data["decisions"]
    assert (first.ic_raw, first.ic_from) == (CFG["bl"]["ic_fallback"], [])
    assert second.ic_from == ["2020-06-30"]
    for d, ret in zip(data["decisions"], data["returns"], strict=True):
        assert len(d.ideas) == 25
        assert set(d.ideas) <= set(d.shortlist) <= set(d.pool.index)
        assert d.rets.index.max() <= d.anchor
        assert set(d.pool.index) <= set(ret.index)


@pytest.fixture(scope="module")
def synthetic() -> dict:
    dec, outs = world("shuffled")
    ret = [o.growth.loc[o.months[-1]] - 1 for o in outs]
    return {"decisions": dec, "outcomes": outs, "returns": ret, "n500_1y": [0.1] * len(dec), "level": lambda d: 100 + (d - date(2020, 1, 1)).days / 10}  # fmt: skip


def test_rows_round_trip_and_reports_quote_the_summary(settings: Settings, synthetic: dict, tmp_path) -> None:
    res = cli.run_portfolio(synthetic, FEW, COSTS)
    tiers = [{"capital": c, "result": bt.pick_replay(synthetic["decisions"], synthetic["returns"], synthetic["n500_1y"], c, FEW, COSTS)} for c in cli.PICK_CAPITALS]  # fmt: skip
    meta = {"snap": "s", "trial_id": 1, "run_id": 1}
    lo, hi = synthetic["decisions"][0].anchor, bt.LAST_DATE
    with Writer.from_settings(settings).connect() as conn, conn.transaction(force_rollback=True):
        ids = cli.store_portfolio(conn, 1, res, FEW["backtest"], tmp_path / "p.md")
        assert len(ids) == 6
        row = conn.execute("select summary, config, disclosures from ideation.backtest where backtest_id = %s", (ids[0],)).fetchone()  # fmt: skip
        n = conn.execute("select count(*) from ideation.backtest_period where backtest_id = %s", (ids[0],)).fetchone()[0]
        assert n == 48
        cli.store_pick(conn, 1, tiers, FEW["backtest"], lo, hi, tmp_path / "k.md")
        live = latest_pick_backtest(conn, 5_000)
    assert row[1]["capital"] == 10_000
    assert len(row[2]) == len(cli.DISCLOSURES)
    text = cli.render_portfolio(res, FEW, meta, "")
    assert cli._metric_row("balanced Rs 10,000", row[0]["book"])[1] in text
    assert (live["n_anchors"], live["n_outcomes"]) == (4, live["result"]["top"]["n"])
    assert [live[k] for k in ("median", "p_lt_m20")] == [live["result"]["top"][k] for k in ("median", "p_lt_m20")]
    page = render.render_pick({"rows": [], "concentration_warning": "", "backtest": live}, {**meta, "capital": 5_000, "as_of": lo, "predict_run": 1, "snap_id": "s"})  # fmt: skip
    assert f"Replayed at 4 counted June anchors; the figures rest on {live['n_outcomes']} outcomes" in page
    assert f"| Rs 5,000 | Rule's top 10 per anchor | {live['result']['top']['n']} |" in cli.render_pick(tiers, FEW, meta, "")
