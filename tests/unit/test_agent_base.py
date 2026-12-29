"""The research base: canonical lines, one basis per company, price levels, and the metrics table."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ideation.agents import lines as L
from ideation.agents import prices as P
from ideation.agents import universe as U
from ideation.agents.facts import UNITS
from ideation.agents.feature_names import NAMES
from ideation.config import REPO_ROOT, get_settings
from ideation.features.registry import load_registry
from ideation.predict.params import params_table
from ideation.predict.score import Scored
from ideation.regime.store import write_state

FY = [date(y, 3, 31) for y in range(2016, 2027)]
QE = [d.date() for d in pd.date_range("2023-09-30", "2026-09-30", freq="QE")]


def rows(cid: int, kind: str, ends: list[date], **cols: list[float]) -> pd.DataFrame:
    return pd.DataFrame([(cid, kind, a, e, float(v)) for a, vs in cols.items() for e, v in zip(ends, vs, strict=True)],
                        columns=["company_id", "kind", "alias", "period_end", "value"])  # fmt: skip


# ── lines ───────────────────────────────────────────────────────────────────────────────────────────────────────
CATALOGUE = pd.DataFrame(
    [(1, "profit-loss", None, "Sales"), (2, "profit-loss", None, "Revenue"), (3, "profit-loss", None, "Net Profit"),
     (4, "balance-sheet", None, "Equity Capital"), (5, "quarters", None, "Net Profit"),
     (6, "balance-sheet", "Borrowings", "Lease Liabilities"), (7, "profit-loss", "Net Profit", "Profit for PE")],
    columns=["metric_id", "section", "parent", "name"],
)  # fmt: skip


def test_metric_map_uses_section_parent_and_order() -> None:
    m = L.metric_map(CATALOGUE).set_index("metric_id")
    assert m.loc[1, ["kind", "alias", "rank"]].tolist() == ["A", "rev", 0]
    assert m.loc[2, ["kind", "alias", "rank"]].tolist() == ["A", "rev", 1]
    assert m.loc[5, "kind"] == "Q"
    assert m.loc[6, "alias"] == "lease"
    assert m.loc[7, "alias"] == "np_pe"


def raw(*recs: tuple[int, int, str, date, float]) -> pd.DataFrame:
    return pd.DataFrame(recs, columns=["company_id", "metric_id", "period_type", "period_end", "value"])


def test_canonical_prefers_the_first_name_and_keeps_only_balance_rows_of_half_years() -> None:
    f = raw((9, 1, "A", FY[-1], 100.0), (9, 2, "A", FY[-1], 999.0), (9, 3, "A", FY[-1], 10.0),
            (9, 3, "H", QE[-1], 6.0), (9, 4, "H", QE[-1], 5.0), (9, 4, "A", FY[-1], 4.0),
            (9, 4, "H", FY[-1], 77.0), (9, 5, "Q", QE[-1], 3.0))  # fmt: skip
    c = L.canonical(f, L.metric_map(CATALOGUE))
    a = L.frame(c, "A")
    assert a.at[FY[-1], "rev"] == 100.0
    assert a.at[FY[-1], "eqcap"] == 4.0, "a real annual row beats a mistyped half-year one"
    assert np.isnan(a.at[QE[-1], "np"]), "a half-year profit is never an annual profit"
    fy, interim = L.annual_frame(c)
    assert list(fy.index) == [FY[-1]]
    assert interim is not None
    assert (interim.name, interim["eqcap"]) == (QE[-1], 5.0)
    assert L.frame(c, "Q").at[QE[-1], "np"] == 3.0


def test_a_balance_sheet_mistyped_as_half_year_still_belongs_to_its_fiscal_year() -> None:
    c = L.canonical(raw((9, 3, "A", FY[-1], 10.0), (9, 4, "H", FY[-1], 4.0)), L.metric_map(CATALOGUE))
    fy, interim = L.annual_frame(c)
    assert fy.at[FY[-1], "eqcap"] == 4.0
    assert interim is None


def cover(*recs: tuple[int, str, str, date, int]) -> pd.DataFrame:
    return pd.DataFrame(recs, columns=["company_id", "basis", "period_type", "last_end", "n"])


@pytest.mark.parametrize(
    ("recs", "want"),
    [
        ([("C", "A", FY[-1], 5), ("S", "A", FY[-1], 5), ("C", "Q", QE[-1], 8), ("S", "Q", QE[-1], 8)], ("C", "C")),
        ([("C", "A", FY[-1], 1), ("S", "A", FY[-1], 5), ("C", "Q", QE[-1], 8), ("S", "Q", QE[-1], 8)], ("S", "S")),
        ([("C", "A", FY[-2], 5), ("S", "A", FY[-1], 5), ("C", "Q", QE[-2], 8), ("S", "Q", QE[-1], 8)], ("S", "S")),
        ([("S", "A", FY[-1], 5), ("S", "Q", QE[-1], 8)], ("S", "S")),
        ([("C", "A", FY[-1], 5), ("S", "A", FY[-1], 5), ("S", "Q", QE[-1], 8)], ("C", "S")),
        ([("C", "Q", QE[-1], 3)], ("C", "C")),
    ],
)
def test_choose_basis(recs: list, want: tuple[str, str]) -> None:
    got = L.choose_basis(cover(*[(1, *r) for r in recs])).iloc[0]
    assert (got["basis_a"], got["basis_q"]) == want


def test_fill_from_never_replaces() -> None:
    have, other = rows(1, "Q", QE[-2:], gnpa=[1.0, 2.0]), rows(1, "Q", QE[-3:], gnpa=[7.0, 8.0, 9.0])
    got = L.frame(L.fill_from(have, other), "Q")["gnpa"]
    assert got.tolist() == [7.0, 1.0, 2.0]


# ── prices ──────────────────────────────────────────────────────────────────────────────────────────────────────
DAYS = np.arange(np.datetime64("2026-12-01"), np.datetime64("2026-12-11"))


def panel(px: np.ndarray, company_ids: list[int]) -> P.Prices:
    days = np.datetime64("2026-12-24") - np.arange(len(px))[::-1].astype("timedelta64[D]")
    ids = np.array(company_ids)
    return P.Prices(date(2026, 12, 24), days, ids, ids * 10, px, px, px, np.ones_like(px), np.full_like(px, 40.0))


def test_split_level_changes_only_the_days_before() -> None:
    raw_close = np.array([100.0] * 5 + [50.0] * 5)[:, None]
    fac = pd.DataFrame(
        {"security_id": [70, 71], "eff_date": [date(2026, 12, 6), date(2026, 12, 6)], "factor": [0.5, 0.1]}
    )
    assert P.split_level(raw_close, DAYS, np.array([70]), fac)[:, 0].tolist() == [50.0] * 10


def test_prices_round_trip_and_missing_company(tmp_path) -> None:
    px = np.array([[10.0, 1.0], [np.nan, 2.0], [12.0, 3.0]])
    p = panel(px, [5, 6])
    p.save(tmp_path)
    q = P.Prices.load(tmp_path)
    assert q.anchor == p.anchor
    assert q.of(5).tolist() == [10.0, 12.0], "missing days are left out"
    assert q.of(99).empty


def test_main_security_is_the_one_traded_most() -> None:
    sec = pd.DataFrame({"security_id": [1, 2, 2], "company_id": [7, 7, 7], "valid_from": [date(2020, 1, 1)] * 3})
    m = P.main_security(sec, np.array([1, 2]), np.array([[1.0, 9.0]]))
    assert m[["company_id", "security_id"]].to_numpy().tolist() == [[7, 2]]


def test_market_value_moves_the_page_value_to_the_anchor_close() -> None:
    p = panel(np.array([[100.0, 100.0], [110.0, 110.0], [121.0, 121.0]]), [1, 2])
    snap = pd.DataFrame({"company_id": [1, 2], "as_of": [date(2026, 12, 23), date(2026, 12, 28)],
                         "market_cap_cr": [1100.0, 2420.0], "price": [999.0, 242.0]})  # fmt: skip
    got = U.market_value(snap, p, np.array([1, 2, 3]))
    assert got[1] == pytest.approx(1210.0), "page read on the 23rd at 110, anchor close 121"
    assert got[2] == pytest.approx(1210.0), "page read after the anchor at 242, anchor close 121"
    assert np.isnan(got[3])


# ── the table ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_ratios_without_meaning_are_absent() -> None:
    a = np.array([10.0, 10.0, 10.0])
    assert np.isnan(U.ratio(a, np.array([0.0, -5.0, np.nan]))).all()
    assert np.isnan(U.growth(np.array([5.0]), np.array([-5.0])))[0]
    assert U.growth(np.array([-5.0]), np.array([10.0]))[0] == -150.0
    assert np.isnan(U.cagr(np.array([-1.0]), np.array([5.0]), 3))[0]
    assert U.cagr(np.array([8.0]), np.array([1.0]), 3)[0] == pytest.approx(100.0)


def test_a_missing_quarter_breaks_sums_and_year_on_year() -> None:
    ends = [e for e in QE if e != QE[-3]]
    q = U.Cube(rows(1, "Q", ends, np=[1.0] * 12, rev=[10.0] * 12), "Q", np.array([1]), 13, 3)
    assert np.isnan(q.total("np", 0, 4))[0]
    assert np.isnan(q.at("rev", 4))[0]
    assert q.at("rev", 1)[0] == 10.0


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    n = len(QE)
    maker = [
        rows(1, "A", FY, rev=[100.0 * 1.1**i for i in range(11)], ebitda=[20.0 * 1.1**i for i in range(11)],
             np=[10.0] * 11, eqcap=[10.0] * 11, reserves=[90.0] * 11, debt=[50.0] * 11, cash=[20.0] * 11,
             ta=[200.0] * 11, cfo=[12.0] * 11, fcf=[8.0] * 11, oi=[3.0] * 11, exc=[1.0] * 11, pbt=[14.0] * 11),
        rows(1, "Q", QE, rev=[25.0] * (n - 1) + [30.0], ebitda=[5.0] * n, np=[3.0] * n, np_own=[2.5] * n,
             np_pe=[2.5] * (n - 1) + [2.0], pbt=[4.0] * n, int=[1.0] * n),
    ]  # fmt: skip
    bank = [
        rows(2, "A", FY, rev=[80.0] * 11, fin_profit=[5.0] * 11, ebitda=[9.0] * 11, np=[10.0] * 11, eqcap=[10.0] * 11,
             reserves=[90.0] * 11, ta=[1000.0] * 11, deposits=[700.0] * 10 + [770.0]),
        rows(2, "Q", QE, rev=[20.0] * n, fin_profit=[1.0] * n, np=[2.5] * n, gnpa=[2.0] * (n - 1) + [1.5]),
    ]  # fmt: skip
    info = pd.DataFrame({"company_id": [1, 2], "symbol": ["MAKER", "BANK"], "name": ["Maker", "Bank"], "sector": "S",
                         "industry_group": "G", "industry": "I", "sub_industry": "SI"})  # fmt: skip
    px = np.tile(np.linspace(50, 100, 260)[:, None], (1, 2))
    snap = pd.DataFrame({"company_id": [1, 2], "as_of": date(2026, 12, 24), "market_cap_cr": 200.0, "price": 100.0,
                         "pe": 20.0, "dividend_yield_pct": 1.5})  # fmt: skip
    own = pd.DataFrame([(1, "promoters", QE[-1], 60.0), (1, "promoters", QE[-2], 61.0), (1, "promoters", QE[-5], 62.0)],
                       columns=["company_id", "category", "period_end", "value"])  # fmt: skip
    return U.as_dates(U.build_table(info, pd.concat([*maker, *bank], ignore_index=True), panel(px, [1, 2]), snap, own))


def test_table_values_by_hand(table: pd.DataFrame) -> None:
    r = table.loc[1]
    assert r["pe"] == pytest.approx(200 / (2.5 * 3 + 2.0)), "one-offs and minorities are out"
    assert r["np_ttm_reported"] == pytest.approx(10.0)
    assert r["ev_ebitda"] == pytest.approx((200 + 50 - 20) / 20)
    assert r["pb"] == pytest.approx(2.0)
    assert r["rev_yoy"] == pytest.approx(20.0)
    assert r["np_yoy"] == pytest.approx(-20.0)
    assert r["rev_cagr3"] == pytest.approx(10.0)
    assert r["opm_q_bp"] == pytest.approx((5 / 30 - 5 / 25) * 10000)
    assert r["roe"] == pytest.approx(10.0)
    assert r["cfo_np_3y"] == pytest.approx(1.2)
    assert r["oi_pbt"] == pytest.approx(100 * 2 / 14), "one-off items are not other income"
    assert r["icov"] == pytest.approx(5.0)
    assert r["accruals"] == pytest.approx(100 * (10 - 12) / 200)
    assert (r["prom"], r["prom_qoq"], r["prom_yoy"]) == (60.0, -1.0, -2.0)
    assert r["ret_1m"] > 0
    assert (r["fy_end"], r["q_end"]) == (FY[-1], QE[-1])


def test_lender_has_no_industrial_ratios(table: pd.DataFrame) -> None:
    r = table.loc[2]
    assert bool(r["lender"])
    assert table.loc[2, [k for k, m in U.METRICS.items() if not m.lenders]].isna().all()
    assert r["gnpa_yoy"] == pytest.approx(-0.5)
    assert r["deposit_g"] == pytest.approx(10.0)
    assert r["eq_assets"] == pytest.approx(10.0)


def test_metric_units_are_known() -> None:
    assert {m.unit for m in U.METRICS.values()} <= set(UNITS)
    assert {m.better for m in U.METRICS.values()} <= {-1, 0, 1}


def test_compare_group_widens_and_standing_ranks_best_as_100() -> None:
    t = pd.DataFrame({"sub_industry": ["a"] * 3 + ["b"] * 9, "industry": ["x"] * 12, "industry_group": ["g"] * 12,
                      "pe": np.arange(12.0) + 10, "roe": np.arange(12.0), "mcap": 1000.0, "adv20": 5.0, "close": 50.0})  # fmt: skip  # noqa: E501
    assert U.compare_group(t, 0)[:2] == ("industry", "x")
    level, name, ids = U.compare_group(t, 5)
    assert (level, name, len(ids)) == ("sub_industry", "b", 9)
    small = t.assign(mcap=[1000.0] * 5 + [100.0] * 7)
    assert U.compare_group(small, 5)[2].tolist() == [0, 1, 2, 3, 4, 5], "tiny companies are not peers"
    everyone = t.index
    assert U.standing(t, 0, "pe", everyone)["rank"] == 100.0, "the cheapest is the best"
    assert U.standing(t, 0, "roe", everyone)["rank"] == 0.0
    assert U.standing(t, 0, "roe", t.index[:3]) is None, "too few to rank"


# ── model inputs and market state ───────────────────────────────────────────────────────────────────────────────
def test_params_table_keeps_every_feature_and_adds_up_to_the_score() -> None:
    reg = load_registry(REPO_ROOT / "config")
    x = pd.DataFrame({"roe": [0.5, -0.5, 0.0], "ep": [0.25, 0.0, -0.25]})
    w = {"roe": 0.6, "ep": 0.4}
    frame = pd.DataFrame({"security_id": [3, 1, 2], "score": x["roe"] * 0.6 + x["ep"] * 0.4})
    base = pd.DataFrame({"security_id": [1, 2, 3], "company_id": [11, 12, 13], "industry_group": ["g", "g", "h"],
                         "roe": [0.1, 0.2, 0.3], "ep": [0.05, 0.04, 0.06], "mom_1m": [0.0, np.nan, 0.1]})  # fmt: skip
    p = params_table(Scored("M", "1Y", frame, x, w), base, reg)
    assert set(p["feature"]) == {"roe", "ep", "mom_1m"}
    assert p.groupby("security_id")["contribution"].sum().to_dict() == pytest.approx(
        frame.set_index("security_id")["score"].to_dict()
    )
    one = p[(p["security_id"] == 3) & (p["feature"] == "roe")].iloc[0]
    assert (one["company_id"], one["value"], one["pct_all"]) == (13, 0.3, 100.0)
    assert p.loc[p["feature"] == "mom_1m", "weight"].isna().all(), "shown, but without a weight"
    assert len(p[p["feature"] == "mom_1m"]) == 2, "a missing value is an absent row"


def test_every_model_feature_has_a_plain_name() -> None:
    reg = load_registry(REPO_ROOT / "config")
    want = {f for f, s in reg.features.items() if s.category not in ("regime", "text", "text_trend", "annual_text")}
    skip = {f for f in want if f.startswith(("isna", "f_v"))}
    assert want - skip <= set(NAMES)
    assert {u for _, (u, _) in NAMES.values()} <= set(UNITS)


class FakeConn:
    def __init__(self) -> None:
        self.calls: list = []

    def execute(self, sql: str, params: tuple) -> None:
        self.calls.append((sql.split()[0], params))

    def copy_rows(self, table: str, columns: list[str], recs: list) -> int:
        self.calls.append((table, list(recs)))
        return len(self.calls[-1][1])


def test_write_state_replaces_one_date_and_stores_missing_as_null() -> None:
    c, day = FakeConn(), date(2026, 12, 24)
    rrg = pd.DataFrame({"group_type": ["industry_group"] * 2, "group_code": ["A", "B"], "rs_ratio": [101.0, np.nan],
                        "rs_mom": [99.0, np.nan], "quadrant": ["Weakening", None],
                        "n_members": [5.0, np.nan]})  # fmt: skip
    assert write_state(c, 7, day, {"vix": 12.0, "cpi": float("nan")}, {"trend": "Up"}, rrg) == 2
    assert json.loads(c.calls[0][1][2]) == {"vix": 12.0, "cpi": None}
    assert c.calls[1] == ("delete", (day,))
    assert c.calls[2][1][1] == (day, "industry_group", "B", None, None, None, None, 7)


def test_settings_point_at_the_data_folder() -> None:
    assert get_settings().data_dir.name == "Ideation-data"
