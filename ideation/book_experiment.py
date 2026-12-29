# ruff: noqa: E501, RUF007
"""``ideation experiment book``: load the stored scores and prices, run the grid, judge it, store and print the result."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer

from ideation.portfolio import grid as G
from ideation.portfolio.backtest import LAST_DATE
from ideation.portfolio.exits import distances

TRIALS = {"shipped": 2001, "rankavg": 2024, "ridge": 2006, "forest": 2004, "boosted": 2007}
FAMILY = "book-daily"
EARLIER = 117
"""103 model trials and 14 exit rules looked at before this experiment."""
SLIPPAGE = 0.0012
FIRST = date(2015, 6, 30)
"""market values known on the day cover four names in five from here on, and almost none before"""
_STATE: dict[str, Any] = {}


def june_scores(folder: Path, sectors: Any, settings: Any) -> dict[pd.Timestamp, pd.Series]:
    """The shipped 1Y composite at every June anchor. Its weights are fixed, so no label is read."""
    from ideation.bakeoff.data import LABEL_COLS
    from ideation.features.registry import load_registry
    from ideation.predict.score import score_1y
    from ideation.trials.registry import load_family

    reg = load_registry(settings.config_dir)
    spec = next(s for s in load_family("1Y-june", settings.config_dir) if s.trial_id == "P1_COMP_EW")
    read = lambda n: pd.read_parquet(folder / f"{n}.parquet")  # noqa: E731
    uni, fund, tech = read("universe_member"), read("features_fundamental"), read("features_tech")
    out = {}
    for a in sorted(x for x in set(fund["anchor"]) if x.month == 6 and 2013 <= x.year <= 2024):
        u, f, t = (d[d["anchor"] == a] for d in (uni, fund, tech))
        u = u[u["in_u_score"].astype(bool)][["anchor", "security_id", "in_u_score", "in_u_score_adv05", "in_u1000", "adv63_lakh", "mcap_pit_cr"]]
        fc = [n for n in reg.names(source="features_fundamental.yaml") if n in f]
        tc = [n for n in reg.names(sets=["tech", "regime"]) if n in t]
        d = u.merge(f[["security_id", "company_id", "industry_group", "sector", "layout", *fc]], on="security_id", how="left")
        d = d.merge(t[["security_id", *tc]], on="security_id", how="left")
        for c in reg.broadcast_cols():
            if c in d:
                d[c] = d[c].dropna().iloc[0] if d[c].notna().any() else np.nan
        for c in LABEL_COLS:
            d[c] = pd.NaT if c == "label_end" else np.nan
        d["labelled"] = False
        s = score_1y(d.sort_values("security_id").reset_index(drop=True), reg, spec, a).frame
        out[pd.Timestamp(a)] = s.set_index("security_id")["p"].astype(float)
    return out


def load(settings: Any, conn: Any, snap: str) -> tuple[list[G.Month], np.ndarray, list[str], float]:
    from ideation.pit.contract import PitStore
    from ideation.report import store as rstore

    folder = settings.data_dir / "outputs" / snap
    store = PitStore(settings.data_dir / "snapshots" / snap)
    view = store.as_of(LAST_DATE, record=False)
    panel = view.price_panel(store.calendar.n_good_between(date(2012, 6, 1), LAST_DATE))
    ses = pd.to_datetime(panel.sessions.astype("datetime64[D]"))
    if ses[-1].date() > LAST_DATE:
        raise ValueError("prices after the sealed date")
    close = pd.DataFrame(panel.close_adj.astype(float)).ffill(limit=10).to_numpy()
    col = {int(s): i for i, s in enumerate(panel.security_ids)}
    year = june_scores(folder, None, settings)
    check = rstore.oos(conn, 2029)
    for a, g in check.groupby("anchor"):
        r = g.set_index("security_id")["score"].corr(year[a], method="spearman")
        if r < 0.999:
            raise ValueError(f"the rebuilt June score differs from the stored one at {a:%Y-%m}: {r:.4f}")
    oos = {k: dict(iter(rstore.oos(conn, t)[["anchor", "security_id", "p", "score"]].groupby("anchor"))) for k, t in TRIALS.items()}
    uni = pd.read_parquet(folder / "universe_member.parquet", columns=["anchor", "security_id", "in_u500", "mcap_pit_cr"])
    tech = pd.read_parquet(folder / "features_tech.parquet", columns=["anchor", "security_id", "industry_group", "ma200_gap", "rvol_63"])
    at = {d: i for i, d in enumerate(ses)}
    anchors = [a for a in sorted(set(uni["anchor"])) if a >= FIRST and pd.Timestamp(a) in at and at[pd.Timestamp(a)] + 1 < len(ses)]
    months, bench, days = [], [], []
    for a, b in zip(anchors[:-1], anchors[1:], strict=True):
        i, j = at[pd.Timestamp(a)] + 1, at[pd.Timestamp(b)] + 1
        u = uni[uni["anchor"] == a].assign(rank=lambda x: x["mcap_pit_cr"].rank(ascending=False)).set_index("security_id")
        ids = [int(s) for s in u.index[u["in_u500"] & (u["rank"] <= 500)] if int(s) in col]
        cols = np.array([col[s] for s in ids])
        path = pd.DataFrame(close[i : j + 1]).ffill().to_numpy()
        ok = np.isfinite(path[0, cols])
        ids, cols = [s for s, k in zip(ids, ok, strict=True) if k], cols[ok]
        t = tech[tech["anchor"] == a].set_index("security_id").reindex(ids)
        last = max(d for d in year if d <= pd.Timestamp(a))
        y = year[last].reindex(ids)
        p = {}
        for k, per in oos.items():
            q = per[pd.Timestamp(a)].set_index("security_id")["score"].astype(float).reindex(ids).rank(pct=True)
            yr = y.rank(pct=True)
            p[(k, 0.0)] = q.to_numpy()
            p[(k, 0.5)] = (0.5 * q + 0.5 * yr.fillna(0.5)).where(q.notna()).rank(pct=True).to_numpy()
        months.append(G.Month(cols, p, t["rvol_63"].fillna(t["rvol_63"].median()).to_numpy(float), (t["ma200_gap"] > 0).to_numpy(),
                              t["industry_group"].fillna("none").to_numpy(),
                              np.digitize(u["rank"].reindex(ids), [100.5, 250.5]), distances(close[max(0, i - 260) : i][:, cols]), path))  # fmt: skip
        bench.append(float(np.nanmean(path[-1, cols] / path[0, cols]) - 1))
        days.append(str(a))
    from ideation.portfolio.config import load_costs
    from ideation.report.portfolio import buy_rate, sell_rate

    c = load_costs(settings.config_dir)
    return months, np.array(bench), days, (buy_rate(c) + sell_rate(c)) / 2 + SLIPPAGE


def _init(months: list[G.Month], cost: float) -> None:
    _STATE.update(months=months, cost=cost)


def _run(chunk: list[G.Book]) -> np.ndarray:
    return np.stack([G.run(b, _STATE["months"], _STATE["cost"]) for b in chunk])


def judge(books: list[G.Book], ret: np.ndarray, bench: np.ndarray) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    k = ret.shape[1]
    idx = G.draws(k)
    ex = ret - bench
    half = k // 2
    d = pd.DataFrame([asdict(b) for b in books])
    d["cagr"] = 100 * (np.prod(1 + ret, axis=1) ** (12 / k) - 1)
    d["excess"] = 1200 * ex.mean(axis=1)
    d["first"], d["second"] = 1200 * ex[:, :half].mean(axis=1), 1200 * ex[:, half:].mean(axis=1)
    d["fall"] = [100 * G.fall(r) for r in ret]
    d["sharpe"] = (ret.mean(axis=1) - 0.065 / 12) / ret.std(axis=1, ddof=1) * np.sqrt(12)
    d["p_best"] = G.best_of_all(ex, idx)
    d["p_all"] = (d["p_best"] * EARLIER).clip(upper=1)
    limit = 100 * G.fall(bench) - 5
    d["pass"] = (d["p_best"] < 0.05) & (d["p_all"] < 0.05) & (d["excess"] >= 3) & (d["first"] > 0) & (d["second"] > 0) & (d["fall"] >= limit)
    return d, G.effects(books, ret, idx)


def book_cmd(snap: str = "20261105-e33e7986", workers: int = 4) -> None:
    """Run every book of the plan once and store the outcome."""
    import warnings

    from ideation.config import canonical_json, get_settings
    from ideation.db.writer import Writer
    from ideation.trials.registry import TrialSpec, register

    warnings.filterwarnings("ignore")
    settings, t0 = get_settings(), time.perf_counter()
    books = G.books()
    with Writer.from_settings(settings).connect() as conn:
        cfg = [{"id": f"BOOK_{i:04d}", "experiment": "docs/plan/10_BOOK_EXPERIMENT.md", **asdict(b)} for i, b in enumerate(books)]
        register(conn, [TrialSpec(FAMILY, i, c["id"], "3M", "month_end", c) for i, c in enumerate(cfg)])
        months, bench, days, cost = load(settings, conn, snap)
    typer.echo(f"{len(months)} months from {days[0]} to {days[-1]}, {len(books)} books, cost {100 * cost:.3f}% a side, loaded in {time.perf_counter() - t0:.0f} s")
    parts = [books[i : i + 90] for i in range(0, len(books), 90)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(months, cost)) as pool:
        ret = np.concatenate(list(pool.map(_run, parts)))
    table, effects = judge(books, ret, bench)
    out = settings.data_dir / "reports" / "experiments" / "book"
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "books.parquet")
    np.savez_compressed(out / "returns.npz", ret=ret, bench=bench, days=np.array(days))
    k = len(bench)
    base = {"cagr": 100 * (np.prod(1 + bench) ** (12 / k) - 1), "fall": 100 * G.fall(bench), "sharpe": (bench.mean() - 0.065 / 12) / bench.std(ddof=1) * np.sqrt(12)}
    (out / "summary.json").write_text(json.dumps({"months": k, "bench": base, "effects": effects, "passed": int(table["pass"].sum()), "books": len(books)}, default=float))
    typer.echo(f"benchmark: {canonical_json({a: round(float(b), 2) for a, b in base.items()})}; {time.perf_counter() - t0:.0f} s")
    typer.echo(f"{int(table['pass'].sum())} of {len(books)} books pass; {int((table['excess'] > 0).sum())} are ahead of the benchmark at all")
    typer.echo(table.sort_values("excess", ascending=False).head(12).round(3).to_string(index=False))
    typer.echo(table[["cagr", "excess", "first", "second", "fall", "sharpe", "p_best"]].describe().round(2).to_string())
    typer.echo(pd.DataFrame(effects).round(3).to_string(index=False))


def round_two_cmd(snap: str = "20261105-e33e7986") -> None:
    """The second round of the plan: 54 books, one run."""
    import warnings

    from ideation.config import get_settings
    from ideation.db.writer import Writer
    from ideation.portfolio import grid2 as G2
    from ideation.swarm.book import CYCLICAL
    from ideation.trials.registry import TrialSpec, register

    warnings.filterwarnings("ignore")
    settings, books = get_settings(), G2.books()
    with Writer.from_settings(settings).connect() as conn:
        cfg = [{"id": f"BOOK2_{i:02d}", "experiment": "docs/plan/10_BOOK_EXPERIMENT.md, second round", **asdict(b), "places": list(b.places)} for i, b in enumerate(books)]
        register(conn, [TrialSpec("book-daily-2", i, c["id"], "3M", "month_end", c) for i, c in enumerate(cfg)])
        months, bench, days, cost = load(settings, conn, snap)
    cyc = [np.isin(m.group, list(CYCLICAL)) for m in months]
    ret = np.stack([G2.run(b, months, cyc, cost) for b in books])
    k, idx = len(bench), G.draws(len(bench))
    third = k // 3
    ex = ret - bench
    d = pd.DataFrame([asdict(b) for b in books])
    d["cagr"], d["excess"] = 100 * (np.prod(1 + ret, axis=1) ** (12 / k) - 1), 1200 * ex.mean(axis=1)
    for i in range(3):
        d[f"third{i + 1}"] = 1200 * ex[:, i * third : (i + 1) * third if i < 2 else k].mean(axis=1)
    d["fall"], d["vol"] = [100 * G.fall(r) for r in ret], 100 * ret.std(axis=1, ddof=1) * np.sqrt(12)
    d["p"] = [min(1.0, 2 * max((e[idx].mean(axis=1) <= 0).mean(), 1 / len(idx))) for e in ex]
    d["p_all"] = (d["p"] * 10_971).clip(upper=1)
    typer.echo(f"benchmark {100 * (np.prod(1 + bench) ** (12 / k) - 1):.1f}% a year, worst fall {100 * G.fall(bench):.1f}%, {days[0]} to {days[-1]}")
    typer.echo(d.round(3).to_string(index=False))
    for c in ("places", "cyclical", "group", "market"):
        typer.echo(d.groupby(d[c].astype(str))[["cagr", "excess", "third1", "third2", "third3", "fall", "vol"]].mean().round(2).to_string())
        base = ret[(d[c].astype(str) == str(G2.GRID[c][0])).to_numpy()].mean(axis=0)
        for v in G2.GRID[c][1:]:
            x = ret[(d[c].astype(str) == str(v)).to_numpy()].mean(axis=0) - base
            m = 1200 * x[idx].mean(axis=1)
            typer.echo(f"  {c} {v} against {G2.GRID[c][0]}: {1200 * x.mean():+.2f} a year, 90% {np.quantile(m, 0.05):+.2f} to {np.quantile(m, 0.95):+.2f}; thirds {[round(1200 * x[i * third:(i + 1) * third if i < 2 else k].mean(), 2) for i in range(3)]}")
    out = settings.data_dir / "reports" / "experiments" / "book"
    d.assign(places=d["places"].astype(str)).to_parquet(out / "round2.parquet")
    np.savez_compressed(out / "round2.npz", ret=ret, bench=bench, days=np.array(days))
