# ruff: noqa: E501
"""``ideation weekly``: data steps, gates, decisions, ledger, pack. Each step is skipped when its inputs are unchanged,
so an interrupted run is simply started again."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer

from ideation.weekly import gates as G
from ideation.weekly import policy as P

CAPITALS = (10_000, 100_000, 1_000_000)
PICKS = (1_000, 5_000, 10_000)
BOOK = 1_000_000
STEPS: tuple[tuple[tuple[str, ...], ...], ...] = (
    (("snapshot", "--full"),),
    (("text", "extract", "--workers", "2"), ("text", "annual")),
    (("predict",),),
    (("ideas",),),
    (*(("portfolio", "--capital", str(c)) for c in CAPITALS), *(("pick", "--capital", str(c)) for c in PICKS)),
)
"""Groups run one after the other; the commands of a group do not depend on each other and run two at a time."""
MEMOS = 12


class WeeklyError(RuntimeError):
    pass


def call(args: tuple[str, ...], folder: Path, timeout: int = 3 * 3600) -> float:
    folder.mkdir(parents=True, exist_ok=True)
    log, t0 = folder / ("_".join(a.strip("-") for a in args) + ".log"), time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-m", "ideation", *args], stdout=f, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if r.returncode:
        raise WeeklyError(f"step `ideation {' '.join(args)}` failed; see {log}")
    return time.perf_counter() - t0


def refresh(folder: Path, say: Any) -> None:
    for group in STEPS:
        with ThreadPoolExecutor(2) as pool:
            for args, took in zip(group, pool.map(lambda a: call(a, folder), group), strict=True):
                say(f"  {' '.join(args)}: {took:.0f} s")


def _ranks(conn: Any, run_id: int) -> dict[str, pd.Series]:
    from ideation.predict.persist import read_predictions

    return {h: read_predictions(conn, run_id, h).drop_duplicates("company_id").set_index("company_id")["p"].astype(float) for h in P.WORDS}


def _ideas(conn: Any, as_of: date) -> tuple[int, list[P.Idea]]:
    from ideation.ledger.book import frame
    from ideation.ledger.cli import levels_of

    run = conn.execute("select max(run_id) from ideation.run where kind = 'ideas' and status = 'ok' and as_of = %s", (as_of,)).fetchone()[0]
    if run is None:
        raise WeeklyError(f"no ideas run for {as_of}")
    from ideation.agents.feature_names import NAMES

    out = []
    for r in frame(conn, "select as_of, horizon, company_id, symbol, side, rank, conviction, thesis, invalidation from ideation.idea where run_id = %s order by horizon, side, rank", (run,)).to_dict("records"):
        top = ((r["thesis"] or {}).get("drivers") or {}).get("top") or []
        words = tuple(str(NAMES.get(x["feature"], (x["feature"],))[0]).lower() for x in top)
        out.append(P.Idea(int(r["company_id"]), r["symbol"], r["horizon"], r["side"], int(r["rank"]), r["conviction"], levels_of(r), words if r["side"] == "long" else ()))
    return int(run), out


def issued_on(at: Any) -> str:
    """The day a call existed. The first close after it is the first one it could be bought at."""
    return pd.Timestamp(at).tz_convert("Asia/Kolkata").date().isoformat()


def _opens(conn: Any, as_of: date) -> list[P.Open]:
    from ideation.ledger.book import open_positions

    out = []
    for h in P.WORDS:
        for side in ("long", "avoid"):
            for r in open_positions(conn, h, side).to_dict("records"):
                if r["as_of"] < as_of and r["status"] != "closed":
                    x = r["excess_pct"]
                    out.append(P.Open(int(r["company_id"]), r["symbol"], h, side, issued_on(r["issued_at"]), r["levels"] or {}, r["status"] or "pending", float(x) if pd.notna(x) else None))
    latest = {(o.company_id, o.horizon): o for o in sorted(out, key=lambda o: o.issued)}  # one open call per name and horizon
    return list(latest.values())


def _recorded(conn: Any, as_of: date) -> list[P.Decision]:
    """What was already published for this date: the first publication stands."""
    from ideation.ledger.book import frame

    rows = frame(conn, "select company_id, symbol, horizon, action, side, reasons, conviction, levels from ideation.recommendation where as_of = %s and source = 'weekly' order by rec_id", (as_of,))
    return [P.Decision(int(r["company_id"]), r["symbol"], r["horizon"], r["action"], r["side"], tuple(r["reasons"]), (r["levels"] or {}).get("rank"), r["conviction"],
                       r["levels"] or {}, (r["levels"] or {}).get("issued"), (r["levels"] or {}).get("excess")) for r in rows.to_dict("records")]  # fmt: skip


def _turnover(conn: Any, as_of: date) -> float | None:
    """One-way change from the newest book of an earlier date to this one; names dropped to nothing count too."""
    sql = ("select w.company_id, w.w from ideation.portfolio_weight w where w.portfolio_id = (select max(p.portfolio_id) from ideation.portfolio p"
           " where p.capital_inr = %s and p.profile = 'balanced' and p.as_of = {})")  # fmt: skip
    now = dict(conn.execute(sql.format("%s"), (BOOK, as_of)).fetchall())
    old = dict(conn.execute(sql.format("(select max(as_of) from ideation.portfolio where capital_inr = %s and profile = 'balanced' and as_of < %s)"), (BOOK, BOOK, as_of)).fetchall())
    return sum(abs(float(now.get(i, 0) or 0) - float(old.get(i, 0) or 0)) for i in {*now, *old}) / 2 if now and old else None


def _record(conn: Any, run_id: int, as_of: date, ds: list[P.Decision], views: dict[int, P.View], weights: dict[int, float]) -> int:
    from ideation.ledger.book import Rec, record

    recs = []
    for d in ds:
        v = views[d.company_id]
        extra = {"rank": d.rank, "verdict": v.verdict, "score": v.score, "issued": d.issued, "excess": d.excess}
        w = weights.get(d.company_id) if d.horizon == "1Y" and d.side == "long" else None
        recs.append(Rec(as_of, d.horizon, d.company_id, d.symbol, d.action, d.side, None, d.conviction, w, d.reasons, {**d.levels, **{k: x for k, x in extra.items() if x is not None}}))
    return record(conn, run_id, datetime.now(UTC), recs, "weekly")[0]


def write_memos(settings: Any, ds: list[P.Decision], dossiers: dict[int, Any], say: Any) -> dict[int, str]:
    """Prose by the language model for the new names, every sentence checked; the pack is complete without it."""
    from ideation.chat import synth
    from ideation.llm.client import LlmClient

    client = LlmClient.from_settings(settings)
    if client is None:
        say("  no language model key: rule-based notes only")
        return {}
    ids = list(dict.fromkeys(d.company_id for d in sorted(ds, key=lambda d: d.rank or 999) if d.action == "NEW" and d.company_id in dossiers))[:MEMOS]
    out = {}
    for i in ids:
        d = dossiers[i]
        text, info = synth.write(client, f"What is the investment case for {d.name}, and against it, compared with its competitors?", [d], "weekly", task="weekly")
        if text:
            out[i] = text.replace("### ", "#### ")
        else:
            say(f"  {d.symbol}: {info['why']}")
            if "spending limit" in info["why"]:
                break
    say(f"  {len(out)} notes written, ${client.spent_run:.2f} spent")
    return out


def weekly_cmd(
    llm: Annotated[bool, typer.Option("--llm/--no-llm", help="Let the language model write notes on the new names (costs money).")] = False,
    draft: Annotated[bool, typer.Option("--draft", help="Write the pack without recording anything in the track record.")] = False,
    skip_data: Annotated[bool, typer.Option("--skip-data", help="Use the latest snapshot, scores and lists as they are.")] = False,
) -> None:
    """The weekly recommendation pack: refresh, check, decide, record, write."""
    from ideation.agents import base as research
    from ideation.agents.render import dossier_md
    from ideation.agents.view import view
    from ideation.chat.engine import Engine
    from ideation.config import get_settings, load_methodology
    from ideation.db.writer import Writer
    from ideation.ideas.persist import latest_predict_run
    from ideation.lake import queries as Q
    from ideation.ledger.marks import run_mark
    from ideation.logs import setup_logging
    from ideation.pit.contract import PitStore
    from ideation.runs import RunRegistry
    from ideation.tools.market_hours import HOLIDAYS_2027
    from ideation.weekly import build
    from ideation.weekly.pack import Pack, file_name, report

    settings, t0 = get_settings(), time.perf_counter()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    today = datetime.now().date()

    def say(msg: str) -> None:
        typer.echo(f"[{time.perf_counter() - t0:5.0f} s] {msg}")

    def stop_if_failed(checks: list[G.Gate]) -> None:
        bad = [g for g in checks if not g.ok]
        for g in bad:
            typer.echo(f"gate failed: {g.name}: {g.detail}", err=True)
        if bad:
            raise typer.Exit(2)

    try:
        engine_bars = _bars(settings, Q)
        checks = [G.prices_fresh(engine_bars, today, HOLIDAYS_2027), G.day_complete(engine_bars)]
        stop_if_failed(checks)
        if not skip_data:
            say("refreshing data, scores, lists and books")
            refresh(settings.logs_dir / "weekly" / today.isoformat(), say)
    except WeeklyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    say("research base")
    base = research.load(settings)
    with Writer.from_settings(settings).connect() as conn:
        found = latest_predict_run(conn)
        if found is None:
            raise WeeklyError("no scores: run without --skip-data")
        pred_run, as_of, _ = found
        before = conn.execute("select max(run_id) from ideation.run where kind = 'predict' and status = 'ok' and as_of < %s", (as_of,)).fetchone()[0]
        regime = conn.execute("select max(as_of) from ideation.regime_snapshot").fetchone()[0]
        ranks, old = _ranks(conn, pred_run), _ranks(conn, before) if before else {}
        checks += [G.same_day("scores match the prices", as_of, base.as_of), G.same_day("market regime is current", regime, base.as_of)]
        checks += [g for h in P.WORDS for g in G.scored(h, ranks[h], old.get(h))]
        stop_if_failed(checks)
        ideas_run, ideas = _ideas(conn, as_of)
        run_mark(conn, PitStore.latest(settings.data_dir))
        opens, published = _opens(conn, as_of), _recorded(conn, as_of)
        with RunRegistry(conn).track("weekly", config_hash=load_methodology().config_hash, as_of=as_of, snap_id=base.snap_id, force=True,
                                     params={"predict_run": pred_run, "ideas_run": ideas_run, "draft": draft, "llm": llm}) as run:  # fmt: skip
            want = {i.company_id for i in ideas} | {o.company_id for o in opens} | {d.company_id for d in published}
            say(f"company pages for {len(want)} names")
            dossiers, failed = build.dossiers(want, today)
            checks.append(G.built(len(dossiers), len(want)))
            stop_if_failed(checks)
            by = {}
            for o in opens:
                by.setdefault(o.company_id, o)
            views = {i: build.view_of(base, i, ranks, dossiers.get(i), by.get(i)) for i in want}
            decisions = published or P.decide(ideas, opens, views)
            say(f"{len(decisions)} decisions" + (" (already published for this date)" if published else ""))
            engine = Engine(settings, use_llm=False, today=today)
            weights = {int(k): float(w) for k, w in conn.execute("select w.company_id, w.w from ideation.portfolio_weight w where w.portfolio_id = (select max(p.portfolio_id) from ideation.portfolio p"
                       " where p.capital_inr = %s and p.profile = 'balanced' and p.as_of = %s)", (BOOK, as_of)).fetchall()}  # fmt: skip
            turnover = _turnover(conn, as_of)
            memos = write_memos(settings, decisions, dossiers, say) if llm else {}
            if not draft and not published:
                say(f"{_record(conn, run.run_id, as_of, decisions, views, weights)} entries added to the track record")
            t = base.table
            pack = Pack(as_of, today, decisions, dossiers, engine.market(), engine.risk(BOOK), engine.record(), build.unranked(base, ranks), checks,
                        {i: (str(t.loc[i, "name"]), str(t.loc[i, "industry_group"])) for i in want}, weights, turnover, memos, failed, draft and not published,
                        {"run_id": run.run_id, "predict_run": pred_run, "ideas_run": ideas_run, "snap_id": base.snap_id})  # fmt: skip
            out = settings.data_dir / "reports" / str(as_of) / ("weekly_draft" if pack.draft else "weekly")
            (out / "companies").mkdir(parents=True, exist_ok=True)
            for d in dossiers.values():
                (out / "companies" / file_name(d.symbol)).write_text(dossier_md(d), encoding="utf-8")
            (out / "pack.md").write_text(report(pack), encoding="utf-8")
            (out / "pack.json").write_text(json.dumps(as_json(pack, view), ensure_ascii=False), encoding="utf-8")
            run.stats.update({"decisions": {a: sum(d.action == a for d in decisions) for a in P.ACTIONS}, "pages": len(dossiers), "failed": len(failed), "out": str(out), "seconds": round(time.perf_counter() - t0, 1)})
    say(f"done: {out / 'pack.md'}")


def _bars(settings: Any, Q: Any) -> pd.DataFrame:  # noqa: N803
    from ideation.lake.adapter import LakeMode, LakeReader

    with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
        return ses.copy_arrow(Q.AGENT_SESSION_ROWS, {"since": datetime.now().date() - timedelta(days=60)}).to_pandas()


def as_json(p: Any, view: Any) -> dict[str, Any]:
    """The pack for the API and the viewer: finished text, no numbers left to format."""
    from ideation.agents.facts import fmt, jsonable
    from ideation.weekly.pack import BACKTEST_NOTE, COLUMNS, MODEL_NOTE, RULES, UNITS, _row

    lists = [{"company_id": d.company_id, "symbol": d.symbol, "name": p.names[d.company_id][0], "horizon": d.horizon, "action": d.action, "side": d.side, "list": "AVOID" if d.side == "avoid" and d.action == "HOLD" else d.action, "rank": d.rank,
              "conviction": d.conviction, "issued": d.issued, "excess": fmt(d.excess, "%+") if d.excess is not None else "", "reasons": list(d.reasons),
              "cells": ["" if (x := fmt(v, u)) == "n/a" else x for v, u in zip(_row(p, d), UNITS, strict=True)]} for d in p.decisions]  # fmt: skip
    return jsonable({
        "as_of": p.as_of, "written": p.today, "draft": p.draft, "meta": p.meta, "columns": COLUMNS, "decisions": lists, "memos": {str(k): v for k, v in p.memos.items()},
        "market": view(p.market), "risk": view(p.risk) if p.risk else None, "record": p.record, "model_note": f"{MODEL_NOTE} {BACKTEST_NOTE}", "rules": list(RULES),
        "gates": [{"name": g.name, "ok": g.ok, "detail": g.detail} for g in p.gates],
        "unranked": [{"symbol": r.symbol, "name": r.name_, "group": r.industry_group, "mcap": fmt(r.mcap, "cr"), "why": r.reason} for r in p.unranked.rename(columns={"name": "name_"}).itertuples()],
    })  # fmt: skip
