# ruff: noqa: E501
"""``ideation daily``: every evening, every security is looked at, those with news get a full study, and every holding and
candidate gets a decision. Decisions go into the track record; the paper book trades them at the next close."""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
from psycopg.types.json import Jsonb

from ideation.agents.funds import schemes
from ideation.agents.stops import distance
from ideation.agents.universe import tradable
from ideation.ledger import trades as T
from ideation.ledger.book import Rec, frame, record
from ideation.swarm import book as B
from ideation.swarm import look as L
from ideation.swarm import roster as R
from ideation.swarm import world as W
from ideation.weekly import build, gates
from ideation.weekly import policy as P
from ideation.weekly.run import WeeklyError, call, issued_on

STEPS = ((("snapshot", "--full"),), (("text", "extract", "--workers", "2"), ("text", "annual")), (("predict",),))
WAKE = 5000
"""full studies an evening: more than there are companies, so every one is studied. Lower it on a slow machine: holdings,
candidates and names with news then come first."""
KEEP_SNAPSHOTS = 7
ORDER_DAYS = 10
"""an order that found no price for this long is given up"""
ABROAD = Path(os.environ.get("IDEATION_GLOBAL_DIR", Path.home() / "Desktop/Dissertation/dissertation/data/curated/equity"))


def readable(folder: Path, seconds: float = 30) -> bool:
    """macOS holds a background job that opens the Desktop until its owner allows it; do not wait for ever."""
    got: list[bool] = []

    def look() -> None:
        try:
            got.append(any((folder / "prices").iterdir()))
        except OSError:
            got.append(False)

    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(seconds)
    return bool(got and got[0])


def fill(conn: Any, prices: Any, costs: dict[str, Any]) -> list[str]:
    """Trade every waiting order at the first close after it was issued. Prices can arrive a day or two late, so an order
    may wait over several runs; it keeps its place in the book meanwhile (``waiting``)."""
    rows = frame(conn, "select r.rec_id, r.as_of, r.issued_at, r.company_id, r.symbol, r.action, r.levels from ideation.recommendation r"
                 " where r.source = 'daily' and r.levels ? 'order'"
                 f" and r.issued_at > now() - interval '{ORDER_DAYS} days' and not exists (select 1 from ideation.trade t where t.rec_id = r.rec_id) order by (r.action in ('NEW', 'ADD')), r.rec_id")  # fmt: skip
    done = []
    for r in rows.itertuples():
        raw = prices.of(int(r.company_id), "close_raw")
        after = raw[raw.index > pd.Timestamp(issued_on(r.issued_at))]
        if after.empty:
            continue
        day, price = after.index[0].date(), float(after.iloc[0])
        order = r.levels["order"]
        if order["side"] == "buy":
            rupees = min(float(order["rupees"]), T.cash(T.read(conn, "model")) * 0.997)
            shares = math.floor(rupees / price)
        else:
            mine = {p.company_id: p for p in T.positions(T.read(conn, "model"), prices)[0]}
            p = mine.get(int(r.company_id))
            shares = round(p.shares / T.factor(prices, int(r.company_id), day) * float(order["part"])) if p else 0
        if shares > 0:
            T.add(conn, "model", int(r.company_id), r.symbol, day, order["side"], shares, price, T.charges(order["side"], shares * price, costs), int(r.rec_id))
            done.append(f"{'Bought' if order['side'] == 'buy' else 'Sold'} {shares:,} {r.symbol} at Rs {price:,.2f} on {day:%d %b}")
    return done


def waiting(conn: Any) -> dict[int, tuple[str, str, float]]:
    """Orders not traded yet: company -> (action, symbol, part of the book it was to have)."""
    rows = conn.execute("select r.company_id, r.action, r.symbol, r.weight from ideation.recommendation r where r.source = 'daily' and r.levels ? 'order'"
                        f" and r.issued_at > now() - interval '{ORDER_DAYS} days' and not exists (select 1 from ideation.trade t where t.rec_id = r.rec_id) order by r.rec_id").fetchall()  # fmt: skip
    return {int(c): (a, s, float(w or 0)) for c, a, s, w in rows}


def thesis_of(d: Any) -> dict[str, Any]:
    """What a full agent believes and what would change its mind, as finished text."""
    from ideation.agents.thesis import line_of, scored

    lines = lambda kind: [d.render(line_of(c)) for c in d.checks(kind) if scored(c)][:5]  # noqa: E731
    says = [t for s in d.sections["thesis"].lines if (t := d.render(s))] if "thesis" in d.sections else []
    return {"verdict": d.get("thesis.verdict"), "score": d.get("thesis.score"), "for": lines("good"), "against": lines("bad"),
            "breaks": [s for s in says if s.startswith(("Leave if", "The trend", "At the next results"))]}  # fmt: skip


def _own(d: dict[str, Any]) -> str:
    return "; ".join(d.get("against", [])[:2] if d.get("verdict") == "cautious" else d.get("for", [])[:2])


def low_days(conn: Any, table: pd.DataFrame, as_of: date) -> dict[int, int]:
    """Evenings in a row, this one included, on which a name ranked under the line inside the pool."""
    from ideation.weekly.run import _ranks

    runs = conn.execute("select max(run_id) from ideation.run where kind = 'predict' and status in ('ok', 'superseded') and as_of <= %s and as_of > %s group by as_of order by as_of desc limit %s",
                        (as_of, as_of - timedelta(days=14), B.PATIENCE)).fetchall()  # fmt: skip
    out: Counter[int] = Counter()
    alive: set[int] | None = None
    for (run,) in runs:
        rank = B.pool(table, _ranks(conn, run)["3M"])["rank"]
        low = {int(i) for i in rank.index[rank < P.KEEP_RANK]}
        alive = low if alive is None else alive & low
        out.update(alive)
    return dict(out)


def agents(conn: Any, day: date, table: pd.DataFrame, stances: dict[int, tuple[str, str]], theses: dict[int, dict[str, Any]], events: list[L.Event], abroad: pd.DataFrame) -> dict[str, int]:
    """Write every agent's look; add a line to its history when its view changed."""
    old = {a: (s, v) for a, s, v in conn.execute("select agent_id, stance, thesis->>'verdict' from ideation.agent").fetchall()}
    keep = ["close", "mcap", "pe", "pb", "roe", "roce", "rev_yoy", "np_yoy", "opm_q", "de", "prom", "ret_1m", "ret_12m", "sma50_gap", "sma200_gap", "vol_1y"]
    rows, views = [], []
    for i, r in table.iterrows():
        s, why = stances[int(i)]  # type: ignore[call-overload]
        th = theses.get(int(i))  # type: ignore[call-overload]
        state = R.clean(r[keep].to_dict()) | {"quarter": str(r["q_end"]) if pd.notna(r["q_end"]) else None}
        aid = R.agent_id(int(i))  # type: ignore[call-overload]
        rows.append((aid, "full", int(i), r["symbol"], r["name"], "IND", s, why, Jsonb(th or {}), Jsonb(state), day, day if th else None))  # type: ignore[call-overload]
        was = old.get(aid)
        if was is None or was[0] != s or (th and th["verdict"] != was[1]):
            views.append((aid, day, s, (th or {}).get("verdict") or (was[1] if was else None), why, Jsonb(th or {})))
    if len(abroad):
        cols = ["last_close", "ret_1w", "ret_1m", "ret_3m", "ret_12m", "gap50", "gap200", "off_high", "rsi", "vol", "volume", "traded_value_3m_usd"]
        for r in abroad.to_dict("records"):
            s, w = r["stance"], r["reason"]
            aid = f"{r['iso3']}:{r['symbol']}"
            rows.append((aid, "price", None, r["symbol"], r["name"], r["iso3"], str(s), w, Jsonb({}), Jsonb(R.clean({c: r[c] for c in cols}) | {"priced_on": str(r.get("read_to", r["last_date"]))[:10], "industry": r["industry"]}), day, day))
            if aid not in old or old[aid][0] != s:
                views.append((aid, day, str(s), None, w, Jsonb({})))
    with conn.transaction():
        conn.execute("update ideation.agent set active = false")
        conn.executemany(
            "insert into ideation.agent (agent_id, tier, company_id, symbol, name, country, stance, reason, thesis, state, looked_on, woke_on) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " on conflict (agent_id) do update set symbol = excluded.symbol, name = excluded.name, stance = excluded.stance, reason = excluded.reason, state = excluded.state, looked_on = excluded.looked_on, active = true,"
            " thesis = case when excluded.woke_on is null then ideation.agent.thesis else excluded.thesis end, woke_on = coalesce(excluded.woke_on, ideation.agent.woke_on)", rows)  # fmt: skip
        conn.executemany("insert into ideation.agent_view (agent_id, day, stance, verdict, reason, thesis) values (%s, %s, %s, %s, %s, %s)"
                        " on conflict (agent_id, day) do update set stance = excluded.stance, verdict = excluded.verdict, reason = excluded.reason, thesis = excluded.thesis", views)  # fmt: skip
        conn.executemany("insert into ideation.agent_event (agent_id, day, kind, text, url) values (%s, %s, %s, %s, %s) on conflict do nothing",
                        [(R.agent_id(e.company_id), day, e.kind, e.text, e.url) for e in events if e.company_id in table.index])  # fmt: skip
    return {"agents": len(rows), "full": len(table), "price": len(rows) - len(table), "views changed": len(views), "events": len(events)}


def prune(data_dir: Path) -> None:
    """Drop the daily run's own old snapshots. Only folders this command marked are ever removed."""
    mine = sorted(p.parent for p in (data_dir / "snapshots").glob("*/.daily"))
    for p in mine[:-KEEP_SNAPSHOTS]:
        shutil.rmtree(p)


def daily_cmd(
    skip_data: Annotated[bool, typer.Option("--skip-data", help="Use the latest snapshot and scores as they are.")] = False,
    draft: Annotated[bool, typer.Option("--draft", help="Decide and write the report, record nothing.")] = False,
    wake: Annotated[int, typer.Option(help="Full studies this evening.")] = WAKE,
    workers: Annotated[int, typer.Option(help="Processes for the full studies.")] = build.WORKERS,
) -> None:
    """The evening run: all agents, all holdings, all candidates."""
    from ideation.agents import base as research
    from ideation.config import get_settings, load_methodology
    from ideation.db.writer import Writer
    from ideation.ideas.persist import latest_predict_run
    from ideation.lake import queries as Q
    from ideation.lake.adapter import LakeMode, LakeReader
    from ideation.logs import setup_logging
    from ideation.portfolio.config import load_costs
    from ideation.runs import RunRegistry
    from ideation.swarm.report import write
    from ideation.tools import alerts as A
    from ideation.tools.market_hours import HOLIDAYS_2027
    from ideation.weekly.run import _bars, _opens, _ranks

    settings, t0 = get_settings(), time.perf_counter()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    today = datetime.now().date()

    def say(msg: str) -> None:
        typer.echo(f"[{time.perf_counter() - t0:5.0f} s] {msg}")

    bars = _bars(settings, Q)
    with Writer.from_settings(settings).connect() as conn:
        last = conn.execute("select max(as_of) from ideation.run where kind = 'daily' and status = 'ok' and not (params->>'draft')::boolean").fetchone()[0]
    newest = pd.Timestamp(bars["date"].max()).date()
    if last and newest <= last and not draft:
        say(f"no closing prices newer than {last:%d %b %Y}: nothing to decide")
        return
    bad = [g for g in (gates.prices_fresh(bars, today, HOLIDAYS_2027), gates.day_complete(bars)) if not g.ok]
    if bad:
        typer.echo("; ".join(f"{g.name}: {g.detail}" for g in bad), err=True)
        raise typer.Exit(2)
    before = {p.name for p in (settings.data_dir / "snapshots").glob("*")}
    if not readable(ABROAD):
        typer.echo(f"the prices of the foreign companies cannot be read ({ABROAD}). Nothing was decided. If macOS asks, allow Python to open the Desktop folder.", err=True)
        raise typer.Exit(2)
    if not skip_data:
        for group in STEPS:
            for args in group:
                try:
                    say(f"{' '.join(args)}: {call(args, settings.logs_dir / 'daily' / today.isoformat()):.0f} s")
                except WeeklyError as exc:
                    typer.echo(str(exc), err=True)
                    raise typer.Exit(1) from exc
    base, costs = research.load(settings), load_costs(settings.config_dir)
    if base.snap_id not in before:
        (settings.data_dir / "snapshots" / base.snap_id / ".daily").touch()
    day, table = base.as_of, base.table
    if day != newest and not draft:
        typer.echo(f"the snapshot is of {day} but closing prices go to {newest}: run without --skip-data", err=True)
        raise typer.Exit(2)
    with Writer.from_settings(settings).connect() as conn:
        found = latest_predict_run(conn)
        if found is None or found[1] != day:
            typer.echo(f"the scores are not from {day}: run without --skip-data", err=True)
            raise typer.Exit(2)
        ranks = _ranks(conn, found[0])
        pool = B.pool(table, ranks["3M"])
        with RunRegistry(conn).track("daily", config_hash=load_methodology().config_hash, as_of=day, snap_id=base.snap_id, force=True, params={"predict_run": found[0], "draft": draft}) as run:
            filled = [] if draft else fill(conn, base.prices, costs)
            trades = T.read(conn, "model")
            held, realised = T.positions(trades, base.prices)
            queue = {} if draft else waiting(conn)
            worth = T.cash(trades) + sum(p.value for p in held)
            calls = _opens(conn, day)
            before = {int(a.split(":")[1]): dict(s) for a, s in conn.execute("select agent_id, state from ideation.agent where tier = 'full'").fetchall()}
            known = {int(a.split(":")[1]): dict(s) for a, s in conn.execute("select agent_id, thesis from ideation.agent where tier = 'full' and thesis <> '{}'").fetchall()}
            first = {int(a.split(":")[1]): v for a, v in conn.execute("select distinct on (agent_id) agent_id, verdict from ideation.agent_view where verdict is not null and agent_id like 'IND:%' order by agent_id, day").fetchall()}
            since = (last or day - timedelta(days=3)).isoformat()
            with LakeReader.from_settings(settings, LakeMode.LIVE).session() as ses:
                news = ses.copy_arrow(Q.AGENT_ANNOUNCEMENTS, {"ids": [int(i) for i in table.index], "since": since}).to_pandas()
                holders = ses.copy_arrow(Q.AGENT_FUND_HOLDERS, {"since": day - timedelta(days=200)}).to_pandas()
            funds = schemes(holders)
            events = [*L.price_events(base.prices, table), *L.news_events(news, table["symbol"].to_dict()), *L.report_events(table, before)]
            must = {p.company_id for p in held} | set(queue) | {o.company_id for o in calls} | {int(i) for i in pool.index[pool["rank"] >= B.ENTER]}
            want = L.to_wake([e for e in events if e.company_id in table.index], must & set(table.index), wake)
            others = L.the_rest([int(i) for i in table.index], set(want), set(known))[: max(0, wake - len(want))]
            say(f"{len(table)} companies looked at, {len(events)} events; full study of {len(want)} with news or in play and {len(others)} others")
            pages, failed = build.dossiers([*want, *others], today, workers=workers)
            if len(failed) > 0.05 * max(1, len(want)):
                raise RuntimeError(f"{len(failed)} company pages failed, the first: {failed[0]}")
            theses = {i: thesis_of(d) for i, d in pages.items()}
            say(f"{len(pages)} studies done")
            for i, why in failed:
                say(f"study failed: {table['symbol'].get(i, i)}, {why}")

            abroad = W.study(ABROAD, R.abroad(ABROAD, R.TOTAL - len(table)), workers)
            verdicts = {i: t.get("verdict") for i, t in (known | theses).items()}
            home, world = W.home_votes(table, verdicts, tradable(table)), W.votes(abroad)
            say(f"{len(abroad)} foreign agents studied; warned: {sum(v['warns'] for v in home.values())} industries in India, {sum(v['warns'] for v in world.values())} abroad")
            market = build.typical_share(base)
            sold = {int(c): d.isoformat() for c, d in conn.execute("select company_id, max(as_of) from ideation.recommendation where source = 'daily' and action = 'EXIT' and side = 'long' and as_of > %s group by 1", (day - timedelta(days=P.COOL_OFF),)).fetchall()}
            issue = {int(r["company_id"]): r for r in frame(conn, "select company_id, issued_at, levels from ideation.recommendation where source = 'daily' and action = 'NEW' order by rec_id").to_dict("records")}
            busy = {int(c): d for c, d in conn.execute("select company_id, max(day) from ideation.trade where book = 'model' group by 1").fetchall()}
            names, mine = {}, []
            for p in held:
                action, _, share = queue.get(p.company_id, ("", "", 0.0))
                if action == "EXIT":
                    continue  # sold already, only waiting for its price
                r = issue[p.company_id]
                o = P.Open(p.company_id, p.symbol, "3M", "long", issued_on(r["issued_at"]), r["levels"], "open")
                view = build.view_of(base, p.company_id, ranks, pages.get(p.company_id), o, market=market, paid=(p.first, p.cost))
                names[p.company_id] = _name(base, pool, p.company_id, view, funds, home, world)
                rest = int((base.prices.sessions > pd.Timestamp(busy[p.company_id])).sum()) >= B.REST
                mine.append(B.Held(p.company_id, p.symbol, o.issued, p.value / worth, p.close / p.cost - 1, r["levels"], rest))
                if action:
                    mine[-1] = replace(mine[-1], weight=share, waiting="Its order from an earlier evening waits for a closing price.")
            for i, (action, symbol, share) in queue.items():
                if action == "NEW" and i not in names:
                    names[i] = _name(base, pool, i, build.view_of(base, i, ranks, pages.get(i), None), funds, home, world)
                    mine.append(B.Held(i, symbol, issued_on(issue[i]["issued_at"]), share, 0.0, issue[i]["levels"], waiting="Bought on an earlier evening; it waits for a closing price."))
            for i in [int(i) for i in pool.index[pool["rank"] >= B.ENTER]]:
                if i not in names:
                    names[i] = _name(base, pool, i, build.view_of(base, i, ranks, pages.get(i), None, sold=sold.get(i, "")), funds, home, world)
            orders = B.decide(names, mine, low_days(conn, table, day))
            ended = _other_exits(base, calls, ranks, pages, market, first, {(o.company_id, "3M") for o in orders})
            decided = {o.company_id: (o.action.lower(), o.reasons[0]) for o in orders if o.action != "WATCH"}
            trouble = {e.company_id: e.text for e in events if e.kind == "problem"}
            stances = {}
            for i, row in table.iterrows():
                i = int(i)
                th = theses.get(i) or known.get(i) or {}
                per = {"3M": pool["rank"].get(i), "1Y": ranks["1Y"].get(i)}
                s, why = L.stance(row, {k: None if v is None or pd.isna(v) else float(v) for k, v in per.items()}, th, decided.get(i))
                stances[i] = (s, "; ".join(x for x in (why, _own(th), f"to read: {trouble[i]}" if i in trouble else "") if x))
            hold = [a.text(v) for a, v in (A.due(A.stored(conn), table) if draft else A.check(conn, table))]
            stats: dict[str, Any] = {"decisions": dict(Counter(o.action for o in orders)), "studies": len(pages), "failed": len(failed)}
            if not draft:
                with conn.transaction():
                    n = _record(conn, run.run_id, day, orders, worth, ended)
                    stats |= {"recorded": n} | agents(conn, day, table, stances, theses, events, abroad)
            own, _ = T.positions(T.read(conn, "own"), base.prices)
            out = write(settings, base, day, draft, orders, names, held, worth, realised, filled, ended, events, table, own, _own_advice(own, base, pages, stances, market), hold, costs, stats, abroad, home, world)
            run.stats.update(stats | {"seconds": round(time.perf_counter() - t0, 1), "out": str(out)})
        if not draft:
            from ideation.ledger.marks import run_mark
            from ideation.pit.contract import PitStore

            run_mark(conn, PitStore.latest(settings.data_dir))
    if not draft:
        prune(settings.data_dir)
    say(json.dumps(stats))
    say(f"done: {out}")


def _name(base: Any, pool: pd.DataFrame, i: int, view: P.View, funds: pd.DataFrame, home: dict[str, Any], world: dict[str, Any]) -> B.Name:
    r = pool.loc[i]
    size = 3 if pd.isna(r["size"]) else int(r["size"])
    t = base.table.loc[i]
    f = funds.loc[i] if i in funds.index else None
    return B.Name(i, str(base.table.at[i, "symbol"]), None if pd.isna(r["rank"]) else float(r["rank"]), size, str(r["group"]), distance(base.prices.of(i)), view, bool(base.table.at[i, "sma50_gap"] > 0),
                  int(f["schemes"]) if f is not None else 0, int(f["small"]) if f is not None else 0, bool({t["industry_group"], t["industry"]} & B.CYCLICAL), W.crowd(str(t["industry_group"]), home, world),
                  L.stance(t, {"3M": None if pd.isna(r["rank"]) else float(r["rank"]), "1Y": view.rank.get("1Y")}, {"verdict": view.verdict}, None))  # fmt: skip


def _other_exits(base: Any, calls: list[P.Open], ranks: Any, pages: dict[int, Any], market: pd.Series, first: dict[int, str], covered: set[tuple[int, str]]) -> list[P.Decision]:
    """Calls of the weekly lists that end today. A call issued without a verdict is compared with the first one on file."""
    out = []
    for o in calls:
        if (o.company_id, o.horizon) in covered or o.company_id not in base.table.index:
            continue
        o = P.Open(**{**o.__dict__, "levels": {"verdict": first.get(o.company_id), **o.levels}})
        why = P.exits(o, build.view_of(base, o.company_id, ranks, pages.get(o.company_id), o, market=market))
        if why:
            out.append(P.Decision(o.company_id, o.symbol, o.horizon, "EXIT", o.side, tuple(why), levels=o.levels, issued=o.issued, excess=o.excess))
    return out


def _own_advice(own: list[T.Position], base: Any, pages: dict[int, Any], stances: dict[int, tuple[str, str]], market: pd.Series) -> dict[int, tuple[float | None, str]]:
    """For the owner's holdings: the stop by the same rule, and what the agent thinks."""
    from ideation.agents.stops import level

    out = {}
    for p in own:
        d = pages.get(p.company_id)
        now = level(base.prices.of(p.company_id), p.first, cautious=bool(d and d.get("thesis.verdict") == "cautious"), paid=(p.first, p.cost), market=market)
        s, why = stances.get(p.company_id, ("no view", ""))
        out[p.company_id] = (now[0] if now else None, "below its stop" if now and p.close < now[0] else f"{s}: {why}")
    return out


def _record(conn: Any, run_id: int, day: date, orders: list[B.Order], worth: float, ended: list[P.Decision]) -> int:
    recs = []
    for o in orders:
        levels = dict(o.levels) if o.action == "NEW" else {k: v for k, v in o.levels.items() if k in ("stop_pct", "verdict")}
        if o.action in ("NEW", "ADD"):
            levels["order"] = {"side": "buy", "rupees": round((o.target - o.now) * worth, 2)}
        elif o.action in ("TRIM", "EXIT"):
            levels["order"] = {"side": "sell", "part": 1.0 if o.action == "EXIT" else round(1 - o.target / o.now, 4)}
        recs.append(Rec(day, "3M", o.company_id, o.symbol, o.action, "long", None, None, round(o.target, 5), o.reasons, levels))
    recs += [Rec(day, d.horizon, d.company_id, d.symbol, "EXIT", d.side, None, None, None, d.reasons, {}) for d in ended]
    return record(conn, run_id, datetime.now(UTC), recs, "daily")[0]
