# ruff: noqa: E501
"""FastAPI application (``ideation serve``). It listens on this computer only and sends finished text, never raw model output."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ideation.agents.facts import fmt, jsonable
from ideation.agents.view import table_view, view

log = logging.getLogger("ideation.api")
ORIGINS = [f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (3000, 3001)]
HOSTS = re.compile(r"^(?:127\.0\.0\.1|localhost)(?::\d+)?$")
CHAT_PER_MINUTE, CALLS_PER_MINUTE = 20, 240
Mode = Literal["deep_research", "business", "summary"]


class Ask(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    analysis_mode: Mode = "deep_research"
    session_id: str | None = Field(default=None, max_length=64)


class Feedback(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)


class TaxLot(BaseModel):
    buy_date: date
    sell_date: date
    quantity: Decimal = Field(gt=0)
    buy_price: Decimal = Field(ge=0)
    sell_price: Decimal = Field(ge=0)
    charges: Decimal = Decimal(0)
    fmv_31jan2018: Decimal | None = None
    symbol: str = Field(default="", max_length=40)


class TaxAsk(BaseModel):
    lots: list[TaxLot] = Field(min_length=1, max_length=500)
    total_income: Decimal | None = Field(default=None, ge=0)
    unused_basic_exemption: Decimal = Field(default=Decimal(0), ge=0)


class AlertAsk(BaseModel):
    symbol: str = Field(min_length=1, max_length=80)
    measure: str = Field(max_length=40)
    above: bool
    level: float
    note: str = Field(default="", max_length=300)


class Limiter:
    """Calls per minute, for the whole process: there is one user."""

    def __init__(self) -> None:
        self.seen: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, kind: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.seen[kind]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


class State:
    def __init__(self, settings: Any, use_llm: bool) -> None:
        self.settings, self.use_llm = settings, use_llm
        self._engine: Any = None
        self.lock = threading.Lock()
        self.limits, self.hits, self.seconds = Limiter(), Counter(), Counter()

    @property
    def engine(self) -> Any:
        from ideation.agents.base import base_dir
        from ideation.chat.engine import Engine
        from ideation.pit.contract import PitStore

        with self.lock:
            snap = PitStore.latest(self.settings.data_dir).snap_id
            stale = self._engine is not None and self._engine.base.snap_id != snap and (base_dir(self.settings.data_dir, snap) / "meta.json").is_file()
            if self._engine is None or stale:  # a new weekly base replaces the old one without a restart
                self._engine = Engine(self.settings, use_llm=self.use_llm)
            return self._engine

    def one(self, text: str) -> Any:
        m = self.engine.names.one(text)
        if m is None:
            raise HTTPException(404, f"no listed company matches {text!r}")
        return m


def packs(settings: Any) -> list[dict[str, Any]]:
    """Written packs, newest first; a published pack hides the draft of the same date."""
    out = {}
    for kind in ("weekly_draft", "weekly"):
        for f in (settings.data_dir / "reports").glob(f"20??-??-??/{kind}/pack.json"):
            out[f.parents[1].name] = {"as_of": f.parents[1].name, "draft": kind != "weekly", "path": f}
    return [out[k] for k in sorted(out, reverse=True)]


def create_app(settings: Any = None, *, use_llm: bool = True) -> FastAPI:
    if settings is None:
        from ideation.config import get_settings

        settings = get_settings()
    st = State(settings, use_llm)

    @asynccontextmanager
    async def life(_: FastAPI) -> Any:
        threading.Thread(target=lambda: _warm(st), daemon=True).start()
        yield

    app = FastAPI(title="Research engine", version="1", lifespan=life)
    app.state.research = st

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Any:
        rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
        path = request.url.path
        chat = path in ("/api/query", "/api/chat/stream")
        if not HOSTS.match(request.headers.get("host", "")):  # a web page cannot reach this API through a renamed host
            response: Any = JSONResponse({"detail": "this API answers on this computer only"}, 403)
        elif not st.limits.allow("chat" if chat else "all", CHAT_PER_MINUTE if chat else CALLS_PER_MINUTE):
            response = JSONResponse({"detail": "too many requests; wait a minute"}, 429)
        else:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("request %s failed", rid)
                response = JSONResponse({"detail": f"something went wrong (request {rid})"}, 500)
        took = time.perf_counter() - t0
        name = "/".join(path.split("/")[:4])
        st.hits[(name, response.status_code)] += 1
        st.seconds[name] += took
        response.headers["x-request-id"] = rid
        log.info(json.dumps({"id": rid, "method": request.method, "path": path, "status": response.status_code, "ms": round(1000 * took)}))
        return response

    app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST", "DELETE"], allow_headers=["content-type"], expose_headers=["x-request-id"])
    _system(app, st)
    _chat(app, st)
    _research(app, st)
    _daily(app, st)
    _tools(app, st)
    return app


def _warm(st: State) -> None:
    try:
        st.engine.market()
    except Exception:
        log.exception("warm-up failed")


def _system(app: FastAPI, st: State) -> None:
    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/health/ready")
    def ready() -> Any:
        try:
            e = st.engine
            with e.reader.session():
                pass
            return {"ok": True, "prices_to": str(e.base.as_of), "language_model": e.llm is not None, "country_data": e.world.up()}
        except Exception as exc:
            return JSONResponse({"ok": False, "why": type(exc).__name__}, 503)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        out = ["# TYPE ideation_requests_total counter"]
        out += [f'ideation_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(st.hits.items())]
        out.append("# TYPE ideation_request_seconds_total counter")
        out += [f'ideation_request_seconds_total{{path="{p}"}} {x:.3f}' for p, x in sorted(st.seconds.items())]
        if st.engine.llm:
            out += ["# TYPE ideation_llm_usd_month gauge", f"ideation_llm_usd_month {st.engine.llm.spent_month():.4f}"]
        return "\n".join(out) + "\n"

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        e = st.engine
        found = packs(st.settings)
        return {
            "prices_to": str(e.base.as_of),
            "companies": len(e.base.table),
            "latest_pack": {k: v for k, v in found[0].items() if k != "path"} if found else None,
            "language_model": e.llm is not None,
            "chat_usd": round(e.llm.spent_month("chat"), 2) if e.llm else 0,
            "chat_cap_usd": st.settings.llm_chat_usd_month,
            "country_data": e.world.up(),
        }


def _chat(app: FastAPI, st: State) -> None:
    @app.post("/api/chat/stream")
    def stream(ask: Ask) -> StreamingResponse:
        def lines() -> Iterator[str]:
            try:
                for e in st.engine.ask(ask.query, ask.analysis_mode, ask.session_id):
                    yield json.dumps(e, ensure_ascii=False) + "\n"
            except Exception:
                log.exception("chat failed")
                yield json.dumps({"type": "error", "message": "something went wrong while answering"}) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"cache-control": "no-store"})

    @app.post("/api/query")
    def query(ask: Ask) -> dict[str, Any]:
        events = list(st.engine.ask(ask.query, ask.analysis_mode, ask.session_id))
        return {
            "session_id": events[0]["id"],
            "answer": "\n\n".join(e["text"] for e in events if e["type"] == "text"),
            "lookups": [e["summary"] for e in events if e["type"] == "tool_result"],
            "sources": [x for e in events if e["type"] == "sources" for x in e["items"]],
            "errors": [e["message"] for e in events if e["type"] == "error"],
        }

    @app.get("/api/route")
    def route(q: Annotated[str, Query(min_length=1, max_length=2000)], sid: Annotated[str | None, Query(max_length=64)] = None) -> dict[str, str]:
        return {"desk": st.engine.desk(q, sid)}

    @app.post("/api/feedback")
    def feedback(f: Feedback) -> dict[str, Any]:
        from ideation.db.writer import Writer

        with Writer.from_settings(st.settings).connect() as conn:
            conn.execute("insert into ideation.feedback (session_id, question, rating, comment) values (%s, %s, %s, %s)", (f.session_id, f.question, f.rating, f.comment))
        return {"ok": True}


def _research(app: FastAPI, st: State) -> None:
    @app.get("/api/packs")
    def pack_list() -> list[dict[str, Any]]:
        return [{k: v for k, v in p.items() if k != "path"} for p in packs(st.settings)]

    @app.get("/api/pack")
    def pack(as_of: Annotated[date | None, Query()] = None) -> Any:
        found = [p for p in packs(st.settings) if as_of is None or p["as_of"] == str(as_of)]
        if not found:
            raise HTTPException(404, "no weekly pack has been written yet: run `ideation weekly`")
        return JSONResponse(json.loads(found[0]["path"].read_text(encoding="utf-8")))

    @app.get("/api/companies")
    def companies(q: Annotated[str, Query(max_length=80)] = "", n: Annotated[int, Query(ge=1, le=50)] = 12) -> list[dict[str, Any]]:
        t = st.engine.base.table
        if q.strip():
            low = q.strip().lower()
            sym, name = t["symbol"].str.lower(), t["name"].str.lower()
            hit = sym.str.startswith(low) | name.str.contains(low, regex=False)
            t = t[hit].assign(first=(sym[hit] == low).astype(int) * 2 + name[hit].str.startswith(low).astype(int)).sort_values(["first", "mcap"], ascending=False)
        else:
            t = t.sort_values("mcap", ascending=False)
        return [{"company_id": int(i), "symbol": r["symbol"], "name": r["name"], "group": r["industry_group"]} for i, r in t.head(n).iterrows()]

    @app.get("/api/company/{symbol}")
    def company(symbol: str, mode: Mode = "deep_research") -> Any:
        from ideation.agents.dossier import shown

        d = st.engine.dossiers([st.one(symbol).company_id], mode)[0]
        out = view(d)
        names = {s.name for s in shown(d)} if mode != "deep_research" else set(d.sections)
        out["sections"] = [s for s in out["sections"] if s["name"] in names]
        return out

    @app.get("/api/company/{symbol}/prices")
    def prices(symbol: str, sessions: Annotated[int, Query(ge=20, le=1260)] = 504) -> dict[str, Any]:
        import numpy as np

        m = st.one(symbol)
        px = st.engine.base.prices.of(m.company_id)
        avg = {n: px.rolling(n).mean() for n in (50, 200)}
        x = px.tail(sessions)
        if not len(x):
            raise HTTPException(404, f"no prices for {m.symbol}")
        clean = lambda s: [None if not np.isfinite(v) else round(float(v), 2) for v in s.reindex(x.index)]  # noqa: E731
        return {"symbol": m.symbol, "dates": [str(d.date()) for d in x.index], "close": clean(x), "sma50": clean(avg[50]), "sma200": clean(avg[200])}

    @app.get("/api/market")
    def market() -> Any:
        return view(st.engine.market())

    @app.get("/api/risk")
    def risk(capital: Annotated[float, Query(gt=0, le=1e10)] = 1_000_000) -> Any:
        try:
            return view(st.engine.risk(capital))
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.get("/api/record")
    def record() -> dict[str, Any]:
        return {"markdown": st.engine.record()}

    @app.get("/api/screen")
    def screen(q: Annotated[str, Query(min_length=3, max_length=300)]) -> Any:
        from ideation.chat import screen as s

        x = s.run(q, st.engine.base.table, st.engine.base.as_of)
        if x is None:
            raise HTTPException(422, "name a measure, for example 'lowest P/E in cement', or ask for contrarian ideas")
        return {"title": x.title, "table": table_view(x.table)}

    @app.get("/api/docs-search")
    def docs(symbol: str, q: Annotated[str, Query(min_length=2, max_length=300)], k: Annotated[int, Query(ge=1, le=20)] = 8) -> Any:
        m = st.one(symbol)
        hits = st.engine.search(m.company_id, q, k)
        return {"symbol": m.symbol, "hits": [{"text": h.text, "cite": h.quote("").cite(), "date": jsonable(h.doc_date), "heading": h.heading, "matched_by": list(h.matched_by)} for h in hits]}


    @app.get("/api/docs-summary")
    def docs_summary(symbol: str, doc: Literal["concall_transcript", "annual_report", "concall_ppt"] = "concall_transcript") -> Any:
        from ideation.chat.engine import digest_parts, pages

        m = st.one(symbol)
        try:
            label, nodes = st.engine.digest(m.company_id, doc)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from None
        root, parts = digest_parts(nodes)
        return {"symbol": m.symbol, "label": label, "text": root.text, "parts": [{"pages": pages(n), "text": n.text} for n in parts]}


def _tools(app: FastAPI, st: State) -> None:
    @app.get("/api/market/status")
    def market_status() -> Any:
        from zoneinfo import ZoneInfo

        from ideation.tools.market_hours import status

        return status(datetime.now(UTC).astimezone(ZoneInfo("Asia/Kolkata"))).to_json()

    @app.post("/api/tax/calculate")
    def tax(ask: TaxAsk) -> Any:
        from ideation.tools.tax import Lot, TaxError, compute

        try:
            return jsonable(compute([Lot(**x.model_dump()) for x in ask.lots], ask.total_income, ask.unused_basic_exemption).to_json())
        except TaxError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/index")
    def index(symbols: Annotated[str, Query(min_length=1, max_length=1000)], weight: str = "equal") -> Any:
        from ideation.risk.cli import load_bench
        from ideation.tools.basket import basket

        ids = list(dict.fromkeys(st.one(x.strip()).company_id for x in symbols.split(",") if x.strip()))
        with st.engine.reader.session() as ses:
            bench = load_bench(ses)
        try:
            return view(basket(st.engine.base, bench, ids, weight))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/alerts")
    def alerts() -> list[dict[str, Any]]:
        from ideation.db.writer import Writer
        from ideation.tools import alerts as A

        with Writer.from_settings(st.settings).connect() as conn:
            now = {a.alert_id: v for a, v in A.check(conn, st.engine.base.table)}
            return [{**asdict(a), "text": a.text(now.get(a.alert_id)), "holds": a.alert_id in now} for a in A.stored(conn)]

    @app.post("/api/alerts")
    def add_alert(x: Annotated[AlertAsk, Body()]) -> dict[str, Any]:
        from ideation.db.writer import Writer
        from ideation.tools import alerts as A

        m = st.one(x.symbol)
        try:
            with Writer.from_settings(st.settings).connect() as conn:
                return {"alert_id": A.add(conn, st.engine.base.table, m.company_id, x.measure, x.above, x.level, x.note)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.delete("/api/alerts/{alert_id}")
    def drop_alert(alert_id: int) -> dict[str, Any]:
        from ideation.db.writer import Writer

        with Writer.from_settings(st.settings).connect() as conn:
            n = conn.execute("delete from ideation.alert where alert_id = %s", (alert_id,)).rowcount
        if not n:
            raise HTTPException(404, "no such alert")
        return {"ok": True}


def dailies(settings: Any) -> list[dict[str, Any]]:
    """Evening reports, newest first; a recorded one hides the draft of the same date."""
    out = {}
    for kind in ("daily_draft", "daily"):
        for f in (settings.data_dir / "reports").glob(f"20??-??-??/{kind}/daily.json"):
            out[f.parents[1].name] = {"as_of": f.parents[1].name, "draft": kind != "daily", "path": f}
    return [out[k] for k in sorted(out, reverse=True)]


class TradeAsk(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    side: Literal["buy", "sell"] = "buy"
    day: date
    shares: int = Field(gt=0, le=100_000_000)
    price: float = Field(gt=0, le=10_000_000)
    charges: float | None = Field(default=None, ge=0, le=100_000_000)


def _daily(app: FastAPI, st: State) -> None:
    """Daily decisions, the agents, and the owner's own purchases."""
    from ideation.db.writer import Writer
    from ideation.ledger import trades as T

    def open_db() -> Any:
        return Writer.from_settings(st.settings).connect()

    @app.get("/api/daily")
    def daily(as_of: Annotated[date | None, Query()] = None) -> Any:
        every = dailies(st.settings)
        found = [p for p in every if as_of is None or p["as_of"] == str(as_of)]
        if not found:
            raise HTTPException(404, "no daily report has been written yet: run `ideation daily`")
        return JSONResponse(json.loads(found[0]["path"].read_text(encoding="utf-8")) | {"dates": [{"as_of": p["as_of"], "draft": p["draft"]} for p in every]})

    @app.get("/api/agents")
    def agents(q: Annotated[str, Query(max_length=80)] = "", stance: Annotated[str, Query(max_length=40)] = "", tier: Literal["", "full", "price"] = "",
               page: Annotated[int, Query(ge=0, le=1000)] = 0) -> dict[str, Any]:  # fmt: skip
        where, args = ["active"], []
        if q.strip():
            where.append("(symbol ilike %s or name ilike %s or country = upper(%s))")
            args += [q.strip() + "%", f"%{q.strip()}%", q.strip()]
        for col, v in (("stance", stance), ("tier", tier)):
            if v:
                where.append(f"{col} = %s")
                args.append(v)
        cond = " and ".join(where)
        with open_db() as conn:
            tally = conn.execute("select tier, stance, count(*) from ideation.agent where active group by 1, 2 order by 1, 3 desc").fetchall()
            n = conn.execute(f"select count(*) from ideation.agent where {cond}", args).fetchone()[0]
            rows = conn.execute(f"select agent_id, symbol, name, country, tier, stance, reason, looked_on, woke_on from ideation.agent where {cond}"
                                " order by tier, (state->>'mcap')::float desc nulls last, (state->>'traded_value_3m_usd')::float desc nulls last, agent_id limit 50 offset %s", [*args, 50 * page]).fetchall()  # fmt: skip
        cols = ("agent_id", "symbol", "name", "country", "tier", "stance", "reason", "looked_on", "studied_on")
        return jsonable({"total": sum(x[2] for x in tally), "tally": [{"tier": a, "stance": b, "n": c} for a, b, c in tally], "found": n, "page": page, "agents": [dict(zip(cols, r, strict=True)) for r in rows]})

    @app.get("/api/agent/{agent_id}")
    def agent(agent_id: str) -> Any:
        with open_db() as conn:
            r = conn.execute("select agent_id, symbol, name, country, tier, stance, reason, thesis, state, looked_on, woke_on from ideation.agent where agent_id = %s", (agent_id,)).fetchone()
            if r is None:
                raise HTTPException(404, "no such agent")
            views = conn.execute("select day, stance, verdict, reason from ideation.agent_view where agent_id = %s order by day desc limit 60", (agent_id,)).fetchall()
            events = conn.execute("select day, kind, text, url from ideation.agent_event where agent_id = %s order by day desc, event_id desc limit 60", (agent_id,)).fetchall()
        cols = ("agent_id", "symbol", "name", "country", "tier", "stance", "reason", "thesis", "state", "looked_on", "studied_on")
        return jsonable(dict(zip(cols, r, strict=True)) | {"views": [dict(zip(("day", "stance", "verdict", "reason"), v, strict=True)) for v in views],
                                                          "events": [dict(zip(("day", "kind", "text", "url"), e, strict=True)) for e in events]})  # fmt: skip

    @app.get("/api/trades")
    def trades() -> Any:
        with open_db() as conn:
            t = T.read(conn, "own")
        return jsonable([{"trade_id": r.trade_id, "symbol": r.symbol, "day": r.day, "side": r.side, "shares": f"{r.shares:,}", "price": fmt(r.price, "inr"), "charges": fmt(r.charges, "inr")} for r in t.itertuples()])

    @app.post("/api/trades")
    def add_trade(x: Annotated[TradeAsk, Body()]) -> dict[str, Any]:
        import pandas as pd

        from ideation.portfolio.config import load_costs

        m = st.one(x.symbol)
        if x.day > datetime.now().date():
            raise HTTPException(422, "the day is in the future")
        with open_db() as conn:
            t = T.read(conn, "own")
            paid = T.charges(x.side, x.shares * x.price, load_costs(st.settings.config_dir)) if x.charges is None else x.charges
            new = {"trade_id": 10**12, "company_id": m.company_id, "symbol": m.symbol, "day": x.day, "side": x.side, "shares": x.shares, "price": x.price, "charges": paid, "rec_id": None}
            try:
                T.positions(pd.concat([t, pd.DataFrame([new])], ignore_index=True) if len(t) else pd.DataFrame([new]), st.engine.base.prices)
            except (ValueError, ZeroDivisionError):
                raise HTTPException(422, f"you held fewer than {x.shares} shares of {m.symbol} on that day") from None
            return {"trade_id": T.add(conn, "own", m.company_id, m.symbol, x.day, x.side, x.shares, x.price, paid)}

    @app.delete("/api/trades/{trade_id}")
    def drop_trade(trade_id: int) -> dict[str, Any]:
        with open_db() as conn:
            n = conn.execute("delete from ideation.trade where trade_id = %s and book = 'own'", (trade_id,)).rowcount
        if not n:
            raise HTTPException(404, "no such purchase or sale of yours")
        return {"ok": True}


def serve_cmd(port: int = 8100, llm: bool = True) -> None:
    """Start the research API on this computer (http://127.0.0.1:8100/docs)."""
    import uvicorn

    from ideation.config import get_settings
    from ideation.logs import setup_logging

    settings = get_settings()
    setup_logging(settings.logs_dir, settings.log_level, console=False)
    uvicorn.run(create_app(settings, use_llm=llm), host="127.0.0.1", port=port, log_level="warning")
