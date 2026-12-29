# ruff: noqa: E501
"""The research API's guards and shapes, called in process with a stand-in engine. No database, no network."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from ideation.api import app as api

EVENTS = [{"type": "session", "id": "s1"}, {"type": "text", "text": "Hello"}, {"type": "sources", "items": [{"symbol": "TCS"}]},
          {"type": "done", "stop_reason": "end_turn"}]  # fmt: skip


class Engine:
    names = SimpleNamespace(one=lambda text: None)

    def ask(self, query: str, mode: str, sid: str | None) -> Any:
        if query == "boom":
            raise RuntimeError("secret detail")
        yield from EVENTS

    def dossiers(self, ids: list[int], mode: str) -> Any:
        raise AssertionError("an unknown company was looked up")

    def desk(self, q: str, sid: str | None) -> str:
        return "country" if "Brazil" in q else "research"


def call(app: Any, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], str]:
    h = {"host": "127.0.0.1:8100", "content-type": "application/json", **(headers or {})}
    url, _, query = path.partition("?")
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "path": url, "raw_path": url.encode(), "scheme": "http",
             "query_string": query.encode(), "headers": [(k.encode(), v.encode()) for k, v in h.items()], "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8100), "root_path": ""}  # fmt: skip
    sent: list[dict[str, Any]] = []
    asked = False

    async def receive() -> dict[str, Any]:
        nonlocal asked
        if asked:
            await asyncio.sleep(30)
        asked = True
        return {"type": "http.request", "body": b"" if body is None else json.dumps(body).encode(), "more_body": False}

    async def send(m: dict[str, Any]) -> None:
        sent.append(m)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()


@pytest.fixture
def app(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(api.State, "engine", property(lambda self: Engine()))
    return api.create_app(SimpleNamespace(data_dir=tmp_path), use_llm=False)


def test_health_and_request_id(app: Any) -> None:
    status, headers, body = call(app, "GET", "/health")
    assert status == 200 and json.loads(body) == {"ok": True} and len(headers["x-request-id"]) == 12


def test_only_this_computer_is_answered(app: Any) -> None:
    assert call(app, "GET", "/health", headers={"host": "evil.example"})[0] == 403
    assert "access-control-allow-origin" not in call(app, "GET", "/health", headers={"origin": "http://evil.example"})[1]
    assert call(app, "GET", "/health", headers={"origin": "http://localhost:3000"})[1]["access-control-allow-origin"] == "http://localhost:3000"


def test_chat_streams_one_json_event_a_line_and_hides_errors(app: Any) -> None:
    status, headers, body = call(app, "POST", "/api/chat/stream", {"query": "hi", "analysis_mode": "deep_research"})
    assert status == 200 and headers["content-type"].startswith("application/x-ndjson")
    assert [json.loads(x) for x in body.splitlines()] == EVENTS
    last = json.loads(call(app, "POST", "/api/chat/stream", {"query": "boom"})[2].splitlines()[-1])
    assert last["type"] == "error" and "secret" not in last["message"]


def test_query_route_and_bad_input(app: Any) -> None:
    out = json.loads(call(app, "POST", "/api/query", {"query": "hi"})[2])
    assert out["answer"] == "Hello" and out["session_id"] == "s1" and out["sources"] == [{"symbol": "TCS"}]
    assert call(app, "POST", "/api/query", {"query": "hi", "analysis_mode": "wild"})[0] == 422
    assert json.loads(call(app, "GET", "/api/route?q=Brazil")[2]) == {"desk": "country"}
    assert call(app, "GET", "/api/company/NOPE")[0] == 404
    assert call(app, "GET", "/api/pack")[0] == 404


def test_chat_is_limited_per_minute(app: Any) -> None:
    codes = [call(app, "POST", "/api/query", {"query": "hi"})[0] for _ in range(api.CHAT_PER_MINUTE + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}
    limit = api.Limiter()
    assert limit.allow("x", 1, 0.0) and not limit.allow("x", 1, 59.0) and limit.allow("x", 1, 61.0)


def test_a_published_pack_hides_the_draft_of_its_date(app: Any, tmp_path: Any) -> None:
    for day, kind in (("2026-12-18", "weekly_draft"), ("2026-12-24", "weekly_draft"), ("2026-12-24", "weekly")):
        d = tmp_path / "reports" / day / kind
        d.mkdir(parents=True)
        (d / "pack.json").write_text(json.dumps({"kind": kind}))
    assert json.loads(call(app, "GET", "/api/packs")[2]) == [{"as_of": "2026-12-24", "draft": False}, {"as_of": "2026-12-18", "draft": True}]
    assert json.loads(call(app, "GET", "/api/pack")[2]) == {"kind": "weekly"}
    assert json.loads(call(app, "GET", "/api/pack?as_of=2026-12-18")[2]) == {"kind": "weekly_draft"}


def _written(tmp_path: Any, kind: str, day: str, note: str) -> None:
    d = tmp_path / "reports" / day / kind
    d.mkdir(parents=True)
    (d / "daily.json").write_text(json.dumps({"as_of": day, "note": note}))


def test_a_recorded_evening_report_hides_its_draft(app, tmp_path):
    assert call(app, "GET", "/api/daily")[0] == 404
    _written(tmp_path, "daily_draft", "2026-12-28", "draft")
    _written(tmp_path, "daily", "2026-12-28", "recorded")
    _written(tmp_path, "daily_draft", "2026-12-24", "older")
    got = json.loads(call(app, "GET", "/api/daily")[2])
    assert got["note"] == "recorded" and [x["draft"] for x in got["dates"]] == [False, True]
    assert json.loads(call(app, "GET", "/api/daily?as_of=2026-12-24")[2])["note"] == "older"


@pytest.mark.parametrize("body", [
    {"symbol": "TCS", "day": "2026-12-01", "shares": 0, "price": 100},
    {"symbol": "TCS", "day": "2026-12-01", "shares": 5, "price": -1},
    {"symbol": "TCS", "day": "2026-12-01", "shares": 5, "price": 100, "side": "short"},
    {"symbol": "TCS", "day": "soon", "shares": 5, "price": 100},
])  # fmt: skip
def test_a_wrong_purchase_is_refused_before_the_database(app, body):
    assert call(app, "POST", "/api/trades", body)[0] == 422


def test_a_purchase_of_an_unknown_company_is_refused(app):
    assert call(app, "POST", "/api/trades", {"symbol": "NOPE", "day": "2026-12-01", "shares": 5, "price": 100})[0] == 404
