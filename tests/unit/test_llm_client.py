"""The language-model layer: caps are checked before sending, replies are cached, keys never leak."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ideation.config import Settings
from ideation.llm.client import (
    GUARD,
    AnthropicProvider,
    LlmBudgetExceeded,
    LlmClient,
    LlmError,
    OpenAIProvider,
    RawReply,
    scrub,
    validate,
)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["stance", "keys"],
    "properties": {
        "stance": {"type": "string", "enum": ["up", "down"]},
        "keys": {"type": "array", "items": {"type": "string"}},
    },
}
GOOD = json.dumps({"stance": "up", "keys": ["valuation.pe"]})


class Fake:
    def __init__(self, *script: Any, name: str = "fake", model: str = "gpt-5.5") -> None:
        self.script, self.name, self.model, self.seen = list(script), name, model, []

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int, effort: str) -> RawReply:
        self.seen.append((system, user))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return RawReply(step, 1000, 200)


def client(tmp_path: Path, *providers: Fake, **kw: Any) -> LlmClient:
    kw.setdefault("sleep", lambda s: None)
    return LlmClient(list(providers), tmp_path, **kw)


def ask(c: LlmClient, user: str = "<document>text</document>") -> Any:
    return c.json(task="t", version="1", system="Summarise.", user=user, schema=SCHEMA)


def test_reply_is_cached_across_clients_and_costs_nothing_again(tmp_path: Path) -> None:
    f = Fake(GOOD)
    first = ask(client(tmp_path, f))
    assert first.data["stance"] == "up" and first.usd == pytest.approx(1000 / 1e6 * 5 + 200 / 1e6 * 30)
    again = ask(client(tmp_path, f))
    assert again.cached and again.usd == 0 and len(f.seen) == 1
    assert f.seen[0][0].startswith(GUARD)


def test_run_cap_blocks_before_sending(tmp_path: Path) -> None:
    f = Fake(GOOD)
    with pytest.raises(LlmBudgetExceeded, match="run cap"):
        ask(client(tmp_path, f, max_usd_run=0.05))
    assert f.seen == []


def test_month_cap_counts_earlier_runs_of_this_month_only(tmp_path: Path) -> None:
    rows = [{"at": "2026-12-02T10:00:00+00:00", "usd": 9.95}, {"at": "2026-11-30T10:00:00+00:00", "usd": 500.0}]
    (tmp_path / "usage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    now = lambda: datetime(2026, 12, 29, tzinfo=UTC)  # noqa: E731
    f = Fake(GOOD)
    with pytest.raises(LlmBudgetExceeded, match="month cap"):
        ask(client(tmp_path, f, max_usd_month=10.0, now=now))
    assert f.seen == []
    assert ask(client(tmp_path, f, max_usd_month=20.0, now=now)).data


def test_retries_then_falls_back_to_the_next_provider(tmp_path: Path) -> None:
    waits: list[float] = []
    bad = Fake(*[LlmError("HTTP 503", retry=True)] * 4, name="openai")
    good = Fake(GOOD, name="anthropic", model="claude-opus-5-6")
    r = ask(client(tmp_path, bad, good, sleep=waits.append, max_usd_run=50))
    assert r.model == "claude-opus-5-6" and len(bad.seen) == 4 and waits == sorted(waits) and len(waits) == 3


def test_a_client_error_is_not_retried(tmp_path: Path) -> None:
    f = Fake(LlmError("HTTP 401"), GOOD)
    with pytest.raises(LlmError, match="401"):
        ask(client(tmp_path, f))
    assert len(f.seen) == 1


@pytest.mark.parametrize(
    "reply", ["not json", '{"stance":"sideways","keys":[]}', '{"stance":"up"}', '{"stance":"up","keys":[1]}']
)
def test_a_reply_that_breaks_the_schema_is_asked_again_and_never_cached(tmp_path: Path, reply: str) -> None:
    f = Fake(reply, GOOD)
    c = client(tmp_path, f)
    assert ask(c).data["stance"] == "up" and len(f.seen) == 2
    assert c.calls == 2 and c.spent_run == pytest.approx(2 * (0.005 + 0.006))


def test_openai_request_shape_and_empty_reply() -> None:
    sent: dict[str, Any] = {}

    def post(url: str, body: dict[str, Any], key: str, timeout: int) -> dict[str, Any]:
        sent.update(body)
        return {"choices": [{"message": {"content": GOOD}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    p = OpenAIProvider("sk-secretsecret", post=post)
    assert p.complete("s", "u", SCHEMA, 100, "low") == RawReply(GOOD, 7, 3)
    assert sent["response_format"]["json_schema"]["strict"] and sent["max_completion_tokens"] == 100
    assert "sk-secret" not in repr(p)
    p.post = lambda *a: {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    with pytest.raises(LlmError, match="length"):
        p.complete("s", "u", SCHEMA, 100, "low")


def test_anthropic_reply_and_refusal() -> None:
    seen: dict[str, Any] = {}
    reply = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=GOOD)],
                            usage=SimpleNamespace(input_tokens=5, output_tokens=2))  # fmt: skip
    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=lambda **k: seen.update(k) or reply)))
    p = AnthropicProvider("k", client=fake)
    assert p.complete("s", "u", SCHEMA, 100, "medium") == RawReply(GOOD, 5, 2)
    assert seen["output_config"]["format"]["schema"] == SCHEMA and seen["model"] == "claude-opus-5-6"
    reply.stop_reason = "refusal"
    with pytest.raises(LlmError, match="refusal"):
        p.complete("s", "u", SCHEMA, 100, "medium")


def test_scrub_and_validate() -> None:
    assert "abc123" not in scrub("Bearer abc123 and sk-proj-AAAABBBB", "abc123") and "AAAABBBB" not in scrub(
        "sk-proj-AAAABBBB"
    )
    with pytest.raises(LlmError, match="expected"):
        validate({"stance": True, "keys": []}, SCHEMA)


def test_no_key_means_no_client(tmp_path: Path) -> None:
    s = Settings(_env_file=None, data_dir=tmp_path, openai_api_key=None, anthropic_api_key=None)
    assert LlmClient.from_settings(s) is None
