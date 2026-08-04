"""ChatUpstream: native HTTP (no litellm), tool-call + tool-free turns.

chat is message-level only (no token ids/logprobs). Both tool-call-replay and
tool-free turns POST to /chat/completions via aiohttp; the response is parsed
into content blocks. Mocks aiohttp ClientSession (same pattern as completions).
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters import upstream as C  # noqa: E402
from anyharness.adapters.upstream import Session  # noqa: E402
from anyharness.adapters.types import MidStreamRequest  # noqa: E402
from _fakes import FakeResp, HandlerSession  # noqa: E402

ENV = ("UPSTREAM_MODE", "ANYHARNES_UPSTREAM_URL", "ANYHARNES_UPSTREAM_API_KEY",
       "ANYHARNES_UPSTREAM_MODEL", "ANYHARNES_CHAT_ARGS_AS_DICT", "SLIME_SESSION_ID")


def _env(**kw):
    saved = {k: os.environ.get(k) for k in ENV}
    os.environ.update(UPSTREAM_MODE="chat", ANYHARNES_UPSTREAM_URL="http://127.0.0.1:1/v1",
                      ANYHARNES_UPSTREAM_API_KEY="t", ANYHARNES_UPSTREAM_MODEL="m", SLIME_SESSION_ID="b", **kw)
    return saved


def _restore(saved):
    for k, v in saved.items():
        (os.environ.pop if v is None else os.environ.__setitem__)(k, v)


def _chat_resp(content="hi", tool_calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def _run(monkeypatch, handler, *, body=None, prompt_ids=(1, 2, 3)):
    session = HandlerSession(handler)
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: session)
    saved = _env()
    try:
        from anyharness.adapters import MetaAdapter
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        a._inbound_auth = {}
        r = asyncio.run(a.upstream.sample(
            MidStreamRequest(translated=[{"role": "user", "content": "hi"}], tools_schema=None,
                             body=body or {"max_tokens": 8}, prompt_ids=[], inbound_auth={},
                             downstream_format="messages", session=Session(), session_id="b")))
        return r, session
    finally:
        _restore(saved)


def test_tool_free_turn_native_http(monkeypatch):
    r, session = _run(monkeypatch, lambda url, kw: FakeResp(200, _chat_resp("hi")))
    assert len(session.posts) == 1
    assert session.posts[0][0].endswith("/chat/completions")
    payload = session.posts[0][1]["json"]
    assert payload["model"] == "m"  # bare model name, no openai/ prefix
    assert r.content_blocks is not None
    assert r.turn.output_ids == []       # message-level: no ids
    assert r.turn.output_log_probs == []  # no logprobs
    assert r.usage == {"input_tokens": 7, "output_tokens": 3}


def test_tool_call_replay_native_http(monkeypatch):
    """Tool-call replay turns also POST directly (no litellm bypass)."""
    tc = [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"x"}'}}]
    msgs = [
        {"role": "user", "content": "read x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "x"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "X"},
    ]
    session = HandlerSession(lambda url, kw: FakeResp(200, _chat_resp("done", tool_calls=tc, finish="tool_calls")))
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: session)
    saved = _env()
    try:
        from anyharness.adapters import MetaAdapter
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        a._inbound_auth = {}
        r = asyncio.run(a.upstream.sample(MidStreamRequest(
            translated=msgs, tools_schema=None, body={"max_tokens": 8}, prompt_ids=[],
            inbound_auth={}, downstream_format="messages", session=Session(), session_id="b")))
        assert len(session.posts) == 1
        assert r.turn.output_ids == []
        assert r.turn.output_log_probs == []
    finally:
        _restore(saved)


def test_chat_upstream_error_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="chat upstream 503"):
        _run(monkeypatch, lambda url, kw: FakeResp(503, {"error": "down"}))
