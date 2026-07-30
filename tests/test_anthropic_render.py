"""Tests for the SSE/HTTP wire-rendering handlers in adapters/messages.py + chat.py + responses.py.

Drives the render functions through an aiohttp TestServer + TestClient to
capture SSE bytes. The repo style is plain `def test` + `asyncio.run` (no
pytest-asyncio), so each test wraps an async body in asyncio.run.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters import (  # noqa: E402
    _count_tokens,
    _render_response,
    _render_stream,
    _responses_sse_stream,
    _sse_stream,
)


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for chunk in text.split("\n\n"):
        ev = ""
        data = ""
        for line in chunk.split("\n"):
            if line.startswith("event: "):
                ev = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if ev and data:
            try:
                events.append((ev, json.loads(data)))
            except json.JSONDecodeError:
                events.append((ev, {}))
    return events


async def _run_handler(handler, *, method="POST", path="/x", body=None):
    app = web.Application()
    app.router.add_route(method, path, handler)
    async with TestClient(TestServer(app)) as client:
        async with client.request(method, path, json=body or {}) as resp:
            return await resp.text()


# --------------------------------------------------------------------------- #
# _render_response (pure dict)
# --------------------------------------------------------------------------- #


def test_render_response_shape():
    out = _render_response({"model": "m"}, [{"type": "text", "text": "hi"}],
                           "end_turn", 5, 2)
    assert out["type"] == "message" and out["role"] == "assistant"
    assert out["model"] == "m"
    assert out["content"] == [{"type": "text", "text": "hi"}]
    assert out["stop_reason"] == "end_turn"
    assert out["usage"] == {"input_tokens": 5, "output_tokens": 2}
    assert out["id"].startswith("msg_")
    assert out["stop_sequence"] is None


def test_render_response_model_fallback():
    out = _render_response({}, [], "stop", 0, 0)
    assert out["model"] == "slime-actor"


# --------------------------------------------------------------------------- #
# _render_stream (Anthropic Messages SSE)
# --------------------------------------------------------------------------- #


async def _stream_body(blocks, stop, in_tok, out_tok):
    async def h(request):
        return await _render_stream(request, blocks, stop, in_tok, out_tok)
    return await _run_handler(h)


def test_render_stream_full_lifecycle():
    text = asyncio.run(_stream_body(
        [{"type": "text", "text": "hello"},
         {"type": "tool_use", "id": "tu1", "name": "read", "input": {"path": "x"}}],
        "end_turn", 5, 2))
    types = [e for e, _ in _parse_sse(text)]
    assert types == [
        "message_start",
        "content_block_start", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop",
        "message_delta", "message_stop",
    ]


def test_render_stream_text_delta():
    text = asyncio.run(_stream_body([{"type": "text", "text": "hi there"}], "end_turn", 1, 2))
    delta = next(d for ev, d in _parse_sse(text) if ev == "content_block_delta")
    assert delta["delta"] == {"type": "text_delta", "text": "hi there"}


def test_render_stream_thinking_delta():
    text = asyncio.run(_stream_body([{"type": "thinking", "thinking": "pondering"}], "end_turn", 1, 1))
    delta = next(d for ev, d in _parse_sse(text) if ev == "content_block_delta")
    assert delta["delta"] == {"type": "thinking_delta", "thinking": "pondering"}


def test_render_stream_tool_use_delta():
    text = asyncio.run(_stream_body(
        [{"type": "tool_use", "id": "tu9", "name": "read", "input": {"p": 1}}],
        "tool_use", 1, 1))
    events = _parse_sse(text)
    start = next(d for ev, d in events if ev == "content_block_start")["content_block"]
    assert start["type"] == "tool_use" and start["id"] == "tu9" and start["name"] == "read"
    delta = next(d for ev, d in events if ev == "content_block_delta")
    assert delta["delta"]["type"] == "input_json_delta"
    assert json.loads(delta["delta"]["partial_json"]) == {"p": 1}


def test_render_stream_message_delta_carries_usage():
    text = asyncio.run(_stream_body([{"type": "text", "text": "x"}], "length", 7, 3))
    md = next(d for ev, d in _parse_sse(text) if ev == "message_delta")
    assert md["delta"]["stop_reason"] == "length"
    assert md["usage"] == {"input_tokens": 7, "output_tokens": 3}


# --------------------------------------------------------------------------- #
# _responses_sse_stream (Responses API SSE)
# --------------------------------------------------------------------------- #


async def _resp_body(resp):
    async def h(request):
        return await _responses_sse_stream(request, resp)
    return await _run_handler(h)


def test_responses_sse_lifecycle():
    resp = {"id": "r1", "status": "completed", "output": [
        {"type": "message", "id": "m1", "content": [{"type": "output_text", "text": "hi"}]}]}
    types = [e for e, _ in _parse_sse(asyncio.run(_resp_body(resp)))]
    assert types[0] == "response.created"
    assert types[1] == "response.in_progress"
    assert "response.output_item.added" in types
    assert "response.output_item.done" in types
    assert types[-1] == "response.completed"


def test_responses_sse_text_delta_done():
    resp = {"id": "r1", "status": "completed", "output": [
        {"type": "message", "id": "m1", "content": [{"type": "output_text", "text": "hello"}]}]}
    events = _parse_sse(asyncio.run(_resp_body(resp)))
    assert "response.output_text.delta" in [e for e, _ in events]
    done = next(d for ev, d in events if ev == "response.output_text.done")
    assert done["text"] == "hello"


def test_responses_sse_function_call():
    resp = {"id": "r1", "status": "completed", "output": [
        {"type": "function_call", "id": "fc1", "name": "read", "arguments": '{"path":"x"}'}]}
    types = [e for e, _ in _parse_sse(asyncio.run(_resp_body(resp)))]
    assert "response.function_call_arguments.delta" in types
    assert "response.function_call_arguments.done" in types


def test_responses_sse_incomplete_status():
    resp = {"id": "r1", "status": "incomplete", "output": []}
    events = _parse_sse(asyncio.run(_resp_body(resp)))
    assert events[-1][0] == "response.incomplete"


# --------------------------------------------------------------------------- #
# _sse_stream (chat-completions SSE) + _count_tokens
# --------------------------------------------------------------------------- #


async def _chat_body(chunks):
    async def h(request):
        return await _sse_stream(request, chunks)
    return await _run_handler(h)


def test_sse_stream_emits_chunks_and_done():
    text = asyncio.run(_chat_body([
        {"choices": [{"delta": {"content": "hi"}}]},
        {"choices": [{"delta": {"content": "!"}}]},
    ]))
    data_lines = [ln for ln in text.split("\n") if ln.startswith("data: ")]
    assert data_lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[len("data: "):]) for ln in data_lines[:-1]]
    assert payloads[0]["choices"][0]["delta"]["content"] == "hi"


def test_count_tokens_returns_zero():
    async def body():
        async def h(request):
            return await _count_tokens(request)
        app = web.Application()
        app.router.add_post("/ct", h)
        async with TestClient(TestServer(app)) as client:
            async with client.post("/ct", json={"messages": [{"role": "user", "content": "x"}]}) as resp:
                return await resp.json()
    data = asyncio.run(body())
    assert data == {"input_tokens": 0}
