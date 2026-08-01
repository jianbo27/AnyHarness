"""Tests for adapters/responses.py _respond_responses (the Responses wire renderer).

Driven through an aiohttp TestClient (version-stable byte capture), like
test_anthropic_render.py. No live model.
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

from anyharness.adapters.midstream import Reply  # noqa: E402
from anyharness.adapters.downstream.responses import _respond_responses  # noqa: E402


def _reply(mm: dict, fr: str = "stop") -> Reply:
    return Reply(manager_message=mm, finish_reason=fr, wire=(None, None))


async def _run(handler):
    app = web.Application()
    app.router.add_post("/r", handler)
    async with TestClient(TestServer(app)) as client:
        async with client.post("/r", json={}) as resp:
            return await resp.text()


def test_respond_text_json():
    async def h(request):
        return await _respond_responses(request, {"model": "m"},
                                         _reply({"role": "assistant", "content": "hi"}), 5, 2, False)
    text = asyncio.run(_run(h))
    resp = json.loads(text)
    assert resp["object"] == "response" and resp["status"] == "completed"
    assert resp["model"] == "m"
    assert resp["usage"] == {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
    # output has a message item with output_text
    msg = [o for o in resp["output"] if o.get("type") == "message"][0]
    assert msg["content"] == [{"type": "output_text", "text": "hi"}]
    assert resp["id"].startswith("resp_")


def test_respond_tool_calls_stringified():
    mm = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "read", "arguments": {"path": "x"}}}]}
    async def h(request):
        return await _respond_responses(request, {}, _reply(mm, "tool_calls"), 1, 1, False)
    resp = json.loads(asyncio.run(_run(h)))
    fc = [o for o in resp["output"] if o.get("type") == "function_call"][0]
    assert fc["name"] == "read" and fc["call_id"] == "c1"
    assert isinstance(fc["arguments"], str) and json.loads(fc["arguments"]) == {"path": "x"}


def test_respond_tool_call_synthesizes_call_id():
    """tool_call with no id (tree drops it) -> call_id synthesized, not empty."""
    mm = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "read", "arguments": {"path": "x"}}}]}  # no id
    async def h(request):
        return await _respond_responses(request, {}, _reply(mm, "tool_calls"), 1, 1, False)
    resp = json.loads(asyncio.run(_run(h)))
    fc = [o for o in resp["output"] if o.get("type") == "function_call"][0]
    assert fc["call_id"], "call_id must be synthesized, not empty"
    assert fc["call_id"].startswith("call_")


def test_respond_reasoning_item():
    mm = {"role": "assistant", "content": "ans", "reasoning_content": "thinking"}
    async def h(request):
        return await _respond_responses(request, {}, _reply(mm), 1, 1, False)
    resp = json.loads(asyncio.run(_run(h)))
    rs = [o for o in resp["output"] if o.get("type") == "reasoning"][0]
    assert rs["summary"] == [{"type": "summary_text", "text": "thinking"}]


def test_respond_incomplete_status():
    mm = {"role": "assistant", "content": "partial"}
    async def h(request):
        return await _respond_responses(request, {}, _reply(mm, "length"), 1, 1, False)
    resp = json.loads(asyncio.run(_run(h)))
    assert resp["status"] == "incomplete"


def test_respond_stream_emits_lifecycle():
    mm = {"role": "assistant", "content": "hi"}
    async def h(request):
        return await _respond_responses(request, {}, _reply(mm), 1, 1, True)
    text = asyncio.run(_run(h))
    # SSE: event: <type> lines; collect the event types in order
    types = [ln[len("event: "):] for ln in text.split("\n") if ln.startswith("event: ")]
    assert types[0] == "response.created"
    assert types[1] == "response.in_progress"
    assert "response.output_item.added" in types
    assert types[-1] == "response.completed"


def test_respond_model_fallback():
    async def h(request):
        return await _respond_responses(request, {}, _reply({"role": "assistant", "content": "x"}), 0, 0, False)
    resp = json.loads(asyncio.run(_run(h)))
    assert resp["model"] == "slime-actor"  # default when body omits model


def test_respond_empty_content():
    """A reply with no content/tool_calls still yields a message item (no crash)."""
    async def h(request):
        return await _respond_responses(request, {}, _reply({"role": "assistant", "content": ""}), 0, 0, False)
    resp = json.loads(asyncio.run(_run(h)))
    msg = [o for o in resp["output"] if o.get("type") == "message"][0]
    assert msg["content"] == []
