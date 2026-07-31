"""ChatUpstream: tool-call replays and tool-free turns both go through litellm.

Chat is message-level only (no token ids, no logprobs). Both tool-call-replay
turns and tool-free turns take the single litellm path; the result carries
content_blocks and empty output_ids/output_log_probs.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ENV = ("UPSTREAM_MODE", "SLIME_CHAT_BASE_URL", "SLIME_CHAT_API_KEY",
       "SLIME_CHAT_MODEL", "SLIME_CHAT_ARGS_AS_DICT", "SLIME_SESSION_ID")


def _env(**kw):
    saved = {k: os.environ.get(k) for k in ENV}
    os.environ.update(UPSTREAM_MODE="chat", SLIME_CHAT_BASE_URL="http://127.0.0.1:1/v1",
                      SLIME_CHAT_API_KEY="t", SLIME_CHAT_MODEL="m", SLIME_SESSION_ID="b", **kw)
    return saved


def _restore(saved):
    for k, v in saved.items():
        (os.environ.pop if v is None else os.environ.__setitem__)(k, v)


class _S:
    sampling_defaults = {}
    max_context_tokens = 0


def _litellm_resp(content="hi", tool_calls=None, finish="stop"):
    class _M:
        pass
    _M.content = content
    _M.role = "assistant"
    _M.tool_calls = tool_calls
    class _Ch:
        message = _M()
        finish_reason = finish
        logprobs = None
    class _R:
        choices = [_Ch()]
        usage = type("U", (), {"prompt_tokens": 7, "completion_tokens": 3})()
    return _R()


def test_tool_free_turn_uses_litellm(monkeypatch):
    import litellm
    from anyharness.adapters import MetaAdapter

    called = []
    async def fake_acompletion(**kw):
        called.append(kw)
        return _litellm_resp("hi")
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    saved = _env()
    try:
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        a._inbound_auth = {}
        r = asyncio.run(a.upstream.sample([{"role": "user", "content": "hi"}], None, {"max_tokens": 8}, _S(), "b"))
        assert len(called) == 1, "tool-free turn must use litellm"
        assert r.content_blocks is not None
        assert r.turn.output_ids == []       # message-level: no ids
        assert r.turn.output_log_probs == []  # no logprobs
        assert r.usage == {"input_tokens": 7, "output_tokens": 3}
    finally:
        _restore(saved)


def test_tool_call_replay_uses_litellm(monkeypatch):
    """Tool-call replay turns also go through litellm (no raw-HTTP bypass)."""
    import litellm
    from anyharness.adapters import MetaAdapter

    called = []
    async def fake_acompletion(**kw):
        called.append(kw)
        return _litellm_resp("done", finish="tool_calls")
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    saved = _env()
    try:
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        a._inbound_auth = {}
        msgs = [
            {"role": "user", "content": "read x"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "x"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "X"},
        ]
        r = asyncio.run(a.upstream.sample(msgs, None, {"max_tokens": 8}, _S(), "b"))
        assert len(called) == 1, "tool-call replay must use litellm (no raw bypass)"
        assert r.turn.output_ids == []        # no ids captured
        assert r.turn.output_log_probs == []
    finally:
        _restore(saved)


def test_chat_mode_no_logprobs_env(monkeypatch):
    """SLIME_CHAT_LOGPROBS is a no-op in chat mode now."""
    import litellm
    from anyharness.adapters import MetaAdapter

    called = []
    async def fake_acompletion(**kw):
        called.append(kw)
        return _litellm_resp("hi")
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    saved = _env()
    os.environ["SLIME_CHAT_LOGPROBS"] = "1"  # ignored now
    try:
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        a._inbound_auth = {}
        r = asyncio.run(a.upstream.sample([{"role": "user", "content": "hi"}], None, {"max_tokens": 8}, _S(), "b"))
        # logprobs was NOT requested
        assert "logprobs" not in called[0]
        assert r.turn.output_log_probs == []
    finally:
        os.environ.pop("SLIME_CHAT_LOGPROBS", None)
        _restore(saved)
