"""Self-checks for the Anthropic-messages response parsers (serverupstream).

Locks the two parsers the messages-mode upstream path consumes, AND that they
import into midstream's scope (the latent NameError fixed when they moved to
serverupstream.messages). No live upstream: the parsers are pure functions over
a captured Anthropic /v1/messages reply.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.upstream.serverupstream.messages import (
    _parse_messages_json,
    _consume_messages_sse,
)


def test_parse_messages_json_text_and_usage():
    data = {
        "content": [
            {"type": "thinking", "thinking": "reasoning", "signature": "sig"},
            {"type": "text", "text": "hello"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }
    text, stop, in_tok, out_tok, blocks = _parse_messages_json(data)
    assert text == "hello"
    assert stop == "end_turn"
    assert in_tok == 12 and out_tok == 3
    # blocks are upgraded via block_from_dict (text + thinking survive)
    types = [b.get("type") for b in blocks]
    assert "text" in types and "thinking" in types


def test_parse_messages_json_string_content():
    text, stop, in_tok, out_tok, blocks = _parse_messages_json({"content": "plain"})
    assert text == "plain"
    assert blocks == [{"type": "text", "text": "plain"}]
    assert in_tok == 0  # no usage -> 0, not crash


def test_parse_messages_json_tool_use_block_survives():
    """content_blocks must carry tool_use so the messages path recovers tool
    calls (parse_model_output would lose them)."""
    data = {"content": [
        {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "call_0", "name": "read", "input": {"path": "/x"}},
    ], "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}}
    _, _, _, _, blocks = _parse_messages_json(data)
    tu = next(b for b in blocks if b.get("type") == "tool_use")
    assert tu["id"] == "call_0" and tu["name"] == "read" and tu["input"] == {"path": "/x"}


def test_consume_messages_sse_reassembles_text_and_tool_use():
    """SSE deltas reassemble into the same content_blocks shape as the JSON path."""
    import types

    class _FakeContent:
        def __init__(self, lines):
            self._lines = [ln.encode() for ln in lines]

        def __aiter__(self):
            self._i = 0
            return self

        async def __anext__(self):
            if self._i >= len(self._lines):
                raise StopAsyncIteration
            v = self._lines[self._i]
            self._i += 1
            return v

    class _FakeResp:
        def __init__(self, lines):
            self.content = _FakeContent(lines)

    # a minimal Anthropic stream: one text block, one tool_use block, then end
    lines = [
        'data: {"type":"message_start","message":{"usage":{"input_tokens":5,"output_tokens":0}}}',
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}',
        'data: {"type":"content_block_stop","index":0}',
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c1","name":"r","input":{}}}',
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"p\\":1}"}}',
        'data: {"type":"content_block_stop","index":1}',
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}',
    ]
    import asyncio
    text, stop, in_tok, out_tok, blocks = asyncio.run(_consume_messages_sse(_FakeResp(lines)))
    assert text == "hi" and stop == "tool_use"
    assert in_tok == 5 and out_tok == 4
    tu = next(b for b in blocks if b.get("type") == "tool_use")
    assert tu["input"] == {"p": 1}  # partial_json reassembled into a dict


def test_parsers_resolve_in_midstream_scope():
    """The bare-name calls in _call_messages_upstream must resolve to these names
    at module scope (the latent NameError: the helpers moved to serverupstream
    but midstream called them without importing)."""
    import anyharness.adapters.midstream as m
    assert "_parse_messages_json" in vars(m) and "_consume_messages_sse" in vars(m)
    assert m._parse_messages_json is _parse_messages_json
    assert m._consume_messages_sse is _consume_messages_sse
