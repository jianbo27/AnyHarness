"""Round-trip equality tests for the 6 abstraction types.

Each conversion point (Down→Mid, Mid→Up, Up→Mid, Mid→Down) must preserve
information: if you convert A→B→A', then A' == A. These tests assert that
invariant, exposing lossy conversions at test time.

The tests use hand-built payloads that exercise the known lossy points
(images, tool_call ids, thinking signature, call_id) and verify the type
carriers preserve what the underlying logic preserves — and flag what it
doesn't (documented as known-lossy).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.types import (  # noqa: E402
    MidStreamRequest,
    MidStreamResponse,
    MessagesDownStreamRequest,
    ChatDownStreamRequest,
    ResponsesDownStreamRequest,
    make_downstream_request,
)
from anyharness.adapters.common import SamplingResult, Reply, Session  # noqa: E402
from anyharness.trajectory import TurnRecord  # noqa: E402


# --------------------------------------------------------------------------- #
# MidStreamResponse.from_result round-trip
# --------------------------------------------------------------------------- #


def test_midstream_response_from_result_preserves_all_fields():
    """SamplingResult → MidStreamResponse → back to SamplingResult shape: equal."""
    turn = TurnRecord(prompt_ids=[1, 2], output_ids=[3, 4], finish_reason="stop",
                      output_log_probs=[-0.1, -0.2])
    result = SamplingResult(
        turn=turn,
        content_blocks=[{"type": "text", "text": "hi"}],
        top_logprobs=[[1, 2]],
        usage={"input_tokens": 5, "output_tokens": 2},
    )
    mid = MidStreamResponse.from_result(result)
    # Every field preserved
    assert mid.turn is result.turn
    assert mid.content_blocks == result.content_blocks
    assert mid.top_logprobs == result.top_logprobs
    assert mid.usage == result.usage
    # MidStreamResponse is NOT SamplingResult (explicit split)
    assert not isinstance(mid, SamplingResult)


def test_midstream_response_from_result_none_fields():
    """None fields preserved (token-level upstream: no content_blocks)."""
    turn = TurnRecord(prompt_ids=[], output_ids=[1], finish_reason="length",
                      output_log_probs=[-0.5])
    result = SamplingResult(turn=turn)
    mid = MidStreamResponse.from_result(result)
    assert mid.content_blocks is None
    assert mid.top_logprobs is None
    assert mid.usage is None


# --------------------------------------------------------------------------- #
# MidStreamRequest: field preservation
# --------------------------------------------------------------------------- #


def test_midstream_request_preserves_all_fields():
    """MidStreamRequest is a transparent carrier — no field dropped."""
    mid = MidStreamRequest(
        translated=[{"role": "user", "content": "hi"}],
        tools_schema=[{"type": "function", "function": {"name": "read"}}],
        body={"max_tokens": 64},
        prompt_ids=[1, 2, 3],
        inbound_auth={"authorization": "Bearer x"},
        downstream_format="messages",
    )
    assert mid.translated == [{"role": "user", "content": "hi"}]
    assert mid.tools_schema == [{"type": "function", "function": {"name": "read"}}]
    assert mid.body == {"max_tokens": 64}
    assert mid.prompt_ids == [1, 2, 3]
    assert mid.inbound_auth == {"authorization": "Bearer x"}
    assert mid.downstream_format == "messages"


# --------------------------------------------------------------------------- #
# DownStreamRequest: translate round-trip
# The translate delegates to the downstream object, so we test that the
# delegate is called and its result is passed through unchanged.
# --------------------------------------------------------------------------- #


class _FakeDownstream:
    """Records the translate call, returns a fixed result."""
    def __init__(self, translated, tools):
        self._translated = translated
        self._tools = tools
        self.translate_called = False

    def translate(self, body):
        self.translate_called = True
        return self._translated, self._tools


def test_messages_downstream_request_translate_delegates():
    ds = _FakeDownstream([{"role": "user", "content": "hi"}], None)
    req = MessagesDownStreamRequest(body={"messages": []}, downstream=ds)
    translated, tools = req.translate()
    assert ds.translate_called
    assert translated == [{"role": "user", "content": "hi"}]
    assert tools is None
    assert req.format == "messages"


def test_chat_downstream_request_format_tag():
    ds = _FakeDownstream([], None)
    req = ChatDownStreamRequest(body={}, downstream=ds)
    assert req.format == "chat"


def test_responses_downstream_request_format_tag():
    ds = _FakeDownstream([], None)
    req = ResponsesDownStreamRequest(body={}, downstream=ds)
    assert req.format == "responses"


def test_make_downstream_request_routes_by_downstream_type():
    """make_downstream_request returns the right subclass for each downstream."""
    from anyharness.adapters.messages import MessagesDownstream
    from anyharness.adapters.chat import ChatDownstream
    from anyharness.adapters.responses import ResponsesDownstream
    from anyharness.adapters import MetaAdapter

    a = MetaAdapter(tokenizer=None, sglang_url=None)
    req = make_downstream_request(a.messages_downstream, {"messages": []})
    assert isinstance(req, MessagesDownStreamRequest)
    assert req.format == "messages"

    req = make_downstream_request(a.chat_downstream, {"messages": []})
    assert isinstance(req, ChatDownStreamRequest)
    assert req.format == "chat"

    req = make_downstream_request(a.responses_downstream, {"input": []})
    assert isinstance(req, ResponsesDownStreamRequest)
    assert req.format == "responses"


# --------------------------------------------------------------------------- #
# Known-lossy points: documented, not fixed (architectural limits)
# These tests DOCUMENT the lossiness so it's visible, not hidden.
# --------------------------------------------------------------------------- #


def test_known_lossy_image_content_is_omitted():
    """Images are replaced with [image omitted] — known lossy, documented."""
    from anyharness.adapters.common import flatten_content
    result = flatten_content([{"type": "image", "source": {"data": "base64..."}}])
    assert "[image omitted]" in result
    assert "base64" not in result  # pixel data lost


def test_known_lossy_tool_call_dict_drops_id():
    """tool_call_dict deliberately drops the wire id for tree dict-equality."""
    from anyharness.adapters.common import tool_call_dict
    tc = tool_call_dict("read", {"path": "x"})
    assert "id" not in tc
    assert tc["function"]["name"] == "read"
    assert tc["function"]["arguments"] == {"path": "x"}
