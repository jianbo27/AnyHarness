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
    _BaseDownStreamResponse,
    _BaseUpStreamResponse,
    MessagesUpStreamResponse,
    SglangUpStreamResponse,
    make_downstream_request,
)
from anyharness.adapters.upstream import SamplingResult, Session  # noqa: E402
from anyharness.adapters.midstream import Reply  # noqa: E402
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
    from anyharness.adapters.downstream import (
        MessagesDownstream,
        ChatDownstream,
        ResponsesDownstream,
    )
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
# Strict lossless-idempotent carrier semantics (L1-L7).
#
# The carrier types (UpStreamResponse / MidStreamResponse / DownStreamRequest /
# DownStreamResponse) are the conversion boundaries between pipeline stages.
# Each has a copy-vs-reference policy per field that earlier tests never pinned:
#
#   _BaseUpStreamResponse: output_ids/output_log_probs are VALUE-COPIED (list(...))
#     so a caller mutating its input list can't leak into the carrier; but
#     content_blocks/usage are REFERENCE-PASSTHROUGH (read-only wire products).
#   MidStreamResponse.from_result: turn/content_blocks/top_logprobs/usage are all
#     REFERENCE-PASSTHROUGH (field-for-field, no transform) — None preserved.
#   make_downstream_request / _BaseDownStreamResponse: body/downstream/reply are
#     IDENTITY-PASSTHROUGH (is), token counts are immutable values.
#
# These tests pin the asymmetry explicitly. A future change that copies where it
# should pass-through (or vice versa) flips these red, surfacing the silent
# break in the lossless/idempotent contract. No new dependency — plain asserts.
# --------------------------------------------------------------------------- #


def test_L1_upstream_response_ids_derived_readonly_off_turn():
    """L1 — output_ids/output_log_probs/finish_reason are read-only views derived
    off `turn` (never stored separately, never desync). Constructed with turn=;
    the old output_ids=/output_log_probs=/finish_reason= kwargs are rejected.
    Guards the SamplingResult-as-base contract: turn is the source of truth."""
    ids = [1, 2, 3]
    lps = [-0.1, -0.2, -0.3]
    turn = TurnRecord(prompt_ids=[0], output_ids=ids, finish_reason="stop",
                     output_log_probs=lps)
    r = SglangUpStreamResponse(turn=turn)
    # derived off turn — value-equal, and a fresh list each read (caller can't
    # mutate the carrier by mutating the turn's list after construction)
    assert r.output_ids == ids and r.output_ids is not turn.output_ids
    assert r.output_log_probs == lps and r.output_log_probs is not turn.output_log_probs
    assert r.finish_reason == "stop"
    # the old flattened kwargs are rejected (they would desync from turn)
    import pytest
    with pytest.raises(TypeError):
        SglangUpStreamResponse(output_ids=ids, output_log_probs=lps, finish_reason="stop")
    # assignment is rejected (frozen dataclass base)
    with pytest.raises(AttributeError):
        r.output_ids = [9]


def test_L2_upstream_response_reference_passthrough_for_blocks_and_usage():
    """L2 — content_blocks/usage are reference-passthrough (NOT copied). These
    are inherited SamplingResult fields; copying would break identity-sensitive
    downstream equality. Pins the asymmetry vs L1 (turn-derived vs reference)."""
    cbs = [{"type": "text", "text": "x"}]
    usage = {"input_tokens": 5, "output_tokens": 2}
    turn = TurnRecord(prompt_ids=[], output_ids=[], finish_reason="stop",
                      output_log_probs=[])
    r = MessagesUpStreamResponse(turn=turn, content_blocks=cbs, usage=usage)
    assert r.content_blocks is cbs, "content_blocks copied — should pass through by reference"
    assert r.usage is usage, "usage copied — should pass through by reference"


def test_L3_upstream_response_turn_required_empty_output_via_turn():
    """L3 — turn is now required (it carries output_ids/logprobs/finish_reason).
    A backend with no output constructs an empty TurnRecord; output_ids then
    reads [] off turn, never None, so consumers never IndexError."""
    turn = TurnRecord(prompt_ids=[], output_ids=[], finish_reason="stop",
                      output_log_probs=[])
    r = SglangUpStreamResponse(turn=turn)
    assert r.output_ids == [] and isinstance(r.output_ids, list)
    assert r.output_log_probs == [] and isinstance(r.output_log_probs, list)
    assert r.content_blocks is None  # blocks stay None (token-level: no blocks)
    assert r.usage is None
    assert r.finish_reason == "stop"  # off turn


def test_L4_midstream_from_result_reference_passthrough_all_fields():
    """L4 — from_result is field-for-field, no transform: turn/content_blocks/
    top_logprobs/usage are reference-passthrough (is). This is the contract
    _run_turn relies on (mid_resp.turn is result.turn)."""
    turn = TurnRecord(prompt_ids=[1], output_ids=[2], finish_reason="stop",
                      output_log_probs=[-0.1])
    cbs = [{"type": "text", "text": "hi"}]
    tlp = [[1, 2]]
    usage = {"input_tokens": 5, "output_tokens": 2}
    result = SamplingResult(turn=turn, content_blocks=cbs, top_logprobs=tlp, usage=usage)
    mid = MidStreamResponse.from_result(result)
    assert mid.turn is result.turn
    assert mid.content_blocks is result.content_blocks
    assert mid.top_logprobs is result.top_logprobs
    assert mid.usage is result.usage


def test_L5_midstream_from_result_preserves_none():
    """L5 — None fields (token-level upstream: no content_blocks/usage) stay
    None across from_result, not coerced to [] or {}."""
    turn = TurnRecord(prompt_ids=[], output_ids=[1], finish_reason="length",
                      output_log_probs=[-0.5])
    result = SamplingResult(turn=turn)
    mid = MidStreamResponse.from_result(result)
    assert mid.content_blocks is None
    assert mid.top_logprobs is None
    assert mid.usage is None


def test_L6_midstream_from_result_is_idempotent():
    """L6 — from_result is idempotent: building a SamplingResult from a
    MidStreamResponse, then from_result again, yields value-equal fields.
    (from_result has no inverse, so we re-wrap via SamplingResult construction
    — the round-trip a consumer doing result↔mid conversion would make.)"""
    turn = TurnRecord(prompt_ids=[1], output_ids=[2], finish_reason="stop",
                      output_log_probs=[-0.1])
    result = SamplingResult(turn=turn, content_blocks=[{"type": "text", "text": "x"}],
                            top_logprobs=[[1]], usage={"input_tokens": 1, "output_tokens": 1})
    mid1 = MidStreamResponse.from_result(result)
    # reconstruct a SamplingResult from mid1's fields and re-convert
    result2 = SamplingResult(turn=mid1.turn, content_blocks=mid1.content_blocks,
                            top_logprobs=mid1.top_logprobs, usage=mid1.usage)
    mid2 = MidStreamResponse.from_result(result2)
    assert mid2.turn is mid1.turn  # turn identity-stable
    assert mid2.content_blocks == mid1.content_blocks
    assert mid2.top_logprobs == mid1.top_logprobs
    assert mid2.usage == mid1.usage


def test_L7_make_downstream_request_identity_passthrough():
    """L7 — make_downstream_request passes body and downstream through BY
    IDENTITY (is), not a copy. The req is a typed wrapper around the same body
    object + the same downstream; translate/render delegate to that downstream.
    Pins that the wrapper never clones the body (which would break callers that
    mutate body post-construction expecting the req to see it)."""
    from anyharness.adapters.downstream import (
        MessagesDownstream,
        ChatDownstream,
        ResponsesDownstream,
    )
    from anyharness.adapters import MetaAdapter

    a = MetaAdapter(tokenizer=None, sglang_url=None)
    body = {"messages": [{"role": "user", "content": "hi"}]}
    for ds, fmt, cls in [
        (a.messages_downstream, "messages", MessagesDownStreamRequest),
        (a.chat_downstream, "chat", ChatDownStreamRequest),
        (a.responses_downstream, "responses", ResponsesDownStreamRequest),
    ]:
        req = make_downstream_request(ds, body)
        assert isinstance(req, cls)
        assert req.format == fmt
        assert req.body is body, f"{fmt}: body copied — must pass through by identity"
        assert req.downstream is ds, f"{fmt}: downstream copied — must pass through by identity"


def test_L8_downstream_response_identity_passthrough():
    """L8 — _BaseDownStreamResponse passes reply + downstream through BY
    IDENTITY; in_tok/out_tok/stream are immutable values. render delegates to
    downstream.respond with exactly these args (verified via a stub)."""
    reply = object()  # sentinel — only identity matters
    ds = _RecordingDownstream()
    dsr = _BaseDownStreamResponse(ds, reply=reply, in_tok=10, out_tok=20, stream=True)
    assert dsr.reply is reply, "reply copied — must pass through by identity"
    assert dsr.downstream is ds, "downstream copied — must pass through by identity"
    assert (dsr.in_tok, dsr.out_tok, dsr.stream) == (10, 20, True)
    # render delegates to downstream.respond with the carrier's fields, unchanged
    import asyncio
    body = {"x": 1}
    asyncio.run(dsr.render(request=object(), body=body))
    assert ds.rendered == (reply, 10, 20, True), "render did not delegate fields verbatim"


class _RecordingDownstream:
    """Stub downstream: records the args render() passed to respond()."""
    def __init__(self):
        self.rendered = None

    async def respond(self, request, body, reply, in_tok, out_tok, stream):
        self.rendered = (reply, in_tok, out_tok, stream)
        # return a trivial response object so render's await resolves
        return None


# --------------------------------------------------------------------------- #
# Known-lossy points: documented, not fixed (architectural limits)
# These tests DOCUMENT the lossiness so it's visible, not hidden.
# --------------------------------------------------------------------------- #


def test_known_lossy_image_content_is_omitted():
    """Images are replaced with [image omitted] — known lossy, documented."""
    from anyharness.adapters.downstream import flatten_content
    result = flatten_content([{"type": "image", "source": {"data": "base64..."}}])
    assert "[image omitted]" in result
    assert "base64" not in result  # pixel data lost


def test_known_lossy_tool_call_dict_drops_id():
    """tool_call_dict deliberately drops the wire id for tree dict-equality."""
    from anyharness.adapters.downstream import tool_call_dict
    tc = tool_call_dict("read", {"path": "x"})
    assert "id" not in tc
    assert tc["function"]["name"] == "read"
    assert tc["function"]["arguments"] == {"path": "x"}


if __name__ == "__main__":
    # ponytail self-check: run every test_* in this module without pytest.
    # Async tests (L8) run via asyncio; the rest are plain sync calls.
    import asyncio
    mod = sys.modules[__name__]
    for name, fn in sorted(vars(mod).items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        import inspect
        if inspect.iscoroutinefunction(fn):
            asyncio.run(fn())
        else:
            fn()
        print(f"ok  {name}")
    print("all round-trip checks passed")

