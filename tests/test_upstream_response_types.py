"""Unit tests for the UpStream Request/Response OOP (types.py).

Locks the OOP layer wired into sample() in the refactor: the SamplingUpStream
response subclasses inherit SamplingResult as a base, derive
output_ids/output_log_probs/finish_reason read-only off `turn`, and the
ServerUpStream response subtree carries content_blocks/usage. Also pins the
UpStreamRequest Protocol satisfaction (MidStreamRequest IS-A) and the per-mode
tags. Pure-construction unit tests — no aiohttp, no network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.trajectory import TurnRecord
from anyharness.adapters.upstream import SamplingResult, Session
from anyharness.adapters.types import (
    UpStreamResponse,
    UpStreamRequest,
    MidStreamRequest,
    MidStreamResponse,
    # Sampling subtree (token-level, TITO):
    SamplingUpStreamResponse,
    SglangUpStreamResponse,
    MintUpStreamResponse,
    TinkerUpStreamResponse,
    CompletionsUpStreamResponse,
    SamplingUpStreamRequest,
    SglangUpStreamRequest,
    MintUpStreamRequest,
    TinkerUpStreamRequest,
    CompletionsUpStreamRequest,
    # Server subtree (block-level):
    ServerUpStreamResponse,
    MessagesUpStreamResponse,
    ChatUpStreamResponse,
    ResponsesUpStreamResponse,
    ServerUpStreamRequest,
    MessagesUpStreamRequest,
    ChatUpStreamRequest,
    ResponsesUpStreamRequest,
)


def _turn(ids=(2, 3), lps=None, finish="stop"):
    """Build a TurnRecord with matching output_ids/output_log_probs lengths
    (SampledSequence enforces len(ids)==len(logprobs)). Default lps mirrors ids."""
    ids = list(ids)
    if lps is None:
        lps = [-0.1 * (i + 1) for i in range(len(ids))]
    assert len(ids) == len(lps), "ids and lps must match"
    return TurnRecord(prompt_ids=[1], output_ids=ids,
                      finish_reason=finish, output_log_probs=list(lps))


# --------------------------------------------------------------------------- #
# SamplingUpStreamResponse subtree — IS-A SamplingResult, derived off turn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [SglangUpStreamResponse, MintUpStreamResponse,
                                  TinkerUpStreamResponse, CompletionsUpStreamResponse])
def test_sampling_response_is_a_sampling_result(cls):
    """Each SamplingUpStream response subclass IS-A SamplingResult (the base),
    so MidStreamResponse.from_result consumes it unchanged."""
    r = cls(turn=_turn())
    assert isinstance(r, SamplingResult)
    assert isinstance(r, UpStreamResponse)


def test_sampling_response_output_ids_derived_off_turn_readonly():
    """output_ids/output_log_probs/finish_reason are read-only views off turn,
    never stored separately (no desync). A fresh list each read."""
    turn = _turn(ids=[2, 3], lps=[-0.5, -0.4], finish="length")
    r = SglangUpStreamResponse(turn=turn, top_logprobs=[[1, 2]])
    assert r.output_ids == [2, 3]
    assert r.output_log_probs == [-0.5, -0.4]
    assert r.finish_reason == "length"
    # derived list is not the turn's list (mutating it can't leak back to turn)
    assert r.output_ids is not turn.output_ids
    with pytest.raises(AttributeError):
        r.output_ids = [9]  # frozen base: assignment rejected
    with pytest.raises(AttributeError):
        r.finish_reason = "stop"


def test_sampling_response_turn_is_source_of_truth():
    """The response derives off `turn` live — it does not snapshot output_ids at
    construction. (Read twice; both reflect the same turn object, and the derived
    list is a fresh copy each time so a caller can't mutate the carrier.)"""
    turn = _turn(ids=[2, 3])
    r = SglangUpStreamResponse(turn=turn)
    first = r.output_ids
    second = r.output_ids
    assert first == second == [2, 3]
    assert first is not second, "each read returns a fresh list (no shared mutable)"
    assert first is not turn.output_ids, "derived copy, not the turn's own list"
    # mutating the derived copy cannot corrupt the turn
    first.append(99)
    assert r.output_ids == [2, 3]


def test_sampling_response_carries_top_logprobs_and_usage():
    """SamplingResult's other fields (top_logprobs, usage) survive on the
    subclass — the block-level extra isn't dropped."""
    r = SglangUpStreamResponse(turn=_turn(), top_logprobs=[[1, 2]],
                               usage={"input_tokens": 5, "output_tokens": 2})
    assert r.top_logprobs == [[1, 2]]
    assert r.usage == {"input_tokens": 5, "output_tokens": 2}


def test_sampling_response_from_result_unchanged():
    """MidStreamResponse.from_result works on an UpStreamResponse (IS-A
    SamplingResult) — the pipeline consumes it without an adapter."""
    r = CompletionsUpStreamResponse(turn=_turn(), top_logprobs=[[1]])
    m = MidStreamResponse.from_result(r)
    assert m.turn is r.turn
    assert m.top_logprobs is r.top_logprobs
    assert m.usage is None


def test_sampling_response_old_kwargs_rejected():
    """The old _BaseUpStreamResponse ctor (output_ids=/output_log_probs=/
    finish_reason= as flattened kwargs) is rejected — they would desync from
    turn. turn= is the only construction shape."""
    with pytest.raises(TypeError):
        SglangUpStreamResponse(output_ids=[9], output_log_probs=[-1.0], finish_reason="stop")
    with pytest.raises(TypeError):
        SglangUpStreamResponse()  # turn is required


# --------------------------------------------------------------------------- #
# ServerUpStreamResponse subtree — block-level, content_blocks/usage carried
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("cls", [MessagesUpStreamResponse, ChatUpStreamResponse,
                                  ResponsesUpStreamResponse])
def test_server_response_carries_blocks_and_usage(cls):
    """Block-level responses carry content_blocks + usage (no token ids:
    turn.output_ids is empty)."""
    turn = TurnRecord(prompt_ids=[], output_ids=[], finish_reason="stop",
                      output_log_probs=[])
    blocks = [{"type": "text", "text": "hi"}]
    usage = {"input_tokens": 5, "output_tokens": 2}
    r = cls(turn=turn, content_blocks=blocks, usage=usage)
    assert isinstance(r, ServerUpStreamResponse)
    assert isinstance(r, SamplingResult)
    assert r.content_blocks is blocks  # reference-passthrough (not copied)
    assert r.usage is usage
    assert r.output_ids == []  # block-level: no TITO


def test_server_response_blocks_reference_passthrough():
    """content_blocks/usage pass through by reference (the asymmetry vs the
    turn-derived output_ids) — identity-sensitive downstream equality."""
    cbs = [{"type": "text", "text": "x"}]
    r = MessagesUpStreamResponse(turn=_turn(ids=[]), content_blocks=cbs)
    assert r.content_blocks is cbs


# --------------------------------------------------------------------------- #
# per-mode tags
# --------------------------------------------------------------------------- #


def test_mode_tags():
    """Each UpStream response subclass carries its UPSTREAM_MODE tag."""
    assert SglangUpStreamResponse.mode == "sglang-slash-generate"
    assert MintUpStreamResponse.mode == "mint-slash-asample"
    assert TinkerUpStreamResponse.mode == "tinker-slash-asample"
    assert CompletionsUpStreamResponse.mode == "vllm-slash-completions"
    assert MessagesUpStreamResponse.mode == "messages"
    assert ChatUpStreamResponse.mode == "chat"
    assert ResponsesUpStreamResponse.mode == "responses"


# --------------------------------------------------------------------------- #
# UpStreamRequest Protocol — MidStreamRequest IS-A
# --------------------------------------------------------------------------- #


def test_midstream_request_is_a_upstream_request():
    """MidStreamRequest satisfies UpStreamRequest (messages aliases translated,
    session/session_id carried) so sample(req) takes it whole."""
    mid = MidStreamRequest(
        translated=[{"role": "user", "content": "hi"}],
        tools_schema=None, body={"max_tokens": 8}, prompt_ids=[],
        inbound_auth={}, downstream_format="messages",
        session=Session(), session_id="s1",
    )
    assert isinstance(mid, UpStreamRequest)
    assert mid.messages is mid.translated  # alias
    assert mid.session is not None and mid.session_id == "s1"


def test_upstream_request_protocol_attrs():
    """UpStreamRequest lists the 6 fields sample(req) reads; MidStreamRequest
    exposes them all (prompt_ids/downstream_format are Protocol-permitted extras)."""
    mid = MidStreamRequest(translated=[], tools_schema=None, body={}, prompt_ids=[],
                           inbound_auth={}, downstream_format="messages",
                           session=Session(), session_id="s")
    for attr in ("messages", "tools_schema", "body", "session", "session_id", "inbound_auth"):
        assert hasattr(mid, attr), attr


@pytest.mark.parametrize("cls,mode", [
    (MessagesUpStreamRequest, "messages"), (ChatUpStreamRequest, "chat"),
    (ResponsesUpStreamRequest, "responses"),
    (SglangUpStreamRequest, "sglang-slash-generate"),
    (MintUpStreamRequest, "mint-slash-asample"),
    (TinkerUpStreamRequest, "tinker-slash-asample"),
    (CompletionsUpStreamRequest, "vllm-slash-completions"),
])
def test_request_subclass_modes(cls, mode):
    assert cls.mode == mode
    # the Sampling/Server base classes have no mode (abstract)
    assert not hasattr(SamplingUpStreamRequest, "mode") or SamplingUpStreamRequest.mode is None
