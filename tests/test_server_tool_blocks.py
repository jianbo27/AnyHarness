"""Tests for Anthropic server-side tool block handling (issue #45).

Server tools (web_search / web_fetch / code_execution) emit content blocks
that AnyHarness must preserve through the translate + dump paths:
- ``server_tool_use`` (id prefix ``srvtoolu_``) — Anthropic-executed, no client
  ``tool_result`` round trip; the model emitted name+input.
- ``web_search_tool_result`` / ``web_fetch_tool_result`` — the result block,
  inlined in the SAME assistant content list as the ``server_tool_use``,
  paired by ``tool_use_id``.

These tests pin the GAP-1/GAP-2/GAP-3 fixes: the blocks are no longer dropped
or silently coerced.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.downstream.messages import (  # noqa: E402
    _translate_messages,
    hub_to_anthropic_messages,
    _stream_block_events,
    _tools_to_chat_tools,
)
from anyharness.adapters.downstream.common import _build_reply_parts_from_blocks  # noqa: E402
from anyharness.message_dump import anthropic_wire_to_sft, _tools_to_chat_tools as _dump_tools  # noqa: E402
from anyharness.adapters.midstream import _map_stop_reason  # noqa: E402
from anyharness.adapters.wire_model import wire_dumps  # noqa: E402


# A multi-turn conversation with a server-side web_search call + result, in the
# real Anthropic shape (both blocks in the assistant content list).
_SERVER_TOOL_MSGS = [
    {"role": "user", "content": "What's the latest on Mars rovers?"},
    {"role": "assistant", "content": [
        {"type": "text", "text": "Let me search for that."},
        {"type": "server_tool_use", "id": "srvtoolu_01ABC", "name": "web_search",
         "input": {"query": "Mars rover 2026"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01ABC",
         "content": [{"type": "web_result", "url": "https://nasa.gov/mars",
                      "title": "Mars 2026", "page_age": "2026-01-01"}]},
    ]},
]


def _has_server_call(msgs) -> bool:
    return any("web_search" in str(m.get("tool_calls", "")) for m in msgs)


def _has_server_result(msgs) -> bool:
    return any(("web_result" in str(m.get("content", "")))
               or ("nasa.gov" in str(m.get("content", "")))
               for m in msgs)


def _srvtoolu_ids(msgs) -> list:
    return [m.get("tool_call_id") for m in msgs if m.get("tool_call_id")]


# --------------------------------------------------------------------------- #
# GAP 1 — _translate_messages preserves server_tool_use + web_search_tool_result
# --------------------------------------------------------------------------- #

def test_translate_preserves_server_tool_use():
    """The server_tool_use call survives as a tool_call on the assistant
    message (not dropped)."""
    hub = _translate_messages(_SERVER_TOOL_MSGS, system=None)
    assert _has_server_call(hub), "server_tool_use was dropped from the hub message"


def test_translate_preserves_web_search_tool_result():
    """The web_search_tool_result survives as a role:tool message with the
    search content (not dropped / not emptied)."""
    hub = _translate_messages(_SERVER_TOOL_MSGS, system=None)
    assert _has_server_result(hub), "web_search_tool_result was dropped or emptied"


def test_translate_pairs_result_by_srvtoolu_id():
    """The result tool message carries the srvtoolu_ id in tool_call_id."""
    hub = _translate_messages(_SERVER_TOOL_MSGS, system=None)
    ids = _srvtoolu_ids(hub)
    assert "srvtoolu_01ABC" in ids, f"srvtoolu_ id not preserved: {ids}"


# --------------------------------------------------------------------------- #
# GAP 2 — anthropic_wire_to_sft (dump path) preserves the same blocks
# --------------------------------------------------------------------------- #

def test_dump_preserves_server_tool_use():
    sft, _ = anthropic_wire_to_sft(_SERVER_TOOL_MSGS, tools=None)
    assert _has_server_call(sft), "server_tool_use dropped at dump time"


def test_dump_preserves_web_search_tool_result():
    sft, _ = anthropic_wire_to_sft(_SERVER_TOOL_MSGS, tools=None)
    assert _has_server_result(sft), "web_search_tool_result dropped at dump time"


def test_dump_pairs_result_by_srvtoolu_id():
    sft, _ = anthropic_wire_to_sft(_SERVER_TOOL_MSGS, tools=None)
    ids = _srvtoolu_ids(sft)
    assert "srvtoolu_01ABC" in ids, f"srvtoolu_ id not preserved at dump: {ids}"


# --------------------------------------------------------------------------- #
# GAP 6 — mixed server + client tool: server calls lead, client calls last
# --------------------------------------------------------------------------- #

def test_translate_mixed_server_client_tool_ordering():
    """In a mixed turn, server_tool_use tool_calls come before client tool_use
    tool_calls (Anthropic requires client tool_use last — Vercel #13013)."""
    msgs = [{"role": "assistant", "content": [
        {"type": "server_tool_use", "id": "srvtoolu_S", "name": "web_search",
         "input": {"query": "x"}},
        {"type": "tool_use", "id": "toolu_C", "name": "Read",
         "input": {"file_path": "f"}},
    ]}]
    hub = _translate_messages(msgs, system=None)
    asst = [m for m in hub if m.get("role") == "assistant"][0]
    tcs = asst.get("tool_calls") or []
    names = [str(tc).split("'name': '")[1].split("'")[0] for tc in tcs]
    assert names == ["web_search", "Read"], \
        f"server call should lead, client last; got {names}"


# --------------------------------------------------------------------------- #
# GAP 3 — pause_turn stop reason is not silently coerced to stop
# --------------------------------------------------------------------------- #

def test_pause_turn_maps_to_paused_not_stop():
    """pause_turn must map to a distinct internal value, not 'stop' — a paused
    turn is NOT a terminal completion."""
    assert _map_stop_reason("pause_turn") == "paused"
    assert _map_stop_reason("pause_turn") != "stop"
    assert _map_stop_reason("end_turn") == "stop"  # sanity


# --------------------------------------------------------------------------- #
# GAP 5 — _synthesize_stop_reason emits pause_turn for a paused finish
# --------------------------------------------------------------------------- #

def test_synthesize_stop_reason_emits_pause_turn():
    """When the internal finish is 'paused' (GAP 3 mapping), the reverse
    _synthesize_stop_reason must emit 'pause_turn' so the client gets the
    pause signal (issue #45 GAP 5)."""
    from anyharness.adapters.downstream.common import _synthesize_stop_reason
    assert _synthesize_stop_reason(False, False, finish="paused") == "pause_turn"
    # even with a tool_use present, paused wins (the loop hasn't completed)
    assert _synthesize_stop_reason(True, False, finish="paused") == "pause_turn"
    # sanity: non-paused still works as before
    assert _synthesize_stop_reason(True, False) == "tool_use"
    assert _synthesize_stop_reason(False, True) == "max_tokens"
    assert _synthesize_stop_reason(False, False) == "end_turn"


# --------------------------------------------------------------------------- #
# GAP 4 — _run_turn pause_turn continuation loop
# --------------------------------------------------------------------------- #

def test_pause_turn_continuation_plumbing():
    """The pause_turn continuation loop (issue #45 GAP 4) relies on:
    _map_stop_reason returning 'paused' (so the loop's while-condition fires)
    + _synthesize_stop_reason emitting 'pause_turn' (so the client gets the
    signal if the loop hits its cap). Pin both ends of that plumbing here;
    the loop itself is exercised via the real _run_turn in the e2e HTTP tests
    (it needs a live upstream returning pause_turn, which no current test
    fixture provides)."""
    # The loop's while-condition reads the mapped finish_reason:
    assert _map_stop_reason("pause_turn") == "paused"
    # The cap-exhausted path re-synthesizes for the client:
    from anyharness.adapters.downstream.common import _synthesize_stop_reason
    assert _synthesize_stop_reason(False, False, finish="paused") == "pause_turn"


# ===========================================================================
# Structural-equality regression tests (issue #45 — the real gaps).
#
# The GAP-1..6 tests above use ``"web_search" in str(...)`` substring asserts,
# which pass even when the generate path and the replay path produce DIFFERENT
# shapes for the same turn. The trajectory tree matches history by dict equality
# (``child.message == msg``), so generate != replay => every server-tool turn
# FORKS the tree (~10x token bloat per the README). These tests pin equality.
# ===========================================================================

# A server-tool turn in real Anthropic wire shape: the result block is inlined
# in the SAME assistant content list as its server_tool_use, paired by id.
_SRVTOOLU = "srvtoolu_01ABC"
_UPSTREAM_BLOCKS = [
    {"type": "text", "text": "Let me search for that."},
    {"type": "server_tool_use", "id": _SRVTOOLU, "name": "web_search",
     "input": {"query": "Mars rover 2026"}},
    {"type": "web_search_tool_result", "tool_use_id": _SRVTOOLU,
     "content": [{"type": "web_search_result", "url": "https://nasa.gov/mars",
                  "title": "Mars 2026", "page_age": "2026-01-01",
                  "encrypted_content": "EqgfCioIARgB"}]},
]
_HISTORY = [
    {"role": "user", "content": "What's the latest on Mars rovers?"},
    {"role": "assistant", "content": _UPSTREAM_BLOCKS},
]


def _asst(msgs):
    return [m for m in msgs if m.get("role") == "assistant"]


# --------------------------------------------------------------------------- #
# BUG G — generate path == replay path (the trajectory fork root cause)
# --------------------------------------------------------------------------- #

def test_generate_equals_replay_assistant_content():
    """The assistant node stored on the generate path (from upstream blocks)
    must carry the SAME content string as the replayed echo of the same turn
    (from history). Mismatch => the tree forks every server-tool turn."""
    gen_msg, _ = _build_reply_parts_from_blocks(_UPSTREAM_BLOCKS, "tool_calls")
    replay = _translate_messages(_HISTORY, system=None)
    replay_asst = _asst(replay)[0]
    assert gen_msg.get("content") == replay_asst.get("content"), (
        "generate-path assistant content diverges from replay-path content "
        "-> tree forks every server-tool turn"
    )


def test_generate_equals_replay_assistant_message():
    """The FULL generated manager_message (content + tool_calls) must equal the
    replayed assistant message, so the leaf matches its echo by dict equality."""
    gen_msg, _ = _build_reply_parts_from_blocks(_UPSTREAM_BLOCKS, "tool_calls")
    replay = _translate_messages(_HISTORY, system=None)
    replay_asst = _asst(replay)[0]
    # Compare the keys the tree matches on: content + tool_calls.
    assert gen_msg.get("content") == replay_asst.get("content")
    assert gen_msg.get("tool_calls") == replay_asst.get("tool_calls")


def test_generate_does_not_inline_result_into_assistant_text():
    """The server-tool result must NOT be serialized into the assistant's text
    content on the generate path (that's what made generate != replay). The
    result becomes a separate role:tool node that arrives on the next replay."""
    gen_msg, _ = _build_reply_parts_from_blocks(_UPSTREAM_BLOCKS, "tool_calls")
    assert "web_search_tool_result" not in (gen_msg.get("content") or "")
    assert "nasa.gov" not in (gen_msg.get("content") or "")


def test_replay_emits_result_as_separate_tool_node():
    """On the replay path, the inlined result becomes a role:tool message
    paired by the srvtoolu_ id — the hub shape for a tool result."""
    replay = _translate_messages(_HISTORY, system=None)
    tool_msgs = [m for m in replay if m.get("role") == "tool"]
    assert len(tool_msgs) == 1, f"expected 1 tool msg, got {len(tool_msgs)}"
    assert tool_msgs[0].get("tool_call_id") == _SRVTOOLU
    # content preserves the search output (not empty)
    assert "nasa.gov" in tool_msgs[0].get("content", "")


def test_deferred_result_mixed_turn_generate_equals_replay():
    """GAP-7 case: turn 1 returns server_tool_use (NO result yet, mixed with a
    client tool_use) with stop_reason=tool_use; the deferred web_search_tool_result
    arrives as the FIRST block of turn 2's response (Anthropic's mixed server+client
    interleave: server tool is deferred while the client tool runs first).

    Both turns must independently satisfy generate==replay (the BUG G invariant),
    or the tree forks on the deferred-result interleave. Round-3 probe confirmed
    this works after the BUG G fix; pin it so a regression doesn't silently re-fork
    every mixed server+client turn.
    """
    turn1_blocks = [
        {"type": "text", "text": "Let me search and read."},
        {"type": "server_tool_use", "id": _SRVTOOLU, "name": "web_search",
         "input": {"query": "Mars"}},
        {"type": "tool_use", "id": "toolu_C", "name": "Read",
         "input": {"file_path": "f"}},
    ]
    turn2_blocks = [
        {"type": "web_search_tool_result", "tool_use_id": _SRVTOOLU,
         "content": [{"type": "web_search_result", "url": "https://n",
                      "encrypted_content": "ENC"}]},
        {"type": "text", "text": "Here is what I found."},
    ]
    t1_gen, _ = _build_reply_parts_from_blocks(turn1_blocks, "tool_calls")
    t2_gen, _ = _build_reply_parts_from_blocks(turn2_blocks, "end_turn")
    history = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": turn1_blocks},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_C", "content": "fc"}]},
        {"role": "assistant", "content": turn2_blocks},
    ]
    replay = _translate_messages(history, system=None)
    replay_asst = [m for m in replay if m.get("role") == "assistant"]
    # turn 1: server call + client call both surface as tool_calls, no result inlined
    assert t1_gen.get("content") == replay_asst[0].get("content")
    assert t1_gen.get("tool_calls") == replay_asst[0].get("tool_calls")
    # turn 2: deferred result NOT inlined into assistant text (BUG G invariant)
    assert t2_gen.get("content") == replay_asst[1].get("content") == "Here is what I found."
    # the deferred result becomes a routing role:tool node paired by srvtoolu_
    tool_msgs = [m for m in replay if m.get("role") == "tool"
                 and m.get("tool_call_id") == _SRVTOOLU]
    assert tool_msgs and "ENC" in tool_msgs[0].get("content", "")


# --------------------------------------------------------------------------- #
# BUG D — user-role server-tool result content is not dropped by flatten_content
# --------------------------------------------------------------------------- #

def test_translate_preserves_user_role_server_result_content():
    """A server-tool result that arrives in a USER message (some gateways inline
    it there) must not be flattened to '' — flatten_content doesn't know the
    web_search_result shape, so the block is serialized wholesale."""
    user_hist = [{"role": "user", "content": [_UPSTREAM_BLOCKS[2]]}]
    out = _translate_messages(user_hist, system=None)
    tool_msgs = [m for m in out if m.get("role") == "tool"]
    assert tool_msgs, "server result in a user msg produced no tool msg"
    assert tool_msgs[0].get("tool_call_id") == _SRVTOOLU
    assert "nasa.gov" in tool_msgs[0].get("content", "")


# --------------------------------------------------------------------------- #
# BUG E — server tool DEFINITIONS pass through, not coerced to empty functions
# --------------------------------------------------------------------------- #

_SERVER_TOOL_DEFS = [
    {"type": "web_search_20250305", "name": "web_search", "max_uses": 5,
     "allowed_domains": ["nasa.gov"]},
    {"type": "code_execution_20250522", "name": "code_execution"},
]


def test_tools_to_chat_tools_passes_through_server_tools():
    """A server tool def (type with a dated discriminator) must pass through
    VERBATIM — translating it to an empty {type:function} tool tells the model
    web_search is a client tool nobody will execute, and drops max_uses."""
    out = _tools_to_chat_tools(_SERVER_TOOL_DEFS)
    assert out is not None
    by_name = {t.get("name"): t for t in out}
    ws = by_name["web_search"]
    assert ws.get("type") == "web_search_20250305", "server type discriminator lost"
    assert ws.get("max_uses") == 5, "max_uses lost"
    assert ws.get("allowed_domains") == ["nasa.gov"], "allowed_domains lost"
    assert "function" not in ws, "server tool coerced into a client function tool"
    ce = by_name["code_execution"]
    assert ce.get("type") == "code_execution_20250522"
    assert "function" not in ce


def test_dump_tools_passes_through_server_tools():
    """The dump-path tool schema converter must also pass server tools through,
    not wrap them as empty function tools."""
    out = _dump_tools(_SERVER_TOOL_DEFS)
    assert out is not None
    ws = [t for t in out if t.get("name") == "web_search"][0]
    assert ws.get("type") == "web_search_20250305"
    assert ws.get("max_uses") == 5
    assert "function" not in ws


def test_tools_to_chat_tools_still_normalizes_function_tools():
    """Regression guard: a plain Anthropic function tool ({name, input_schema},
    no `type`) is still normalized to the OpenAI function shape — the passthrough
    is opt-in for server types only."""
    func = [{"name": "Read", "description": "read a file",
             "input_schema": {"type": "object", "properties": {}}}]
    out = _tools_to_chat_tools(func)
    assert out[0] == {"type": "function", "function": {
        "name": "Read", "description": "read a file",
        "parameters": {"type": "object", "properties": {}}}}


# --------------------------------------------------------------------------- #
# BUG F — hub->anthropic reverse round trip preserves server-tool semantics
# --------------------------------------------------------------------------- #

def test_hub_to_anthropic_preserves_server_tool_use_real_id():
    """Reversing hub messages back to Anthropic shape must re-emit the
    server_tool_use with its REAL srvtoolu_ id (recovered from the paired
    result block), not a synthesized call_N client id."""
    hub = _translate_messages(_HISTORY, system=None)
    msgs, _ = hub_to_anthropic_messages(hub)
    asst = [m for m in msgs if m.get("role") == "assistant"][0]
    stu = [b for b in asst["content"] if b.get("type") == "server_tool_use"]
    assert stu, "server_tool_use not re-emitted"
    assert stu[0].get("id") == _SRVTOOLU, "real srvtoolu_ id lost on reverse"
    assert stu[0].get("name") == "web_search"


def test_hub_to_anthropic_inlines_result_not_client_tool_result():
    """The server-tool result must come back inlined in the assistant content
    (its real Anthropic shape), NOT as a separate user tool_result block. A
    client tool_result for a server tool breaks the encrypted_content contract
    (400 from a real Anthropic upstream)."""
    hub = _translate_messages(_HISTORY, system=None)
    msgs, _ = hub_to_anthropic_messages(hub)
    asst = [m for m in msgs if m.get("role") == "assistant"][0]
    results = [b for b in asst["content"]
               if b.get("type") == "web_search_tool_result"]
    assert results, "server result not inlined back into assistant content"
    assert results[0].get("tool_use_id") == _SRVTOOLU
    assert results[0]["content"][0].get("encrypted_content") == "EqgfCioIARgB"
    # And there must be NO client tool_result block for the server call.
    client_results = [b for m in msgs if m.get("role") == "user"
                      for b in (m.get("content") or [])
                      if isinstance(b, dict) and b.get("type") == "tool_result"]
    assert not client_results, (
        f"server tool re-emitted as a client tool_result: {client_results}"
    )


# --------------------------------------------------------------------------- #
# BUG A/B — streaming renders server_tool_use + result blocks correctly
# --------------------------------------------------------------------------- #

def test_stream_events_for_server_tool_use():
    """A server_tool_use block must stream as a server_tool_use block (with its
    input via input_json_delta), NOT be coerced to a client tool_use block the
    client would try to execute."""
    blocks = [
        {"type": "text", "text": "hi"},
        {"type": "server_tool_use", "id": _SRVTOOLU, "name": "web_search",
         "input": {"query": "x"}},
    ]
    events = list(_stream_block_events(blocks))
    # the server_tool_use content_block_start keeps its type
    starts = [e for e in events if e[0] == "content_block_start"]
    assert starts, "no content_block_start emitted"
    srv_start = [e for e in starts
                 if e[1].get("content_block", {}).get("type") == "server_tool_use"]
    assert srv_start, "server_tool_use coerced to client tool_use in stream"
    # input is delivered via input_json_delta, not a single shot
    deltas = [e for e in events if e[0] == "content_block_delta"]
    assert any(e[1].get("delta", {}).get("type") == "input_json_delta" for e in deltas)


def test_stream_events_for_server_tool_result():
    """A server-tool result block must stream as a single content_block_start
    carrying the FULL block (Anthropic sends result blocks complete, no deltas),
    not dropped or mis-framed."""
    blocks = [_UPSTREAM_BLOCKS[2]]  # the web_search_tool_result
    events = list(_stream_block_events(blocks))
    starts = [e for e in events if e[0] == "content_block_start"]
    assert starts
    cb = starts[0][1].get("content_block", {})
    assert cb.get("type") == "web_search_tool_result"
    assert cb.get("tool_use_id") == _SRVTOOLU
    # no deltas for a result block
    assert not [e for e in events if e[0] == "content_block_delta"]


