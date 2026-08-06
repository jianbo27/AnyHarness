"""Tests for the pure translation functions in adapters/messages.py + chat.py + responses.py.

hub_to_anthropic_messages, chat_tools_to_anthropic_tools /
_tools_to_chat_tools (round-trip), chat_response_to_blocks,
responses_output_to_blocks. These are pure functions with no IO; they take
hand-built dicts / light stub objects and produce Anthropic content blocks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters import (  # noqa: E402
    _tools_to_chat_tools,
    _translate_messages,
    chat_response_to_blocks,
    chat_tools_to_anthropic_tools,
    hub_to_anthropic_messages,
    responses_output_to_blocks,
)
from anyharness.adapters.midstream import _AttrView  # noqa: E402

NESTED = [{"type": "function", "function": {
    "name": "read", "description": "d",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
ANTH = [{"name": "read", "description": "d",
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]


# --------------------------------------------------------------------------- #
# hub_to_anthropic_messages
# --------------------------------------------------------------------------- #


def test_hub_to_anthropic_system_split_out():
    """A system message becomes the top-level system string, not a message."""
    msgs, system = hub_to_anthropic_messages([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ])
    assert system == "be brief"
    assert all(m["role"] != "system" for m in msgs)
    assert msgs[0]["role"] == "user"


def test_hub_to_anthropic_tool_result_paired_with_call_id():
    """A tool message becomes a user-role tool_result with a paired id."""
    msgs, _ = hub_to_anthropic_messages([
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "read", "arguments": {"path": "x"}}}]},
        {"role": "tool", "content": "result"},
    ])
    # assistant turn carries tool_use with id; tool_result user block matches it
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    tu = [b for b in asst["content"] if b.get("type") == "tool_use"][0]
    tr_block = [b for m in msgs if m["role"] == "user"
                for b in m["content"] if b.get("type") == "tool_result"][0]
    assert tr_block["tool_use_id"] == tu["id"]


def test_hub_to_anthropic_wiremodel_messages_not_dropped():
    """Regression: when the translated messages are WireModel wire types (a
    ToolMessage tool-role message + a ToolCall inside assistant tool_calls —
    the shapes _translate_chat/_translate_messages produce), hub_to_anthropic
    must NOT silently drop them. isinstance(m, dict) is False for a WireModel,
    so the pre-fix guard skipped every WireModel message/tool_call."""
    from anyharness.adapters.downstream.common import ToolMessage
    from anyharness.adapters.downstream import tool_call_dict
    msgs, _ = hub_to_anthropic_messages([
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "", "tool_calls": [
            tool_call_dict("read", {"path": "x"})],  # a ToolCall WireModel
        "thinking_signature": "S"},
        ToolMessage(role="tool", tool_call_id="c0", content="result"),  # WireModel
    ])
    # the tool-role ToolMessage survives -> a user tool_result block exists
    tr = [b for m in msgs if m["role"] == "user"
          for b in m["content"] if b.get("type") == "tool_result"]
    assert tr, "ToolMessage WireModel was dropped from the Anthropic body"
    # the assistant ToolCall WireModel survives -> a tool_use block exists
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    tu = [b for b in asst["content"] if b.get("type") == "tool_use"]
    assert tu, "ToolCall WireModel was dropped from the assistant tool_use"


def test_hub_to_anthropic_first_msg_must_be_user():
    """If the first message is assistant, a blank user message is prepended."""
    msgs, _ = hub_to_anthropic_messages([
        {"role": "assistant", "content": "hi"},
    ])
    assert msgs[0]["role"] == "user"  # prepended blank user


def test_hub_to_anthropic_consecutive_same_role_merged():
    """Two user messages in a row merge into one with multiple blocks."""
    msgs, _ = hub_to_anthropic_messages([
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    ])
    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 1
    assert len(user_msgs[0]["content"]) == 2  # merged blocks


def test_hub_to_anthropic_string_args_parsed():
    """A tool_call with JSON-string arguments is parsed to a dict."""
    msgs, _ = hub_to_anthropic_messages([
        {"role": "assistant", "content": "",
         "tool_calls": [{"type": "function", "function": {
             "name": "read", "arguments": '{"path": "x"}'}}]},
    ])
    tu = [b for m in msgs if m["role"] == "assistant" for b in m["content"]
          if b.get("type") == "tool_use"][0]
    assert tu["input"] == {"path": "x"}


def test_hub_to_anthropic_reasoning_carried_as_text_block():
    """reasoning_content becomes a text block before the response text."""
    msgs, _ = hub_to_anthropic_messages([
        {"role": "assistant", "content": "answer",
         "reasoning_content": "thinking"},
    ])
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    texts = [b["text"] for b in asst["content"] if b.get("type") == "text"]
    assert "thinking" in texts and "answer" in texts


def test_hub_to_anthropic_empty_assistant_gets_blank_text():
    """An assistant with no content/tool_calls still gets a blank text block."""
    msgs, _ = hub_to_anthropic_messages([{"role": "assistant", "content": ""}])
    asst = [m for m in msgs if m["role"] == "assistant"][0]
    assert any(b.get("type") == "text" for b in asst["content"])


# --------------------------------------------------------------------------- #
# tools round-trip
# --------------------------------------------------------------------------- #


def test_chat_tools_to_anthropic_tools_nested():
    out = chat_tools_to_anthropic_tools(NESTED)
    assert out == ANTH


def test_chat_tools_to_anthropic_tools_none():
    assert chat_tools_to_anthropic_tools(None) is None
    assert chat_tools_to_anthropic_tools([]) is None


def test_tools_to_chat_tools_round_trips():
    """nested -> anthropic -> nested (input_schema <-> parameters)."""
    anth = chat_tools_to_anthropic_tools(NESTED)
    back = _tools_to_chat_tools(anth)
    assert back == NESTED


def test_tools_to_chat_tools_none():
    assert _tools_to_chat_tools(None) is None


# --------------------------------------------------------------------------- #
# chat_response_to_blocks (litellm-shaped stub objects)
# --------------------------------------------------------------------------- #


def _resp(content=None, tool_calls=None, finish="stop", reasoning=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls,
                          reasoning_content=reasoning, reasoning=None)
    choice = SimpleNamespace(message=msg, finish_reason=finish)
    return SimpleNamespace(choices=[choice])


def test_chat_response_to_blocks_plain_text():
    blocks, stop = chat_response_to_blocks(_resp(content="hello"))
    assert blocks == [{"type": "text", "text": "hello"}]
    assert stop == "end_turn"


def test_chat_response_to_blocks_tool_call():
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="read", arguments='{"path": "x"}'))
    blocks, stop = chat_response_to_blocks(_resp(content="", tool_calls=[tc],
                                               finish="tool_calls"))
    tu = [b for b in blocks if b.get("type") == "tool_use"][0]
    assert tu["name"] == "read" and tu["input"] == {"path": "x"}
    assert stop == "tool_use"


def test_chat_response_to_blocks_reasoning():
    blocks, stop = chat_response_to_blocks(_resp(content="ans", reasoning="think"))
    assert any(b.get("type") == "thinking" and b["thinking"] == "think" for b in blocks)
    assert any(b.get("type") == "text" for b in blocks)


def test_chat_response_to_blocks_length_finish():
    blocks, stop = chat_response_to_blocks(_resp(content="hi", finish="length"))
    assert stop == "max_tokens"


def test_chat_response_to_blocks_empty_choices():
    blocks, stop = chat_response_to_blocks(SimpleNamespace(choices=[]))
    assert blocks == [{"type": "text", "text": ""}]
    assert stop == "end_turn"


def test_chat_response_to_blocks_no_content_no_tools():
    """An empty message still yields a blank text block (no crash)."""
    blocks, stop = chat_response_to_blocks(_resp(content=None, tool_calls=None))
    assert blocks == [{"type": "text", "text": ""}]
    assert stop == "end_turn"


def test_chat_response_to_blocks_ill_formed_args():
    """Non-JSON tool-call arguments -> _raw key."""
    tc = SimpleNamespace(id="c2", function=SimpleNamespace(
        name="read", arguments="not json{"))
    blocks, _ = chat_response_to_blocks(_resp(content="", tool_calls=[tc]))
    tu = [b for b in blocks if b.get("type") == "tool_use"][0]
    assert tu["input"] == {"_raw": "not json{"}


# --------------------------------------------------------------------------- #
# responses_output_to_blocks (_AttrView / dict shaped)
# --------------------------------------------------------------------------- #


def test_responses_output_to_blocks_text():
    resp = {"status": "completed",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "hello"}]}]}
    blocks, stop = responses_output_to_blocks(_AttrView(resp))
    assert blocks == [{"type": "text", "text": "hello"}]


def test_responses_output_to_blocks_top_level_function_call():
    resp = {"status": "completed", "output": [
        {"type": "function_call", "name": "read", "arguments": '{"path":"x"}',
         "call_id": "cid1"}]}
    blocks, _ = responses_output_to_blocks(_AttrView(resp))
    tu = [b for b in blocks if b.get("type") == "tool_use"][0]
    assert tu["name"] == "read" and tu["input"] == {"path": "x"} and tu["id"] == "cid1"


def test_responses_output_to_blocks_top_level_reasoning():
    resp = {"status": "completed", "output": [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]}]}
    blocks, _ = responses_output_to_blocks(_AttrView(resp))
    assert blocks == [{"type": "thinking", "thinking": "think"}]


# --------------------------------------------------------------------------- #
# _translate_messages — uncovered branches (multi tool_use, thinking+sig,
# tool_result replay, string/bare content)
# --------------------------------------------------------------------------- #


def test_translate_messages_multiple_tool_use_in_one_assistant():
    """Two tool_use blocks in one assistant turn both fold into tool_calls."""
    out = _translate_messages(
        [{"role": "assistant", "content": [
            {"type": "tool_use", "name": "read", "input": {"path": "a"}},
            {"type": "tool_use", "name": "bash", "input": {"cmd": "ls"}},
        ]}],
        system=None,
    )
    asst = out[0]
    assert asst["role"] == "assistant"
    assert len(asst["tool_calls"]) == 2
    assert asst["tool_calls"][0]["function"]["name"] == "read"
    assert asst["tool_calls"][1]["function"]["name"] == "bash"


def test_translate_messages_thinking_and_signature_carried():
    """A thinking block + signature survive into reasoning_content + thinking_signature."""
    out = _translate_messages(
        [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "ponder", "signature": "SIG"},
            {"type": "text", "text": "answer"},
        ]}],
        system=None,
    )
    asst = out[0]
    assert asst["reasoning_content"] == "ponder"
    assert asst["thinking_signature"] == "SIG"
    assert asst["content"] == "answer"


def test_translate_messages_tool_result_wraps_as_toolmessage():
    """A user tool_result block becomes a role:tool ToolMessage (content excluded from ==)."""
    from anyharness.adapters import ToolMessage
    out = _translate_messages(
        [{"role": "user", "content": [
            {"type": "tool_result", "content": "the file contents"},
        ]}],
        system=None,
    )
    assert isinstance(out[0], ToolMessage)
    assert out[0]["role"] == "tool"
    assert out[0]["content"] == "the file contents"


def test_translate_messages_user_string_content():
    """A user message with string content (not a block list) is flattened."""
    out = _translate_messages([{"role": "user", "content": "hello"}], system=None)
    assert out == [{"role": "user", "content": "hello"}]


def test_translate_messages_system_prepended():
    """A top-level system string becomes the first translated message."""
    out = _translate_messages([{"role": "user", "content": "hi"}], system="be brief")
    assert out[0] == {"role": "system", "content": "be brief"}
    assert out[1] == {"role": "user", "content": "hi"}


def test_translate_messages_assistant_string_content():
    """An assistant with string content (no blocks) is flattened to text."""
    out = _translate_messages([{"role": "assistant", "content": "ok"}], system=None)
    assert out == [{"role": "assistant", "content": "ok"}]


def test_translate_messages_skips_non_dict():
    """A non-dict entry in the message list is skipped, not crashed."""
    out = _translate_messages(["garbage", {"role": "user", "content": "hi"}], system=None)
    assert out == [{"role": "user", "content": "hi"}]


# =========================================================================== #
# OpenAI hosted-tool items (web_search_call / file_search_call /
# code_interpreter_call / computer_call) — server-executed, no client round
# trip. These must NOT be silently dropped on the Responses path: the
# server-executed call + its result are part of the conversation the model
# saw, and dropping them loses context on replay (and the trajectory records a
# turn that never happened). Cross-provider translation is impossible (the
# search/vector/sandbox backends are OpenAI-private), so the faithful fix is
# passthrough — preserve the item so the trajectory keeps it.
# =========================================================================== #


def test_responses_output_preserves_hosted_web_search_call():
    """BUG J: a web_search_call output item must not be dropped — it's a
    server-executed call whose result (url_citation annotations on the
    message) the model conditioned on. Preserve it into the blocks so the
    trajectory records the search happened."""
    resp = {"status": "completed", "output": [
        {"type": "web_search_call", "id": "ws_1", "status": "completed",
         "action": {"type": "search", "query": "Mars rovers"}},
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Found it"}]},
    ]}
    blocks, _ = responses_output_to_blocks(_AttrView(resp))
    serialized = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    assert "web_search_call" in serialized, "web_search_call silently dropped from output"
    assert "Mars rovers" in serialized, "search query dropped"


def test_translate_responses_preserves_hosted_web_search_call_input():
    """BUG I: a web_search_call in the Responses API ``input`` (replayed as
    history) must survive translation, not be silently dropped — else the
    replayed conversation is missing the search the model did, and the tree
    forks (the stored turn had the search, the replay doesn't)."""
    from anyharness.adapters.downstream.responses import _translate_responses
    body = {"input": [
        {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "search Mars"}]},
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Found it"}]},
    ], "tools": []}
    translated, _ = _translate_responses(body)
    blob = "\n".join(str(m.get("content", "")) for m in translated)
    assert "web_search_call" in blob, "web_search_call input item silently dropped"
    assert "Found it" in blob  # the assistant text still survives

