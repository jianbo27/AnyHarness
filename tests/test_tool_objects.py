"""Self-checks for the five centralized tool-call dict-subclasses.

Locks the typed-access properties + factory upgrades + the ToolResult
content-excluded equality (the trajectory tree's history-matching contract).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.downstream import (
    ToolDef,
    ToolCall,
    ToolArg,
    ToolCallParam,
    ToolResult,
    tool_def_from_dict,
    tool_call_from_dict,
    tool_call_dict,
)


def test_tooldef_nested_and_flat_shapes():
    nested = tool_def_from_dict(
        {"type": "function", "function": {"name": "read", "description": "d",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
    )
    assert isinstance(nested, ToolDef)
    assert nested.name == "read"
    assert nested.description == "d"
    assert nested.parameters["type"] == "object"

    flat = tool_def_from_dict({"type": "function", "name": "write",
                              "description": "w", "parameters": {"type": "object"}})
    assert isinstance(flat, ToolDef)
    assert flat.name == "write"
    assert flat.description == "w"


def test_tooldef_unknown_shape_stays_plain_dict():
    raw = {"type": "image", "url": "x"}
    assert tool_def_from_dict(raw) is raw  # idempotent by identity, no upgrade


def test_tooldef_factory_idempotent_on_typed():
    td = tool_def_from_dict({"type": "function", "function": {"name": "r"}})
    assert tool_def_from_dict(td) is td  # already upgraded -> unchanged


def test_toolcall_access_and_arg_views():
    tc = tool_call_from_dict(
        {"type": "function", "id": "call_0", "function": {"name": "read", "arguments": {"path": "/x"}}}
    )
    assert isinstance(tc, ToolCall)
    assert tc.name == "read"
    assert tc.id == "call_0"
    assert isinstance(tc.arguments, ToolArg)
    assert tc.arguments.as_dict() == {"path": "/x"}
    assert tc.arguments.as_json_string() == '{"path": "/x"}'


def test_toolarg_json_string_round_trip():
    # wire-side: arguments as a JSON string parses back to the dict
    tc = tool_call_from_dict(
        {"type": "function", "function": {"name": "r", "arguments": '{"path": "/y"}'}}
    )
    assert tc.arguments.as_dict() == {"path": "/y"}
    assert tc.arguments.as_json_string() == '{"path": "/y"}'  # already a string -> no-op


def test_toolcall_no_id_yields_empty():
    tc = tool_call_from_dict({"type": "function", "function": {"name": "r", "arguments": {}}})
    assert tc.id == ""
    assert tc.arguments.as_dict() == {}


def test_toolcallparam_reads_tool_call_id():
    p = ToolCallParam({"role": "tool", "tool_call_id": "call_0", "content": "ok"})
    assert p.tool_call_id == "call_0"


def test_toolresult_content_excluded_from_equality():
    r1 = ToolResult({"role": "tool", "tool_call_id": "c0", "name": "read", "content": "big payload"})
    r2 = ToolResult({"role": "tool", "tool_call_id": "c0", "name": "read", "content": ""})
    assert r1 == r2  # content differs but still matches (no spurious fork)
    # content is still read by subscript / json round-trips with the real value
    assert r1.get("content") == "big payload"
    import json
    from anyharness.adapters.wire_model import wire_dumps
    assert json.loads(wire_dumps(r1))["content"] == "big payload"


def test_toolresult_mismatched_id_not_equal():
    r1 = ToolResult({"role": "tool", "tool_call_id": "c0", "name": "read", "content": ""})
    r2 = ToolResult({"role": "tool", "tool_call_id": "c1", "name": "read", "content": ""})
    assert r1 != r2  # different call id -> not the same result


def test_tool_call_dict_returns_toolcall():
    tc = tool_call_dict("read", {"path": "/x"})
    assert isinstance(tc, ToolCall)
    assert tc.name == "read"
    assert tc.arguments.as_dict() == {"path": "/x"}
    # wire shape unchanged
    assert tc == {"type": "function", "function": {"name": "read", "arguments": {"path": "/x"}}}
