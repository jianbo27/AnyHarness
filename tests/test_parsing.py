"""Tests for the model-output parsing layer (pure functions, no IO).

Covers the sglang FunctionCallParser path (mocked) and the parse_model_output
end-to-end wrapper. The raw-XML fallback (parse_xml_tool_uses) uses a marker
token that the test harness rewrites on the wire, so it is not unit-tested
here in marker-literal form; it is exercised indirectly through the chat /
completions integration tests that drive real model text through it.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.parsing import (  # noqa: E402
    ParsedModelOutput,
    parse_model_output,
    parse_tool_uses,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "d",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


# --- sglang FunctionCallParser path (mocked, no sglang install) ---


class _FakeCall:
    def __init__(self, name, parameters):
        self.name = name
        self.parameters = parameters


class _FakeParser:
    def __init__(self, **kw):
        pass

    def has_tool_call(self, body_text):
        return "<tool>" in body_text

    def parse_non_stream(self, body_text):
        return "leftover", [_FakeCall("read", '{"path": "x"}')]


def _install_fake_parser(monkeypatch):
    for modname in (
        "sglang.srt.function_call.function_call_parser",
        "sglang.srt.function_call",
        "sglang.srt.entrypoints.openai.protocol",
    ):
        mod = types.ModuleType(modname)
        mod.FunctionCallParser = _FakeParser
        monkeypatch.setitem(sys.modules, modname, mod)
    proto = sys.modules["sglang.srt.entrypoints.openai.protocol"]
    proto.Function = type("Function", (), {"__init__": lambda self, **kw: None})
    proto.Tool = type("Tool", (), {"__init__": lambda self, **kw: None})


def test_parse_tool_uses_sglang_path_extracts(monkeypatch):
    """With a tool_parser set, parse_tool_uses routes through FunctionCallParser
    and parses JSON arguments into a dict."""
    _install_fake_parser(monkeypatch)
    cleaned, calls, ill = parse_tool_uses("<tool>go</tool>", TOOLS, "qwen3_xml")
    assert len(calls) == 1
    assert calls[0]["name"] == "read"
    assert calls[0]["input"]["path"] == "x"
    assert ill is False
    assert "leftover" in cleaned  # parser returned the cleaned body


def test_parse_tool_uses_no_tool_call_returns_empty(monkeypatch):
    """When has_tool_call is False, no calls are extracted."""
    class _NoParser:
        def __init__(self, **kw):
            pass

        def has_tool_call(self, t):
            return False

        def parse_non_stream(self, t):  # pragma: no cover - not reached
            return t, []
    for modname in (
        "sglang.srt.function_call.function_call_parser",
        "sglang.srt.function_call",
        "sglang.srt.entrypoints.openai.protocol",
    ):
        mod = types.ModuleType(modname)
        mod.FunctionCallParser = _NoParser
        monkeypatch.setitem(sys.modules, modname, mod)
    proto = sys.modules["sglang.srt.entrypoints.openai.protocol"]
    proto.Function = type("Function", (), {"__init__": lambda self, **kw: None})
    proto.Tool = type("Tool", (), {"__init__": lambda self, **kw: None})

    _, calls, ill = parse_tool_uses("plain prose", TOOLS, "qwen3_xml")
    assert calls == []
    assert ill is False


def test_parse_tool_uses_ill_formed_args(monkeypatch):
    """A JSON arguments string that won't parse -> ill_formed + _raw_arguments."""

    class _BadCall:
        name = "read"
        parameters = "not json{{"

    class _Parser:
        def __init__(self, **kw):
            pass

        def has_tool_call(self, t):
            return True

        def parse_non_stream(self, t):
            return "", [_BadCall()]

    for modname in (
        "sglang.srt.function_call.function_call_parser",
        "sglang.srt.function_call",
        "sglang.srt.entrypoints.openai.protocol",
    ):
        mod = types.ModuleType(modname)
        mod.FunctionCallParser = _Parser
        monkeypatch.setitem(sys.modules, modname, mod)
    proto = sys.modules["sglang.srt.entrypoints.openai.protocol"]
    proto.Function = type("Function", (), {"__init__": lambda self, **kw: None})
    proto.Tool = type("Tool", (), {"__init__": lambda self, **kw: None})

    _, calls, ill = parse_tool_uses("<tool>", TOOLS, "qwen3_xml")
    assert ill is True
    assert calls[0]["input"] == {"_raw_arguments": "not json{{"}


def test_parse_tool_uses_no_parser_no_tools():
    """No tool_parser and no tools -> nothing extracted, text unchanged."""
    cleaned, calls, ill = parse_tool_uses("hello world", None, None)
    assert calls == []
    assert ill is False
    assert cleaned == "hello world"


# --- parse_model_output end-to-end ---


def test_parse_model_output_plain_text():
    out = parse_model_output("hello", tools_schema=None, tool_parser_name=None,
                             reasoning_parser_name=None)
    assert isinstance(out, ParsedModelOutput)
    assert out.text == "hello"
    assert out.reasoning == ""
    assert out.tool_uses == []
    assert out.ill_formed is False


def test_parse_model_output_strips_whitespace():
    out = parse_model_output("  hi  ", tools_schema=None, tool_parser_name=None,
                             reasoning_parser_name=None)
    assert out.text == "hi"


def test_parse_model_output_empty():
    out = parse_model_output("", tools_schema=None, tool_parser_name=None,
                             reasoning_parser_name=None)
    assert out.text == ""
    assert out.tool_uses == []
