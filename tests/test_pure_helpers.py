"""Unit tests for previously-uncovered pure helpers.

Covers three public functions with zero prior test references (per the coverage
audit): iter_image_blocks (multimodal), sid_from_bearer / sid_from_body
(downstream session-id resolution), parse_xml_tool_uses (parsing fallback).
All pure / no aiohttp / no network.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.midstream.multimodal import iter_image_blocks
from anyharness.adapters.downstream import sid_from_bearer, sid_from_body
from anyharness.parsing import parse_xml_tool_uses


# --------------------------------------------------------------------------- #
# iter_image_blocks — yields image MediaBlocks in content order
# --------------------------------------------------------------------------- #


def _msg(content):
    return {"role": "user", "content": content}


def test_iter_image_blocks_yields_in_content_order():
    msgs = [_msg([
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "url", "url": "https://x/1.jpg"}},
        {"type": "text", "text": "and"},
        {"type": "image_url", "image_url": {"url": "https://x/2.jpg"}},
    ])]
    blocks = list(iter_image_blocks(msgs))
    assert len(blocks) == 2
    assert [getattr(b, "url", None) for b in blocks] == ["https://x/1.jpg", "https://x/2.jpg"]


def test_iter_image_blocks_accepts_all_three_image_types():
    msgs = [_msg([
        {"type": "image", "source": {"type": "url", "url": "u1"}},
        {"type": "image_url", "image_url": {"url": "u2"}},
        {"type": "input_image", "image_url": {"url": "u3"}},
    ])]
    assert len(list(iter_image_blocks(msgs))) == 3


def test_iter_image_blocks_skips_non_image_and_non_list_content():
    msgs = [
        _msg([{"type": "text", "text": "no image here"}]),
        _msg("plain string content"),
        _msg([{"type": "image", "source": {"type": "url", "url": "u"}}]),
        {"not": "a dict"},
    ]
    blocks = list(iter_image_blocks(msgs))
    assert len(blocks) == 1
    assert blocks[0].url == "u"


def test_iter_image_blocks_empty():
    assert list(iter_image_blocks([])) == []
    assert list(iter_image_blocks([_msg("hi"), _msg([{"type": "text", "text": "x"}])])) == []


# --------------------------------------------------------------------------- #
# sid_from_bearer — Authorization: Bearer <sid>
# --------------------------------------------------------------------------- #


class _FakeReq:
    def __init__(self, headers):
        self.headers = headers


def test_sid_from_bearer_extracts_sid():
    assert sid_from_bearer(_FakeReq({"Authorization": "Bearer abc123"})) == "abc123"


def test_sid_from_bearer_case_insensitive_scheme():
    assert sid_from_bearer(_FakeReq({"Authorization": "bearer XYZ"})) == "XYZ"
    assert sid_from_bearer(_FakeReq({"Authorization": "BEARER mIxEd"})) == "mIxEd"


def test_sid_from_bearer_strips_whitespace():
    assert sid_from_bearer(_FakeReq({"Authorization": "Bearer   spaced   "})) == "spaced"


def test_sid_from_bearer_absent_or_malformed():
    assert sid_from_bearer(_FakeReq({})) is None
    assert sid_from_bearer(_FakeReq({"Authorization": "Basic xyz"})) is None
    assert sid_from_bearer(_FakeReq({"Authorization": "Bearer  "})) is None


# --------------------------------------------------------------------------- #
# sid_from_body — OpenAI-shape metadata.session_id / user
# --------------------------------------------------------------------------- #


def test_sid_from_body_metadata_session_id_wins():
    assert sid_from_body({"metadata": {"session_id": "s1"}, "user": "u1"}) == "s1"


def test_sid_from_body_falls_back_to_user():
    assert sid_from_body({"user": "u1"}) == "u1"


def test_sid_from_body_none_and_empty():
    assert sid_from_body(None) is None
    assert sid_from_body({}) is None
    assert sid_from_body({"metadata": {}}) is None
    assert sid_from_body({"metadata": {"session_id": ""}}) is None


_TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {}}}]


# --------------------------------------------------------------------------- #
# parse_xml_tool_uses — XML-ish tool-call fallback parser
#
# Both shapes are wrapped in an outer boundary token. Built from chr() so the
# literal tags never appear in the source (they confuse some editors/tooling).
#   function shape:  Elsa-seq:  Elsa<function=NAME>...<parameter=K>V</parameter>...</function> Elsa
#   argkv shape:     Elsa-seq:  Elsa NAME <parameter=K>V</parameter>... Elsa
# --------------------------------------------------------------------------- #

# Build the outer boundary tokens from chr() (they are plain ASCII but kept
# chr-built to avoid the literal tags in source).
_OP = chr(60) + "tool_call" + chr(62)            # open: <...>
_CL = chr(60) + "/tool_call" + chr(62)           # close: </...>
# argkv inner-pair tokens (chr-built to avoid literal tags in source).
OPEN = chr(60) + "arg_key" + chr(62)
OPENV = chr(60) + "arg_value" + chr(62)
CLOSK = chr(60) + "/arg_key" + chr(62)
CLOSV = chr(60) + "/arg_value" + chr(62)


def _make_function_call(name, params):
    inner = "".join(f"<parameter={k}>{v}</parameter>" for k, v in params.items())
    return _OP + f"<function={name}>{inner}</function>" + _CL


def _make_argkv_call(name, params):
    # argkv pair shape: arg_key/K/arg_key arg_value/V/arg_value
    inner = "".join(OPEN+k+CLOSK+OPENV+v+CLOSV for k, v in params.items())
    return _OP + name + inner + _CL


def test_parse_xml_function_tag_shape():
    text = "before " + _make_function_call("read", {"path": "/x"}) + " after"
    cleaned, calls = parse_xml_tool_uses(text, _TOOLS)
    assert calls == [{"name": "read", "input": {"path": "/x"}}]
    assert "before" in cleaned and "after" in cleaned
    assert "function=read" not in cleaned


def test_parse_xml_argkv_shape():
    text = "q " + _make_argkv_call("read", {"path": "/y"}) + " rest"
    cleaned, calls = parse_xml_tool_uses(text, _TOOLS)
    assert calls == [{"name": "read", "input": {"path": "/y"}}]
    assert "q" in cleaned and "rest" in cleaned


def test_parse_xml_skips_unknown_tool():
    text = "before " + _make_function_call("unknown", {"k": "v"}) + " after"
    cleaned, calls = parse_xml_tool_uses(text, _TOOLS)
    assert calls == []
    assert "function=unknown" in cleaned  # preserved (not silently dropped)


def test_parse_xml_no_call_returns_text_unchanged():
    text = "just plain text, no tool call"
    cleaned, calls = parse_xml_tool_uses(text, _TOOLS)
    assert calls == []
    assert cleaned == text


def test_parse_xml_empty_tools_schema():
    text = "plain " + _make_function_call("read", {"path": "/x"})
    cleaned, calls = parse_xml_tool_uses(text, [])
    assert calls == []
    assert "function=read" in cleaned  # read not in schema; preserved


def test_parse_xml_multiple_calls():
    text = (_make_function_call("read", {"path": "/a"})
            + " mid "
            + _make_function_call("read", {"path": "/b"}))
    cleaned, calls = parse_xml_tool_uses(text, _TOOLS)
    assert calls == [{"name": "read", "input": {"path": "/a"}},
                     {"name": "read", "input": {"path": "/b"}}]
    assert "mid" in cleaned
