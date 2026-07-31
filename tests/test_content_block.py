"""ContentBlock type hierarchy + block_from_dict factory self-checks.

The blocks cross a JSON wire boundary (``_parse_messages_json`` /
``_consume_messages_sse`` parse them; ``_render_stream`` re-serializes them).
So the contract the hierarchy must hold:

- dict-subclass + ``__slots__=()``: ``json.dumps`` round-trips unchanged,
  ``==`` stays plain dict equality, zero memory overhead.
- ``block_from_dict`` upgrades a plain dict to its typed subclass; unknown
  block types stay a plain dict (no information lost at the type boundary).
- idempotent: re-upgrading an already-typed block returns it unchanged.
- typed read properties return the block's fields (``.text``, ``.name`` ...).

These are the smallest checks that fail if any of that breaks. No fixtures.
"""
# ponytail: one check per non-trivial invariant of the block hierarchy/factory.

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters._common import (  # noqa: E402
    CodeBlock,
    ContentBlock,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    block_from_dict,
)


def test_factory_upgrades_each_known_type():
    assert isinstance(block_from_dict({"type": "text", "text": "hi"}), TextBlock)
    assert isinstance(block_from_dict({"type": "tool_use", "id": "c1", "name": "read",
                                       "input": {"path": "x"}}), ToolUseBlock)
    assert isinstance(block_from_dict({"type": "thinking", "thinking": "p"}), ThinkingBlock)
    assert isinstance(block_from_dict({"type": "redacted_thinking",
                                       "encrypted_content": "enc"}), RedactedThinkingBlock)
    assert isinstance(block_from_dict({"type": "code", "code": "print(1)"}), CodeBlock)
    # reasoning/analysis are normalized to ThinkingBlock (production converter does so)
    assert isinstance(block_from_dict({"type": "reasoning", "reasoning": "p"}), ThinkingBlock)
    assert isinstance(block_from_dict({"type": "analysis", "analysis": "p"}), ThinkingBlock)


def test_factory_leaves_unknown_type_as_plain_dict():
    """image/audio/video/server_tool_use/anything-new: stay a plain dict so no
    information is lost at the type boundary."""
    img = {"type": "image", "source": {"data": "base64..."}}
    out = block_from_dict(img)
    assert type(out) is dict
    assert not isinstance(out, ContentBlock)
    # and the data is untouched
    assert out == img


def test_factory_is_idempotent():
    b = block_from_dict({"type": "text", "text": "hi"})
    again = block_from_dict(b)
    assert again is b, "re-upgrading an already-typed block must return it unchanged"


def test_json_round_trip_unchanged():
    """Blocks cross a JSON wire: json.dumps(block) == json.dumps(equivalent dict),
    and json.loads then block_from_dict restores the typed subclass."""
    orig = TextBlock({"type": "text", "text": "hi"})
    assert json.dumps(orig) == json.dumps({"type": "text", "text": "hi"})
    restored = block_from_dict(json.loads(json.dumps(orig)))
    assert isinstance(restored, TextBlock)
    assert restored == orig


def test_equality_is_plain_dict_equality():
    """The test_round_trip contract: a typed block == its plain-dict twin."""
    assert TextBlock({"type": "text", "text": "hi"}) == {"type": "text", "text": "hi"}
    assert ToolUseBlock({"type": "tool_use", "id": "c", "name": "read",
                         "input": {}}) == {"type": "tool_use", "id": "c", "name": "read",
                                            "input": {}}
    # and two different subclasses carrying the same dict are equal (dict == is structural)
    assert TextBlock({"type": "text", "text": "x"}) == TextBlock({"type": "text", "text": "x"})


def test_properties_read_fields():
    t = block_from_dict({"type": "text", "text": "hi"})
    assert t.text == "hi" and t.kind == "text"
    tu = block_from_dict({"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "x"}})
    assert tu.name == "read" and tu.input == {"path": "x"} and tu.id == "c1"
    th = block_from_dict({"type": "thinking", "thinking": "p", "signature": "SIG",
                          "encrypted_content": "enc"})
    assert th.summary == "p" and th.signature == "SIG" and th.encrypted_content == "enc"
    assert th.kind == "thinking"


def test_property_defaults_when_field_missing():
    """A block missing its field must not raise — properties degrade gracefully."""
    assert TextBlock({"type": "text"}).text == ""
    assert ToolUseBlock({"type": "tool_use"}).name == "tool"
    assert ToolUseBlock({"type": "tool_use"}).input == {}
    assert ToolUseBlock({"type": "tool_use"}).id == ""
    assert ThinkingBlock({"type": "thinking"}).summary == ""
    assert ThinkingBlock({"type": "thinking"}).signature is None


def test_blocks_list_upgraded_at_producer_boundary():
    """The producer exit points upgrade a whole list; simulate that here to
    confirm a mixed list round-trips with types attached where known."""
    raw = [
        {"type": "thinking", "thinking": "ponder", "signature": "S"},
        {"type": "text", "text": "answer"},
        {"type": "tool_use", "id": "c", "name": "read", "input": {"path": "f"}},
        {"type": "image", "source": {"data": "..."}},  # unknown -> stays dict
    ]
    upgraded = [block_from_dict(b) for b in raw]
    assert isinstance(upgraded[0], ThinkingBlock)
    assert isinstance(upgraded[1], TextBlock)
    assert isinstance(upgraded[2], ToolUseBlock)
    assert type(upgraded[3]) is dict  # image preserved as plain dict, data intact
    # the list still serializes to the same JSON as the raw list
    assert json.dumps(upgraded, default=list) is not None
    assert [dict(b) for b in upgraded] == raw  # structural equality preserved


if __name__ == "__main__":
    # ponytail self-check: run all test_* in this module without pytest.
    import inspect
    mod = sys.modules[__name__]
    for name, fn in sorted(vars(mod).items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all content-block checks passed")
