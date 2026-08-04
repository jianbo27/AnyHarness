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

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.downstream.common import (  # noqa: E402
    CodeBlock,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    MediaBlock,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    VideoBlock,
    AudioBlock,
    block_from_dict,
)
from anyharness.adapters.wire_model import WireModel, to_wire, wire_dumps  # noqa: E402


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
    """server_tool_use/anything-new: stay a plain dict so no information is lost
    at the type boundary. (Known multimodal types — image/audio/video/document —
    upgrade to their MediaBlock subclass; see the multimodal samples in
    _BLOCK_SAMPLES.)"""
    stu = {"type": "server_tool_use", "name": "web_search", "input": {"q": "x"}}
    out = block_from_dict(stu)
    assert type(out) is dict
    assert not isinstance(out, ContentBlock)
    # and the data is untouched
    assert out == stu


def test_factory_is_idempotent():
    b = block_from_dict({"type": "text", "text": "hi"})
    again = block_from_dict(b)
    assert again is b, "re-upgrading an already-typed block must return it unchanged"


def test_json_round_trip_unchanged():
    """Blocks cross a JSON wire: wire_dumps(block) == json.dumps(equivalent dict),
    and json.loads then block_from_dict restores the typed subclass. The carriers
    are pydantic WireModels now, so bare json.dumps(block) raises — wire_dumps is
    the wire-serialization path (a BaseModel is not a dict)."""
    orig = TextBlock({"type": "text", "text": "hi"})
    assert wire_dumps(orig) == json.dumps({"type": "text", "text": "hi"})
    restored = block_from_dict(json.loads(wire_dumps(orig)))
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
        {"type": "image", "source": {"type": "url", "url": "https://x/i.jpg"}},  # ImageBlock
    ]
    upgraded = [block_from_dict(b) for b in raw]
    assert isinstance(upgraded[0], ThinkingBlock)
    assert isinstance(upgraded[1], TextBlock)
    assert isinstance(upgraded[2], ToolUseBlock)
    assert isinstance(upgraded[3], ImageBlock)
    # the list still serializes to the same JSON as the raw list (wire_dumps
    # unwraps WireModel blocks to their wire dicts)
    assert wire_dumps(upgraded) is not None
    assert [to_wire(b) for b in upgraded] == raw  # structural equality preserved


# =========================================================================== #
# Strict lossless-idempotent invariants (layered).
#
# The factory's contract is three identity/value rules, verified earlier by
# hand but never pinned as assertions. These tests pin them so a future
# "optimization" (sharing storage instead of copying, returning a sibling
# subclass, skipping the type lookup) cannot silently break the wire contract.
#
# Each layer is one test; failure names the broken layer. Parametrized over a
# full block sample table so every type is exercised, including the unknown
# (image) and empty-dict edges. No new dependency — plain parametrize.
# =========================================================================== #

# (id, plain-dict input, expected upgraded type or None=stays plain dict)
_BLOCK_SAMPLES = [
    ("text", {"type": "text", "text": "hi"}, TextBlock),
    ("text-empty", {"type": "text", "text": ""}, TextBlock),
    ("tool_use", {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "x"}}, ToolUseBlock),
    ("tool_use-noinput", {"type": "tool_use", "id": "", "name": "t"}, ToolUseBlock),
    ("thinking", {"type": "thinking", "thinking": "p", "signature": "SIG", "encrypted_content": "enc"}, ThinkingBlock),
    ("thinking-provonly", {"type": "thinking", "signature": "S"}, ThinkingBlock),
    ("reasoning-alias", {"type": "reasoning", "reasoning": "r"}, ThinkingBlock),
    ("analysis-alias", {"type": "analysis", "analysis": "a"}, ThinkingBlock),
    ("redacted", {"type": "redacted_thinking", "encrypted_content": "enc"}, RedactedThinkingBlock),
    ("code", {"type": "code", "code": "print(1)"}, CodeBlock),
    # multimodal: each backend's wire type -> its MediaBlock subclass.
    ("image-base64", {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}, ImageBlock),
    ("image-url", {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}}, ImageBlock),
    ("image-file", {"type": "image", "source": {"type": "file", "file_id": "file_123"}}, ImageBlock),
    ("image_url-openai", {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}}, ImageBlock),
    ("image_url-url", {"type": "image_url", "image_url": {"url": "https://x/b.jpg"}}, ImageBlock),
    ("input_image-responses", {"type": "input_image", "image_url": {"url": "https://x/c.jpg"}}, ImageBlock),
    ("video_url-sglang", {"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}, VideoBlock),
    ("input_audio-responses", {"type": "input_audio", "input_audio": {"data": "CCCC", "format": "wav"}}, AudioBlock),
    ("audio-bare", {"type": "audio", "audio": "b64"}, AudioBlock),
    ("document-pdf", {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "DDDD"}}, DocumentBlock),
    ("input_file-responses", {"type": "input_file", "file_id": "file_456"}, DocumentBlock),
    # genuinely unknown types stay plain dict (no information lost).
    ("server_tool_use-unknown", {"type": "server_tool_use", "name": "web"}, dict),
    ("empty-dict", {}, dict),
]


def _samples():
    """Yield (id, input, expected_type) — plain tuples so __main__ can iterate
    without pytest's parametrize decorator."""
    yield from _BLOCK_SAMPLES


@pytest.mark.parametrize("cid,block,expected", list(_BLOCK_SAMPLES),
                         ids=[s[0] for s in _BLOCK_SAMPLES])
def test_L1_upgrade_is_lossless_in_value(cid, block, expected):
    """L1 — value lossless: upgrading preserves every field, structurally.

    ``block_from_dict(b) == b`` regardless of whether b became a typed subclass
    or stayed a plain dict. This is the core losslessness contract — a block's
    fields are never dropped or rewritten at the type boundary.
    """
    assert block_from_dict(block) == block


@pytest.mark.parametrize("cid,block,expected", list(_BLOCK_SAMPLES),
                         ids=[s[0] for s in _BLOCK_SAMPLES])
def test_L2_factory_is_identity_idempotent(cid, block, expected):
    """L2 — identity idempotent: ``f(f(x)) is f(x)``.

    Not just value-equal — the *same object*. A second upgrade must not allocate
    a fresh copy. Breaking this (e.g. always re-wrapping) would leak copies on
    every producer→consumer hop and silently change identity-sensitive equality.
    """
    once = block_from_dict(block)
    twice = block_from_dict(once)
    assert once is twice, f"{cid}: f(f(x)) is not f(x) — copy leak on re-upgrade"


@pytest.mark.parametrize("cid,block,expected", list(_BLOCK_SAMPLES),
                         ids=[s[0] for s in _BLOCK_SAMPLES])
def test_L3_upgrade_type_is_stable(cid, block, expected):
    """L3 — type stable: the type of ``f(x)`` is final; re-upgrading does not
    flip it to a sibling subclass. Guards against the _BLOCK_TYPES map changing
    an already-upgraded block's mind."""
    once = block_from_dict(block)
    assert type(once) is expected, (
        f"{cid}: expected {expected.__name__}, got {type(once).__name__}")
    twice = block_from_dict(once)
    assert type(twice) is expected, (
        f"{cid}: type drifted {type(once).__name__} -> {type(twice).__name__} on re-upgrade")


@pytest.mark.parametrize("cid,block,expected", list(_BLOCK_SAMPLES),
                         ids=[s[0] for s in _BLOCK_SAMPLES])
def test_L4_json_round_trip_lossless(cid, block, expected):
    """L4 — JSON lossless: the wire boundary is JSON. Serialization of the
    upgraded block must equal ``json.dumps`` of the input (no extra/missing
    keys), and re-parsing + re-upgrading recovers a value-equal typed block.
    Known types are WireModels (serialized via wire_dumps — a BaseModel is not a
    dict, so bare json.dumps raises); unknown types stay plain dicts (json.dumps
    unchanged)."""
    upgraded = block_from_dict(block)
    dump = wire_dumps if isinstance(upgraded, WireModel) else json.dumps
    assert dump(upgraded, sort_keys=True) == json.dumps(block, sort_keys=True), (
        f"{cid}: wire serialization diverged after upgrade")
    if expected is dict:
        return  # unknown types have no subclass to recover
    reparsed = block_from_dict(json.loads(dump(upgraded)))
    assert reparsed == upgraded, f"{cid}: value changed across json round-trip"
    assert isinstance(reparsed, expected), (
        f"{cid}: type lost across json round-trip ({type(reparsed).__name__})")


@pytest.mark.parametrize("cid,block,expected", list(_BLOCK_SAMPLES),
                         ids=[s[0] for s in _BLOCK_SAMPLES])
def test_L5_upgrade_preserves_input_identity_when_unknown(cid, block, expected):
    """L5 — unknown-type identity: for block types the factory does NOT know
    (image/audio/server_tool_use/empty), ``f(x) is x`` — the original object is
    returned untouched, zero copy. Known types allocate a typed wrapper (a
    shallow copy of the dict); unknown types must not pay that cost nor risk a
    divergent copy. This pins the asymmetry explicitly so it can't flip."""
    out = block_from_dict(block)
    if expected is dict:
        assert out is block, (
            f"{cid}: unknown type copied ({type(out).__name__}) — must pass through by identity")
    else:
        assert out is not block, (
            f"{cid}: known type returned input by identity — upgrade must wrap")


def test_L6_end_to_end_pipeline_lossless():
    """L6 — end-to-end: SamplingResult → MidStreamResponse carries content_blocks
    by reference (from_result is field-for-field, no transform). After upgrading
    at the producer boundary, the blocks survive the carrier hop value-equal and
    type-stable — the typed subclass is not stripped to plain dict."""
    from anyharness.adapters.upstream import SamplingResult
    from anyharness.adapters.types import MidStreamResponse
    from anyharness.trajectory import TurnRecord

    blocks = [block_from_dict(b) for _, b, _ in _BLOCK_SAMPLES]
    turn = TurnRecord(prompt_ids=[1], output_ids=[2], finish_reason="stop",
                      output_log_probs=[-0.1])
    result = SamplingResult(turn=turn, content_blocks=blocks,
                            usage={"input_tokens": 1, "output_tokens": 1})
    mid = MidStreamResponse.from_result(result)
    # from_result passes the list through by reference — same list object
    assert mid.content_blocks is result.content_blocks
    # value-equal to the upgraded list, and to a fresh-upgrade of the same inputs
    assert mid.content_blocks == blocks
    assert mid.content_blocks == [block_from_dict(b) for _, b, _ in _BLOCK_SAMPLES]
    # type-stable: each upgraded block's subclass survives the carrier hop
    # (MidStreamResponse.from_result must not strip a TextBlock back to dict).
    expected_types = [exp for _, _, exp in _BLOCK_SAMPLES]
    assert len(mid.content_blocks) == len(expected_types)
    for carried, expected in zip(mid.content_blocks, expected_types):
        assert type(carried) is expected, (
            f"subclass {expected.__name__} stripped to "
            f"{type(carried).__name__} across MidStreamResponse.from_result")


def test_L7_double_upgrade_list_no_copy_leak():
    """L7 — list-level idempotency: upgrading a list, then upgrading it again,
    yields element-wise identity (``out[i] is once[i]``). Guards the producer
    exit points (``[block_from_dict(b) for b in blocks]``) against re-running on
    an already-upgraded list and allocating a second generation of wrappers."""
    raw = [b for _, b, _ in _BLOCK_SAMPLES]
    once = [block_from_dict(b) for b in raw]
    twice = [block_from_dict(b) for b in once]
    assert all(a is b for a, b in zip(once, twice)), (
        "list re-upgrade allocated fresh wrappers — copy leak")


def test_all_known_wire_types_in_sample_table():
    """L0 — coverage guard: every block type the factory maps (the keys of
    _BLOCK_TYPES) has at least one sample in _BLOCK_SAMPLES. If a new type is
    added to the factory map without a sample here, the lossless/idempotent
    invariants silently stop covering it."""
    from anyharness.adapters.downstream.common import _BLOCK_TYPES
    sampled_types = {b.get("type") for _, b, _ in _BLOCK_SAMPLES if b.get("type")}
    missing = set(_BLOCK_TYPES) - sampled_types
    assert not missing, f"factory types without a sample: {sorted(missing)}"


if __name__ == "__main__":
    # ponytail self-check: run all test_* in this module without pytest.
    # parametrized tests are driven by iterating the sample table manually.
    mod = sys.modules[__name__]

    def _is_parametrized(fn):
        marks = getattr(fn, "pytestmark", []) or []
        return any(
            getattr(m, "name", "") == "parametrize"
            or type(m).__name__ == "Mark" and getattr(m, "name", "") == "parametrize"
            for m in marks
        )

    for name, fn in sorted(vars(mod).items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        if _is_parametrized(fn):
            for cid, block, expected in _BLOCK_SAMPLES:
                fn(cid=cid, block=block, expected=expected)
            print(f"ok  {name} (x{len(_BLOCK_SAMPLES)})")
        else:
            fn()
            print(f"ok  {name}")
    print("all content-block checks passed")

