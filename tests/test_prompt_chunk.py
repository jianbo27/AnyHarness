"""Self-checks for the PromptChunk dict-subclass hierarchy (tinker/mint chunks).

Locks the typed builders + factory + JSON/dict-equality invariants. Mirrors the
ToolCall/ContentBlock pattern: wire boundary stays JSON dict, == stays plain
dict equality, json.dumps unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.upstream import (
    PromptChunk,
    EncodedTextChunk,
    ImageChunk,
    ImageAssetPointerChunk,
    chunk_from_dict,
)


def test_encoded_text_chunk_builder_and_props():
    c = EncodedTextChunk.from_tokens([1, 2, 3])
    assert isinstance(c, EncodedTextChunk) and isinstance(c, PromptChunk) and isinstance(c, dict)
    assert c.kind == "encoded_text"
    assert c.tokens == [1, 2, 3]
    assert c.length == 3
    # wire shape unchanged
    assert c == {"type": "encoded_text", "tokens": [1, 2, 3]}


def test_image_chunk_builder_optional_expected_tokens():
    c = ImageChunk.from_bytes("AAAA", fmt="jpeg", expected_tokens=64)
    assert isinstance(c, ImageChunk)
    assert c.data == "AAAA" and c.format == "jpeg" and c.expected_tokens == 64
    assert c.length == 64  # context length contributed
    # expected_tokens optional
    c2 = ImageChunk.from_bytes("BBBB")
    assert c2.expected_tokens is None and c2.length == 0
    assert c2.format == "jpeg"  # default


def test_image_asset_pointer_chunk():
    c = ImageAssetPointerChunk.from_url("https://x/a.jpg")
    assert isinstance(c, ImageAssetPointerChunk)
    assert c.location == "https://x/a.jpg" and c.format == "jpeg"
    assert c.length == 0  # no expected_tokens


def test_factory_upgrades_known_types():
    assert isinstance(chunk_from_dict({"type": "encoded_text", "tokens": [1]}), EncodedTextChunk)
    assert isinstance(chunk_from_dict({"type": "image", "data": "x", "format": "png"}), ImageChunk)
    assert isinstance(chunk_from_dict({"type": "image_asset_pointer", "location": "u"}), ImageAssetPointerChunk)


def test_factory_unknown_type_stays_plain_dict():
    raw = {"type": "dmel", "dmel": "base64tensor"}
    out = chunk_from_dict(raw)
    assert out is raw  # unknown -> unchanged by identity, no upgrade


def test_factory_idempotent_on_typed():
    c = EncodedTextChunk.from_tokens([1])
    assert chunk_from_dict(c) is c  # already typed -> unchanged


def test_json_round_trip_and_dict_equality():
    """Wire boundary is JSON: a typed chunk serializes byte-identically and
    equals the plain dict (tree history-matching contract preserved)."""
    for c in (EncodedTextChunk.from_tokens([1, 2]),
              ImageChunk.from_bytes("AAAA", expected_tokens=4),
              ImageAssetPointerChunk.from_url("https://x/a.jpg")):
        assert json.loads(json.dumps(c)) == c
        assert c == dict(c)


def test_render_prompt_chunks_emits_typed_chunks():
    """render_prompt_chunks produces typed EncodedTextChunk/ImageChunk subclasses,
    not bare dicts (the PromptChunk hierarchy is the chunk-of-record on the wire)."""
    pytest = sys.modules.get("pytest") or __import__("pytest")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    from anyharness.adapters.midstream import AdapterTokenizer
    at = AdapterTokenizer(AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B"))
    chunks = at.render_prompt_chunks(
        [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
            {"type": "text", "text": "ok"}]}],
        tools=None, add_generation_prompt=True)
    assert all(isinstance(c, PromptChunk) for c in chunks)
    assert isinstance(chunks[0], EncodedTextChunk)
    assert isinstance(chunks[1], ImageAssetPointerChunk)
    assert isinstance(chunks[2], EncodedTextChunk)
