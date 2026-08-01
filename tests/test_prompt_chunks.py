"""Self-checks for _render_prompt_chunks: multimodal prompt -> tinker/mint chunks.

Locks that an image block in message content is split into an
encoded_text / image (or image_asset_pointer) / encoded_text chunk sequence at
the correct position, and that the no-media path is byte-identical to the old
single-encoded_text prompt_ids path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def tok():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def _chunks(messages, tok):
    from anyharness.adapters.midstream import _render_prompt_chunks
    return _render_prompt_chunks(messages, tok, tools=None, add_generation_prompt=True)


def test_no_media_is_single_encoded_text_chunk(tok):
    """No image blocks -> one encoded_text chunk (the old prompt_ids path)."""
    chunks = _chunks([{"role": "user", "content": "hi"}], tok)
    assert len(chunks) == 1
    assert chunks[0]["type"] == "encoded_text"
    assert isinstance(chunks[0]["tokens"], list)
    assert all(isinstance(t, int) for t in chunks[0]["tokens"])


def test_no_media_chunk_matches_render_prompt_for(tok):
    """The single chunk's tokens equal the whole-prompt render (byte-identical)."""
    from anyharness.adapters.midstream import _render_token_ids
    msgs = [{"role": "user", "content": "hello world"}]
    ids = _render_token_ids(msgs, tok, tools=None, add_generation_prompt=True)
    chunks = _chunks(msgs, tok)
    assert chunks[0]["tokens"] == ids


def test_url_image_splits_into_three_chunks(tok):
    """text / image_asset_pointer / text — image at its content position."""
    chunks = _chunks([{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
        {"type": "text", "text": "?"},
    ]}], tok)
    assert [c["type"] for c in chunks] == ["encoded_text", "image_asset_pointer", "encoded_text"]
    assert chunks[1]["location"] == "https://x/a.jpg"
    assert chunks[1]["format"] in ("png", "jpeg")
    # the vision placeholder tokens are NOT in the encoded_text chunks (replaced)
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    assert all(pad not in c["tokens"] for c in chunks if c["type"] == "encoded_text")
    assert all(tok.convert_tokens_to_ids("<|vision_start|>") not in c["tokens"]
               for c in chunks if c["type"] == "encoded_text")


def test_base64_image_emits_image_chunk(tok):
    """A data-URI image -> an image chunk carrying the base64 data."""
    chunks = _chunks([{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        {"type": "text", "text": "ok"},
    ]}], tok)
    types = [c["type"] for c in chunks]
    assert "image" in types
    img = next(c for c in chunks if c["type"] == "image")
    assert img["data"] == "AAAA"
    assert img["format"] == "jpeg"


def test_multiple_images_pair_in_order(tok):
    """Two images -> two image chunks, in content order, each at its position."""
    chunks = _chunks([{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://x/1.jpg"}},
        {"type": "text", "text": "and"},
        {"type": "image", "source": {"type": "url", "url": "https://x/2.jpg"}},
    ]}], tok)
    ptrs = [c for c in chunks if c["type"] == "image_asset_pointer"]
    assert len(ptrs) == 2
    assert [p["location"] for p in ptrs] == ["https://x/1.jpg", "https://x/2.jpg"]


def test_no_tokenizer_returns_single_chunk_fallthrough():
    """When the tokenizer has no vision placeholder tokens, the no-media fast path
    still returns one encoded_text chunk; with a media block it also degrades to a
    single chunk (can't place the image) rather than crashing."""
    # simulate by importing the function and passing a tokenizer-like object with
    # convert_tokens_to_ids returning the unk id for the placeholder names.
    from anyharness.adapters.midstream import _render_prompt_chunks, _render_token_ids

    class _FakeTok:
        unk_token_id = 0

        def convert_tokens_to_ids(self, name):
            return 0  # unknown -> unk id -> treated as "not found"

        def apply_chat_template(self, msgs, **kw):
            # return a flat token list with no placeholders
            return {"input_ids": [1, 2, 3]}

    chunks = _render_prompt_chunks(
        [{"role": "user", "content": [
            {"type": "text", "text": "x"},
            {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
        ]}], _FakeTok(), tools=None)
    # no placeholders found -> single encoded_text chunk (image dropped, not crashed)
    assert len(chunks) == 1
    assert chunks[0]["type"] == "encoded_text"
