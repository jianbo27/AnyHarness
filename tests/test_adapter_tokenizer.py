"""Self-checks for AdapterTokenizer: centralized render/encode/decode + vision detection.

Locks that the wrapper centralizes the scattered tokenizer operations
(apply_chat_template / encode / decode / convert_tokens_to_ids / name_or_path)
and that __getattr__ forwards raw-tokenizer attrs so existing callers are
unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def atok():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    from anyharness.adapters.midstream import AdapterTokenizer
    return AdapterTokenizer(AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B"))


def test_attr_forwarding(atok):
    """Unknown attrs forward to the raw tokenizer (unk_token_id, name_or_path)."""
    assert atok.unk_token_id == atok.raw.unk_token_id
    assert atok.name_or_path == atok.raw.name_or_path
    assert atok.convert_tokens_to_ids("hello") == atok.raw.convert_tokens_to_ids("hello")


def test_vision_capable(atok):
    """Qwen3.5-4B is a VL model: vision placeholders resolve + is_vision_capable."""
    start, pad, end = atok.vision_placeholder_ids
    assert start is not None and pad is not None
    assert end is not None  # Qwen3-VL has <|vision_end|>
    assert atok.is_vision_capable is True


def test_encode_decode_round_trip(atok):
    ids = atok.encode("hello world", add_special_tokens=False)
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert atok.decode(ids, skip_special_tokens=False) == "hello world"


def test_render_prompt_ids_matches_module(atok):
    """AdapterTokenizer.render_prompt_ids == the module-level _render_token_ids."""
    from anyharness.adapters.midstream import _render_token_ids
    msgs = [{"role": "user", "content": "hi there"}]
    a = atok.render_prompt_ids(msgs, tools=None, add_generation_prompt=True)
    b = _render_token_ids(msgs, atok.raw, tools=None, add_generation_prompt=True)
    assert a == b


def test_render_prompt_chunks_delegates(atok):
    """render_prompt_chunks == module _render_prompt_chunks (same split)."""
    from anyharness.adapters.midstream import _render_prompt_chunks
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
        {"type": "text", "text": "ok"}]}]
    a = atok.render_prompt_chunks(msgs, tools=None, add_generation_prompt=True)
    b = _render_prompt_chunks(msgs, atok.raw, tools=None, add_generation_prompt=True)
    assert a == b
    assert [c["type"] for c in a] == ["encoded_text", "image_asset_pointer", "encoded_text"]


def test_no_vision_placeholder_falls_back_to_single_chunk():
    """A tokenizer with no vision placeholders: render_prompt_chunks degrades to
    one encoded_text chunk (image dropped) rather than crashing."""
    from anyharness.adapters.midstream import AdapterTokenizer

    class _FakeTok:
        unk_token_id = 0
        name_or_path = "fake"

        def convert_tokens_to_ids(self, name):
            return 0  # unknown -> unk -> "not found"

        def apply_chat_template(self, msgs, **kw):
            return {"input_ids": [1, 2, 3]}

    atok = AdapterTokenizer(_FakeTok())
    assert atok.is_vision_capable is False
    chunks = atok.render_prompt_chunks(
        [{"role": "user", "content": [
            {"type": "text", "text": "x"},
            {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}}]}],
        tools=None, add_generation_prompt=True)
    assert len(chunks) == 1
    assert chunks[0]["type"] == "encoded_text"


def test_expected_image_tokens_matches_backend(atok):
    """The pure-Python smart_resize formula computes expected_tokens without
    torchvision, matching what the tinker/mint backend's vision encoder expects.

    Verified against tinker-prod: a 64x64 image yields 64 tokens (min_pixels=65536
    resizes the small image up). The backend rejects a wrong count
    ("Expected N tokens, got M from image")."""
    import io
    from PIL import Image
    # 64x64 red square -> backend said 64
    pil = Image.new("RGB", (64, 64), (255, 0, 0))
    buf = io.BytesIO(); pil.save(buf, format="JPEG")
    assert atok._expected_image_tokens(buf.getvalue()) == 64
    # small images all hit min_pixels and resize to the same patch count
    for sz in (8, 32, 64, 128):
        pil = Image.new("RGB", (sz, sz), (0, 0, 0))
        buf = io.BytesIO(); pil.save(buf, format="JPEG")
        assert atok._expected_image_tokens(buf.getvalue()) == 64
    # image_config reflects Qwen3-VL defaults read from preprocessor_config.json
    assert atok.image_config == (16, 2, 65536, 16777216)


def test_image_chunk_jpeg_reencode_and_expected_tokens(atok):
    """render_prompt_chunks emits an image chunk with JPEG bytes + expected_tokens
    for a base64 (PNG) source — the cookbook alignment the vision encoder needs."""
    import io, base64
    from PIL import Image
    pil = Image.new("RGBA", (64, 64), (255, 0, 0, 255))  # RGBA PNG -> JPEG
    buf = io.BytesIO(); pil.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
    ]}]
    chunks = atok.render_prompt_chunks(msgs, tools=None, add_generation_prompt=True)
    img = next(c for c in chunks if c["type"] == "image")
    assert img["format"] == "jpeg"  # re-encoded from PNG
    assert img["expected_tokens"] == 64
    # data decodes to valid JPEG bytes
    assert base64.b64decode(img["data"])[:2] == b"\xff\xd8"  # JPEG SOI marker



def test_image_data_uris_for_sglang(atok):
    """image_data_uris extracts JPEG data-URIs in content order for sglang's
    image_data field (sglang misreads raw base64 as a file path, so the data:
    prefix is required). URL images pass through as-is."""
    import io, base64
    from PIL import Image
    pil = Image.new("RGBA", (64, 64), (255, 0, 0, 255))  # RGBA PNG -> JPEG
    buf = io.BytesIO(); pil.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "a"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
        {"type": "text", "text": "b"},
        {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
    ]}]
    uris = atok.image_data_uris(msgs)
    assert uris is not None and len(uris) == 2
    # base64 source -> JPEG data URI (re-encoded from PNG)
    assert uris[0].startswith("data:image/")
    assert ";base64," in uris[0]
    assert base64.b64decode(uris[0].split(",", 1)[1])[:2] == b"\xff\xd8"  # JPEG SOI
    # url source passes through
    assert uris[1] == "https://x/a.jpg"


def test_image_data_uris_none_without_images(atok):
    """No image blocks -> None (caller omits sglang's image_data field)."""
    assert atok.image_data_uris([{"role": "user", "content": "hi"}]) is None
    assert atok.image_data_uris([{"role": "user", "content": [{"type": "text", "text": "x"}]}]) is None


def test_image_base64_list_for_vllm(atok):
    """vLLM's multi_modal_data.image wants raw base64 (no data: prefix), vs
    sglang's data-URI. Both re-encode PNG->JPEG and extract in content order."""
    import io, base64
    from PIL import Image
    pil = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
    buf = io.BytesIO(); pil.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
        {"type": "text", "text": "x"},
        {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
    ]}]
    items = atok.image_base64_list(msgs)
    assert items is not None and len(items) == 2
    # base64 source -> raw JPEG base64 (no data: prefix), valid JPEG when decoded
    assert not items[0].startswith("data:")
    assert base64.b64decode(items[0])[:2] == b"\xff\xd8"
    # url passes through
    assert items[1] == "https://x/a.jpg"
    # contrast: image_data_uris wraps the same base64 in a data: prefix
    uris = atok.image_data_uris(msgs)
    assert uris[0].startswith("data:image/") and uris[0].endswith(items[0])
