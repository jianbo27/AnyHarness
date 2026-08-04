"""Self-checks for MultimodalProcessor: the image half split out of AdapterTokenizer.

Locks that the split class works standalone (the JPEG re-encode is written once
here, not duplicated) and that AdapterTokenizer's delegates produce byte-identical
results to the direct processor.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _png_b64(size=(64, 64), color=(255, 0, 0, 255)):
    from PIL import Image
    pil = Image.new("RGBA", size, color)
    buf = io.BytesIO(); pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def tok():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


@pytest.fixture
def mm(tok):
    from anyharness.adapters.midstream import AdapterTokenizer
    return AdapterTokenizer(tok)._mm


def test_expected_tokens_matches_adapter_delegate(tok, mm):
    """MultimodalProcessor.expected_tokens == AdapterTokenizer._expected_image_tokens
    (the delegate path is a no-op passthrough)."""
    from anyharness.adapters.midstream import AdapterTokenizer
    atok = AdapterTokenizer(tok)
    data = base64.b64decode(_png_b64())
    assert mm.expected_tokens(data) == atok._expected_image_tokens(data) == 64


def test_image_config_qwen_vl_defaults(mm):
    assert mm.image_config == (16, 2, 65536, 16777216)


def test_append_media_chunk_jpeg_reencode(mm):
    """A PNG base64 source -> ImageChunk with JPEG bytes + expected_tokens."""
    from anyharness.adapters.downstream.common import ImageBlock
    from anyharness.adapters.upstream import ImageChunk
    png = _png_b64()
    mb = ImageBlock({"type": "image",
                     "source": {"type": "base64", "media_type": "image/png", "data": png}})
    chunks: list = []
    mm.append_media_chunk(chunks, mb)
    assert len(chunks) == 1
    c = chunks[0]
    assert isinstance(c, ImageChunk)
    assert c["format"] == "jpeg"  # re-encoded from PNG
    assert c["expected_tokens"] == 64
    assert base64.b64decode(c["data"])[:2] == b"\xff\xd8"  # JPEG SOI


def test_append_media_chunk_url_pointer(mm):
    from anyharness.adapters.downstream.common import ImageBlock
    from anyharness.adapters.upstream import ImageAssetPointerChunk
    mb = ImageBlock({"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}})
    chunks: list = []
    mm.append_media_chunk(chunks, mb)
    assert isinstance(chunks[0], ImageAssetPointerChunk)
    assert chunks[0]["location"] == "https://x/a.jpg"


def test_image_items_data_uri_vs_raw(mm):
    """sglang wants data: URIs; vLLM wants raw base64 — same JPEG, different wrap."""
    msgs = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": _png_b64()}},
    ]}]
    uris = mm.image_items(msgs, data_uri=True)
    raw = mm.image_items(msgs, data_uri=False)
    assert uris and raw
    assert uris[0].startswith("data:image/") and uris[0].endswith(raw[0])
    assert not raw[0].startswith("data:")
    assert base64.b64decode(raw[0])[:2] == b"\xff\xd8"  # JPEG SOI


def test_image_items_url_passthrough_and_none(mm):
    msgs = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}},
    ]}]
    assert mm.image_items(msgs, data_uri=True) == ["https://x/a.jpg"]
    assert mm.image_items(msgs, data_uri=False) == ["https://x/a.jpg"]
    # no image blocks -> None (caller omits the field)
    assert mm.image_items([{"role": "user", "content": "hi"}], data_uri=True) is None


def test_to_jpeg_flattens_rgba_and_returns_none_on_garbage():
    # PIL (pillow) is an optional extra — midstream/multimodal._to_jpeg imports
    # it at runtime for the VL image re-encode. Skip cleanly when the extra
    # isn't installed rather than erroring, matching the transformers guards.
    pytest.importorskip("PIL")
    from anyharness.adapters.midstream.multimodal import _to_jpeg
    assert _to_jpeg(b"not an image") is None
    png = base64.b64decode(_png_b64())
    jpeg = _to_jpeg(png)
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"
