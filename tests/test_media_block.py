"""Self-checks for the MediaBlock hierarchy: cross-backend source reading + converters.

The same medium has a different wire shape on each backend AnyHarness bridges
(Anthropic ``image.source``, OpenAI chat ``image_url``, OpenAI Responses
``input_image``/``input_file``, sglang ``video_url``). These lock that a block
parsed from any one of them reads uniformly (source_type/media_type/data/url)
and re-emits correctly on the others.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.downstream.common import (  # noqa: E402
    AudioBlock,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    MediaBlock,
    VideoBlock,
    block_from_dict,
)
from anyharness.adapters.wire_model import WireModel, wire_dumps  # noqa: E402

ANTHROPIC_B64 = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
ANTHROPIC_URL = {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}}
ANTHROPIC_FILE = {"type": "image", "source": {"type": "file", "file_id": "file_123"}}
OPENAI_DATA_URI = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBBB"}}
OPENAI_URL = {"type": "image_url", "image_url": {"url": "https://x/b.jpg"}}
RESPONSES_IMG = {"type": "input_image", "image_url": {"url": "https://x/c.jpg"}}
SGLANG_VIDEO = {"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}
RESPONSES_AUDIO = {"type": "input_audio", "input_audio": {"data": "CCCC", "format": "wav"}}
ANTHROPIC_DOC = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "DDDD"}}


def test_subclass_hierarchy():
    """Every media block is a MediaBlock, which is a ContentBlock, which is a
    WireModel (the dict-subclass hierarchy became a WireModel hierarchy when the
    wire types moved to pydantic v2)."""
    for raw in (ANTHROPIC_B64, OPENAI_DATA_URI, SGLANG_VIDEO, RESPONSES_AUDIO, ANTHROPIC_DOC):
        b = block_from_dict(raw)
        assert isinstance(b, MediaBlock)
        assert isinstance(b, ContentBlock)
        assert isinstance(b, WireModel)


def test_wire_type_maps_to_right_subclass():
    assert isinstance(block_from_dict(ANTHROPIC_B64), ImageBlock)
    assert isinstance(block_from_dict(OPENAI_DATA_URI), ImageBlock)
    assert isinstance(block_from_dict(RESPONSES_IMG), ImageBlock)
    assert isinstance(block_from_dict(SGLANG_VIDEO), VideoBlock)
    assert isinstance(block_from_dict(RESPONSES_AUDIO), AudioBlock)
    assert isinstance(block_from_dict(ANTHROPIC_DOC), DocumentBlock)


def test_source_type_across_backends():
    assert block_from_dict(ANTHROPIC_B64).source_type == "base64"
    assert block_from_dict(ANTHROPIC_URL).source_type == "url"
    assert block_from_dict(ANTHROPIC_FILE).source_type == "file"
    assert block_from_dict(OPENAI_DATA_URI).source_type == "data_uri"
    assert block_from_dict(OPENAI_URL).source_type == "url"
    assert block_from_dict(SGLANG_VIDEO).source_type == "url"


def test_media_type_parsed_from_both_shapes():
    # explicit media_type (Anthropic) and data-URI prefix (OpenAI)
    assert block_from_dict(ANTHROPIC_B64).media_type == "image/png"
    assert block_from_dict(OPENAI_DATA_URI).media_type == "image/jpeg"
    assert block_from_dict(RESPONSES_AUDIO).media_type == "audio/wav"
    assert block_from_dict(ANTHROPIC_DOC).media_type == "application/pdf"
    # url-only blocks carry no media type
    assert block_from_dict(OPENAI_URL).media_type == ""


def test_data_and_url_extraction():
    assert block_from_dict(ANTHROPIC_B64).data == "AAAA"
    assert block_from_dict(OPENAI_DATA_URI).data == "BBBB"  # extracted from the data URI
    assert block_from_dict(RESPONSES_AUDIO).data == "CCCC"
    assert block_from_dict(ANTHROPIC_URL).url == "https://x/a.jpg"
    assert block_from_dict(OPENAI_URL).url == "https://x/b.jpg"
    assert block_from_dict(SGLANG_VIDEO).url == "https://x/v.mp4"
    assert block_from_dict(ANTHROPIC_FILE).url == "file_123"  # file_id surfaces as url
    # url sources carry no inline base64
    assert block_from_dict(ANTHROPIC_URL).data == ""


def test_image_anthropic_to_openai_round_trip():
    """base64 image: Anthropic -> OpenAI chat (data URI) -> back to Anthropic."""
    a = block_from_dict(ANTHROPIC_B64)
    chat = a.to_openai_chat()
    assert chat == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    # re-parse the OpenAI shape and convert back
    back = block_from_dict(chat).to_anthropic()
    assert back == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


def test_image_openai_to_anthropic_and_responses():
    o = block_from_dict(OPENAI_DATA_URI)
    assert o.to_anthropic() == {
        "type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "BBBB"}}
    assert o.to_openai_responses() == {
        "type": "input_image", "image_url": {"url": "data:image/jpeg;base64,BBBB"}}


def test_image_url_passthrough_all_backends():
    u = block_from_dict(ANTHROPIC_URL)
    assert u.to_openai_chat() == {"type": "image_url", "image_url": {"url": "https://x/a.jpg"}}
    assert u.to_openai_responses() == {"type": "input_image", "image_url": {"url": "https://x/a.jpg"}}
    assert u.to_anthropic() == {"type": "image", "source": {"type": "url", "url": "https://x/a.jpg"}}


def test_image_file_source():
    f = block_from_dict(ANTHROPIC_FILE)
    assert f.to_anthropic() == {"type": "image", "source": {"type": "file", "file_id": "file_123"}}
    assert f.to_openai_responses() == {"type": "input_file", "file_id": "file_123"}


def test_video_converters():
    v = block_from_dict(SGLANG_VIDEO)
    assert v.to_openai_chat() == {"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}
    # Anthropic has no video block -> closest analog is a url image block
    assert v.to_anthropic() == {"type": "image", "source": {"type": "url", "url": "https://x/v.mp4"}}
    assert v.to_openai_responses() == {"type": "input_image", "image_url": {"url": "https://x/v.mp4"}}


def test_audio_converters():
    a = block_from_dict(RESPONSES_AUDIO)
    assert a.to_openai_responses() == {"type": "input_audio", "input_audio": {"data": "CCCC", "format": "wav"}}
    # no audio block on the other backends -> base64 carried as data URI / source
    assert a.to_openai_chat() == {"type": "image_url", "image_url": {"url": "data:audio/wav;base64,CCCC"}}
    assert a.to_anthropic() == {
        "type": "image", "source": {"type": "base64", "media_type": "audio/wav", "data": "CCCC"}}


def test_document_converters():
    d = block_from_dict(ANTHROPIC_DOC)
    assert d.to_anthropic() == {
        "type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "DDDD"}}
    resp = d.to_openai_responses()
    assert resp["type"] == "input_file"
    assert resp["file_data"] == "DDDD"


def test_media_blocks_round_trip_through_json_unchanged():
    """The wire boundary is JSON: a parsed block serializes back byte-identically
    (the WireModel carries exactly the wire dict's keys, no fields added or
    dropped). wire_dumps is the serialization path — a BaseModel is not a dict,
    so bare json.dumps(block) raises."""
    for raw in (ANTHROPIC_B64, ANTHROPIC_URL, OPENAI_DATA_URI, RESPONSES_IMG,
                SGLANG_VIDEO, RESPONSES_AUDIO, ANTHROPIC_DOC):
        b = block_from_dict(raw)
        assert json.loads(wire_dumps(b)) == raw
        assert b == raw  # dict equality preserved (tree history-matching contract)


def test_factory_idempotent_on_media_blocks():
    """Upgrading an already-upgraded media block returns it unchanged (identity)."""
    for raw in (ANTHROPIC_B64, SGLANG_VIDEO, RESPONSES_AUDIO, ANTHROPIC_DOC):
        once = block_from_dict(raw)
        assert block_from_dict(once) is once
