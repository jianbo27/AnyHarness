"""Shared helpers used across multiple downstream wire-format modules.

These are the symbols the messages/chat/responses implementations all reach for,
factored here so no protocol file imports another protocol file (which would
re-introduce the cycle the split removes): each protocol module top-level imports
this ``common`` and nothing else from the package.

Kept behaviour-identical to the originals in ``anthropic.py`` (verbatim move).
"""

from __future__ import annotations

import json
from typing import Any, Literal


def _synthesize_stop_reason(has_tool_use: bool, is_length: bool, *, finish: str | None = None) -> str:
    """Synthesize the Anthropic wire stop_reason from internal signals (the
    REVERSE of _map_stop_reason which goes wire→internal).

    Was inlined as a 4-way if/elif/else in messages.py (_build_reply_parts),
    common.py (_build_reply_parts_from_blocks), chat.py
    (chat_response_to_blocks), responses.py (responses_output_to_blocks) —
    with drift: chat accepted "max_tokens" as a length synonym (the others
    only checked "length"); responses checked status instead of finish.
    Unified here so the "what counts as length" predicate is one place.

    * finish="paused" → "pause_turn" (issue #45 GAP 5): a server-side agentic
      loop paused mid-turn. Pass the raw finish_reason when the caller has it;
      the adapter's pause_turn loop (GAP 4) normally consumes pauses, so this
      only surfaces when the loop hits its cap or the caller passes a paused
      finish through.
    * has_tool_use → "tool_use" (highest priority: a tool call is a stop)
    * is_length → "max_tokens" (budget exhausted)
    * else → "end_turn" (normal completion)
    """
    if finish == "paused":
        return "pause_turn"
    if has_tool_use:
        return "tool_use"
    if is_length:
        return "max_tokens"
    return "end_turn"

from aiohttp import web

from anyharness.adapters.wire_model import WireModel, wire_dumps

# sid_from_bearer / tool_call_dict live on this package's __init__; import them
# lazily (used only inside function bodies below) so common.py is importable
# before downstream/__init__ finishes initializing (no load-time cycle).





class ContentBlock(WireModel):
    """Base for all upstream-generated content blocks.

    A :class:`WireModel` (pydantic v2 model + dict-shaped shim) so it serializes
    through :func:`~anyharness.adapters.wire_model.wire_dumps` as its wire dict,
    ``==`` stays structural dict equality (the ``test_round_trip`` contract),
    and ``block.get("type")``/``block["k"]`` subscript access stays the canonical
    dispatch idiom (widened to ``isinstance(b, (dict, WireModel))`` at the call
    sites). Subclasses add typed read properties for the fields their block
    carries; they never replace dict access — the wire still reads
    ``block["type"]``. The wire ``type`` discriminator is readable via
    :attr:`kind` (stable across subclasses); the body fields are kept as
    ``extra="allow"`` extras so a block's full, heterogeneous wire shape (e.g. a
    ``thinking`` block that may carry ``thinking``/``reasoning``/``signature``/
    ``encrypted_content`` in any subset) round-trips byte-identical.

    Construction is via :func:`block_from_dict`, which upgrades a plain dict
    (from ``json.loads``) to the matching subclass, leaving unknown block types
    as plain dict so no information is lost at the type boundary.
    """

    @property
    def kind(self) -> str:
        """The block's wire ``type`` (e.g. ``"text"``). Stable across subclasses."""
        return self.get("type", "")


class TextBlock(ContentBlock):
    """``{"type": "text", "text": ...}``."""

    type: Literal["text"] = "text"

    @property
    def text(self) -> str:
        return self.get("text") or ""


class ToolUseBlock(ContentBlock):
    """``{"type": "tool_use", "id", "name", "input"}``."""

    type: Literal["tool_use"] = "tool_use"

    @property
    def name(self) -> str:
        return self.get("name") or "tool"

    @property
    def input(self) -> dict:
        return self.get("input") or {}

    @property
    def id(self) -> str:
        return self.get("id") or ""


class ThinkingBlock(ContentBlock):
    """A thinking/reasoning block carrying plaintext + encrypted provenance.

    Anthropic's extended thinking returns a ``thinking`` block with:
    - ``thinking``: the plaintext reasoning text
    - ``signature``: cryptographic provenance token (for ``thinking`` type)
    - ``encrypted_content``: opaque encrypted reasoning (for ``redacted_thinking``
      type, sent by some gateways/APIs)

    This subclass normalizes both into a single block so the trajectory tree
    can round-trip the full provenance — not just the plaintext summary. The
    ``summary`` field is the plaintext (for ShareGPT/SFT dump readability);
    ``signature`` and ``encrypted_content`` are the provenance tokens.

    The body keys (``thinking``/``reasoning``/``summary_text``/``signature``/
    ``encrypted_content``) are kept as ``extra="allow"`` extras so whichever
    subset a backend emits survives a byte-identical round-trip; the read
    properties degrade gracefully when a key is absent.
    """

    # `type` is the wire discriminator; reasoning/analysis alias here (the
    # factory maps all three to ThinkingBlock). Declare the common literal.
    type: Literal["thinking", "reasoning", "analysis"] = "thinking"

    @property
    def summary(self) -> str:
        """The plaintext reasoning text (for SFT/ShareGPT readability)."""
        return self.get("thinking") or self.get("reasoning") or self.get("summary_text") or ""

    @property
    def signature(self) -> str | None:
        """Cryptographic provenance token."""
        return self.get("signature")

    @property
    def encrypted_content(self) -> str | None:
        """Opaque encrypted reasoning (round-trips through the tree)."""
        return self.get("encrypted_content")


class RedactedThinkingBlock(ContentBlock):
    """``{"type": "redacted_thinking", "encrypted_content"}`` — opaque provenance
    with no plaintext. Distinct from ``ThinkingBlock`` so consumers can branch
    on whether plaintext is available (``summary`` is empty here)."""

    type: Literal["redacted_thinking"] = "redacted_thinking"

    @property
    def encrypted_content(self) -> str | None:
        return self.get("encrypted_content")


class CodeBlock(ContentBlock):
    """``{"type": "code", "code": ...}`` — code content (folded as text downstream)."""

    type: Literal["code"] = "code"

    @property
    def code(self) -> str:
        return self.get("code") or ""


# ===========================================================================
# Multimodal blocks (image / video / audio / document)
# ===========================================================================
#
# The same medium has different wire shapes across the four backends AnyHarness
# bridges. A single image is:
#   * Anthropic Messages : {"type":"image", "source":{"type":"base64"|"url"|"file",
#                           "media_type", "data"|"url"|"file_id"}}
#   * OpenAI chat        : {"type":"image_url", "image_url":{"url", "detail"?}}
#                           (url may be a "data:image/jpeg;base64,..." data URI)
#   * OpenAI Responses   : {"type":"input_image", "image_url":{"url"}}
#                           or {"type":"input_file", "file_id"|"file_data"}
#   * sglang             : OpenAI chat shape + {"type":"video_url","video_url":{"url"}}
#   * vLLM chat          : OpenAI image_url; native completions use multi_modal_data
#
# MediaBlock normalizes the read side (source_type / media_type / data / url work
# regardless of which platform's shape the block carries) and gives each subclass
# to_anthropic / to_openai_chat / to_openai_responses converters so a block parsed
# from one backend's wire can be re-emitted on another. Dict subclasses with
# __slots__=() — json/== unchanged, wire boundary stays JSON.


class MediaBlock(ContentBlock):
    """Base for multimodal content blocks (image / video / audio / document).

    Provides platform-agnostic read access to the media *source* (base64 / url /
    file / data-URI) and the per-backend ``to_*`` converters. The block keeps its
    original wire shape on disk (a parsed Anthropic block stays an Anthropic
    block; wire_dumps round-trips it verbatim); the converters build a *new* dict
    for a different backend when one is needed.
    """

    # --- platform-agnostic source access -----------------------------------

    @property
    def source(self) -> dict:
        """The nested source/image_url sub-dict (whichever this block carries)."""
        s = self.get("source")
        if isinstance(s, dict):
            return s
        iu = self.get("image_url")
        return iu if isinstance(iu, dict) else {}

    @property
    def source_type(self) -> str:
        """Where the media comes from: ``base64`` | ``url`` | ``file`` | ``data_uri``.

        ``data_uri`` marks an OpenAI ``image_url.url`` that is a
        ``data:<media>;base64,...`` URI (base64 payload masquerading as a URL).
        """
        s = self.source
        t = s.get("type")
        if t in ("base64", "url", "file"):
            return t
        url = s.get("url") or ""
        if isinstance(url, str) and url.startswith("data:") and "base64" in url[: url.find(",")]:
            return "data_uri"
        if url:
            return "url"
        if s.get("file_id") or s.get("file_data") or s.get("data"):
            return "file" if (s.get("file_id") or s.get("file_data")) else "base64"
        return ""

    @property
    def media_type(self) -> str:
        """MIME type (e.g. ``image/jpeg``). Parsed from media_type, the data-URI
        prefix, or empty when the backend doesn't carry it (OpenAI url-only)."""
        s = self.source
        mt = s.get("media_type") or s.get("mime_type")
        if mt:
            return mt
        url = s.get("url") or ""
        if isinstance(url, str) and url.startswith("data:"):
            # data:<media>;base64,...
            semi = url.find(";")
            return url[5:semi] if semi > 5 else ""
        return ""

    @property
    def data(self) -> str:
        """The base64 payload when available (base64 source or data-URI). Empty
        for url/file sources."""
        s = self.source
        if s.get("type") == "base64":
            return s.get("data") or ""
        fd = s.get("file_data")
        if isinstance(fd, str):
            return fd  # OpenAI input_file file_data is base64
        url = s.get("url") or ""
        if isinstance(url, str) and url.startswith("data:") and "base64" in url[: url.find(",") if "," in url else 0]:
            return url[url.find(",") + 1:] if "," in url else ""
        return ""

    @property
    def url(self) -> str:
        """The URL when the source is a URL (or file_id for file sources)."""
        s = self.source
        return s.get("url") or s.get("file_id") or ""

    # --- backend converters (default: identity for the block's native shape) -

    def to_anthropic(self) -> dict:
        """Re-emit as an Anthropic Messages ``image``/``document`` block."""
        raise NotImplementedError

    def to_openai_chat(self) -> dict:
        """Re-emit as an OpenAI chat-completions content block."""
        raise NotImplementedError

    def to_openai_responses(self) -> dict:
        """Re-emit as an OpenAI Responses API input item."""
        raise NotImplementedError


def _data_uri(media_type: str, data: str) -> str:
    """Build a ``data:<media>;base64,<data>`` URI."""
    return f"data:{media_type or 'application/octet-stream'};base64,{data}"


class ImageBlock(MediaBlock):
    """An image. Accepts Anthropic ``image``, OpenAI chat ``image_url``, and
    OpenAI Responses ``input_image`` shapes; reads them uniformly and converts
    to any backend's image shape."""

    type: Literal["image", "image_url", "input_image"] = "image"

    def to_anthropic(self) -> dict:
        st = self.source_type
        if st in ("base64", "data_uri"):
            return {"type": "image", "source": {
                "type": "base64", "media_type": self.media_type, "data": self.data}}
        if st == "url":
            return {"type": "image", "source": {"type": "url", "url": self.url}}
        # file: Anthropic uses file_id under source.type=file
        return {"type": "image", "source": {"type": "file", "file_id": self.url}}

    def to_openai_chat(self) -> dict:
        st = self.source_type
        if st in ("base64", "data_uri"):
            return {"type": "image_url", "image_url": {"url": _data_uri(self.media_type, self.data)}}
        return {"type": "image_url", "image_url": {"url": self.url}}  # url or file_id-as-url

    def to_openai_responses(self) -> dict:
        st = self.source_type
        if st in ("base64", "data_uri"):
            return {"type": "input_image", "image_url": {"url": _data_uri(self.media_type, self.data)}}
        if st == "file":
            return {"type": "input_file", "file_id": self.url}
        return {"type": "input_image", "image_url": {"url": self.url}}


class VideoBlock(MediaBlock):
    """A video. sglang/OpenAI-chat ``video_url`` shape; converts to url-based
    forms on the other backends (Anthropic has no native video block — emits the
    url as an image-shaped url block, the closest analog)."""

    type: Literal["video_url"] = "video_url"

    @property
    def source(self) -> dict:
        # video nests the payload under a "video_url" key, not source/image_url
        vu = self.get("video_url")
        return vu if isinstance(vu, dict) else super().source

    def to_anthropic(self) -> dict:
        return {"type": "image", "source": {"type": "url", "url": self.url}}

    def to_openai_chat(self) -> dict:
        return {"type": "video_url", "video_url": {"url": self.url}}

    def to_openai_responses(self) -> dict:
        return {"type": "input_image", "image_url": {"url": self.url}}


class AudioBlock(MediaBlock):
    """Audio input. OpenAI Responses ``input_audio`` (``input_audio.data`` base64
    + ``input_audio.format``) and bare ``audio`` shapes; converts to base64/url
    on the other backends."""

    type: Literal["input_audio", "audio"] = "input_audio"

    @property
    def source(self) -> dict:
        # input_audio nests the payload under an "input_audio" key, not source/image_url
        ia = self.get("input_audio")
        return ia if isinstance(ia, dict) else super().source

    @property
    def media_type(self) -> str:
        fmt = self.source.get("format")
        if fmt:
            return f"audio/{fmt}"
        return super().media_type

    @property
    def data(self) -> str:
        d = self.source.get("data")
        if isinstance(d, str):
            return d
        return super().data

    def to_anthropic(self) -> dict:
        if self.data:
            return {"type": "image", "source": {
                "type": "base64", "media_type": self.media_type, "data": self.data}}
        return {"type": "image", "source": {"type": "url", "url": self.url}}

    def to_openai_chat(self) -> dict:
        # OpenAI chat has no audio block; carry base64 as a data URI under image_url.
        if self.data:
            return {"type": "image_url", "image_url": {"url": _data_uri(self.media_type, self.data)}}
        return {"type": "image_url", "image_url": {"url": self.url}}

    def to_openai_responses(self) -> dict:
        return {"type": "input_audio", "input_audio": {
            "data": self.data, "format": (self.media_type.split("/", 1)[-1] if self.media_type else "wav")}}


class DocumentBlock(MediaBlock):
    """A document (Anthropic ``document`` block — PDF). Carries a base64/url/file
    source like ImageBlock but with ``type: "document"``. Other backends have no
    document block — converters fall back to the image shape carrying the same
    source (so the bytes survive; the downstream that can't read it omits them)."""

    type: Literal["document", "input_file"] = "document"

    def to_anthropic(self) -> dict:
        st = self.source_type
        if st in ("base64", "data_uri"):
            return {"type": "document", "source": {
                "type": "base64", "media_type": self.media_type, "data": self.data}}
        if st == "url":
            return {"type": "document", "source": {"type": "url", "url": self.url}}
        return {"type": "document", "source": {"type": "file", "file_id": self.url}}

    def to_openai_chat(self) -> dict:
        st = self.source_type
        if st in ("base64", "data_uri"):
            return {"type": "image_url", "image_url": {"url": _data_uri(self.media_type, self.data)}}
        return {"type": "image_url", "image_url": {"url": self.url}}

    def to_openai_responses(self) -> dict:
        if self.source_type == "file":
            return {"type": "input_file", "file_id": self.url}
        if self.data:
            return {"type": "input_file", "file_data": self.data,
                    "file": {"mime_type": self.media_type}}
        return {"type": "input_file", "file_id": self.url}


_BLOCK_TYPES: dict[str, type[ContentBlock]] = {
    "text": TextBlock,
    "tool_use": ToolUseBlock,
    "thinking": ThinkingBlock,
    "reasoning": ThinkingBlock,      # production converter treats reasoning as thinking
    "analysis": ThinkingBlock,       # likewise
    "redacted_thinking": RedactedThinkingBlock,
    "code": CodeBlock,
    # multimodal: each maps from every backend's wire `type` to its subclass.
    "image": ImageBlock,              # Anthropic
    "image_url": ImageBlock,          # OpenAI chat / sglang / vLLM chat
    "input_image": ImageBlock,        # OpenAI Responses
    "video_url": VideoBlock,          # sglang
    "input_audio": AudioBlock,        # OpenAI Responses
    "audio": AudioBlock,
    "input_file": DocumentBlock,      # OpenAI Responses file (treat as document)
    "document": DocumentBlock,        # Anthropic PDF
}


def block_from_dict(d: dict) -> ContentBlock | dict:
    """Upgrade a plain dict (from ``json.loads``) to its typed ``ContentBlock``
    subclass when its ``type`` is known. Unknown block types (image/audio/video,
    server_tool_use, anything new) stay a plain dict — no information lost at the
    type boundary, and ``json.dumps``/``==`` behave identically either way.

    Idempotent: a block already upgraded (a ``ContentBlock`` subclass) returns
    unchanged (its ``type`` is re-looked-up, mapping back to the same subclass).
    """
    if not isinstance(d, (dict, WireModel)):
        return d
    cls = _BLOCK_TYPES.get(d.get("type"))
    if cls is None:
        return d  # unknown type -> pass through unchanged (L5 identity)
    if isinstance(d, cls):
        return d  # already typed -> identity (L2 idempotency; model_validate copies)
    return cls.model_validate(d)


class ToolMessage(WireModel):
    """A ``role:tool`` message whose ``content`` is excluded from ``==``.

    Claude Code reclaims tokens by blanking a large ``tool_result`` (e.g. an
    image) to ``""`` on a later turn and restoring it later still. slime's tree
    matches history by full dict equality (``child.message == msg``), so a blank
    replay would NOT equal the stored real-content node -> spurious fork (one
    extra Sample carrying a near-duplicate conversation).

    This subclass compares equal regardless of ``content`` (role + tool_call_id
    + name still must match), while ``content`` is still read by subscript
    (``.get``) and serialized by :func:`~anyharness.adapters.wire_model.wire_dumps`
    — so the SFT dump keeps the real tool result. Both the stored node and the
    replay go through ``_translate_messages``, so both are ``ToolMessage`` and
    compare equal. (Confirmed: only ~1/4118 real captures blank tool results;
    assistant rewrites are already handled by
    ``_try_merge_assistant_rewrite``.)
    """

    def __eq__(self, other: object) -> bool:
        if isinstance(other, WireModel):
            other = other._as_dict()
        if not isinstance(other, dict):
            return NotImplemented
        return {k: v for k, v in self._as_dict().items() if k != "content"} == {
            k: v for k, v in other.items() if k != "content"
        }

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    # mutable message; unhashable like the dict it replaced.
    __hash__ = None  # type: ignore[assignment]


def _build_reply_parts_from_blocks(
    blocks: list[dict], finish: str
) -> tuple[dict[str, Any], str]:
    """Build a manager_message directly from Anthropic-structured content blocks.

    Messages-mode counterpart to :func:`_build_reply_parts`: instead of parsing
    model-generation text, we read the upstream's canonical content blocks
    (text / thinking / tool_use) and assemble the OpenAI-shape assistant message
    that the trajectory tree stores and the SFT dump emits.

    tool_calls use :func:`tool_call_dict` (id dropped) so a generated assistant
    turn compares equal (dict equality) to its echo replayed as history on the
    next request — same invariant the sglang path relies on for tree matching.
    """
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    signature_parts: list[str] = []   # extended-thinking provenance signatures
    encrypted_parts: list[str] = []  # encrypted reasoning (redacted_thinking)
    manager_tcs: list[dict] = []
    has_tool_use = False
    for b in blocks:
        if not isinstance(b, (dict, WireModel)):
            continue
        bt = b.get("type")
        if bt == "text":
            text_parts.append(b.get("text", ""))
        elif bt in ("thinking", "reasoning", "analysis"):
            # production converter treats reasoning/analysis as thinking too
            reasoning_parts.append(b.get("thinking") or b.get("reasoning") or b.get("analysis") or "")
            sig = b.get("signature")
            if sig:
                signature_parts.append(sig)
            enc = b.get("encrypted_content")
            if enc:
                encrypted_parts.append(enc)
        elif bt == "redacted_thinking":
            # redacted_thinking carries encrypted_content (opaque provenance).
            # If it has encrypted_content, treat as thinking-level; otherwise
            # fall through to JSON-preserve so nothing is silently dropped.
            enc = b.get("encrypted_content")
            if enc:
                encrypted_parts.append(enc)
            else:
                text_parts.append(wire_dumps(b, ensure_ascii=False))
        elif bt in ("tool_use", "server_tool_use"):
            # server_tool_use is Anthropic-executed (no client tool_result round
            # trip), but it's still a tool call the model emitted — count it for
            # stop_reason fidelity (a server-tool turn should not be reported as
            # end_turn) and surface it as a tool_call so the manager_message /
            # trajectory keeps the server-tool call.
            has_tool_use = True
            from anyharness.adapters.downstream import tool_call_dict
            manager_tcs.append(tool_call_dict(b.get("name", "tool"), b.get("input")))
        elif bt in ("web_search_tool_result", "web_fetch_tool_result",
                    "bash_code_execution_tool_result",
                    "text_editor_code_execution_tool_result",
                    "code_execution_tool_result"):
            # Server-tool RESULT block (Anthropic ran the tool mid-turn and inlined
            # it). On the generate path we DO NOT inline it into the assistant's
            # text — that would diverge from the replay path
            # (_translate_messages emits the result as a separate role:tool node
            # the next turn), so the leaf would never match its echo by dict
            # equality -> the tree forks every server-tool turn. The result is
            # preserved as a routing role:tool node when the next replay carries
            # it; here we just skip it on the assistant leaf.
            continue
        elif bt == "code":
            # production converter appends code content as text
            text_parts.append(b.get("code", ""))
        elif bt in ("image", "image_url", "input_image", "input_audio", "audio", "video"):
            # multimodal: emit a reminder the model can't see it (matches production)
            text_parts.append(f"[{bt} omitted]")
        else:
            # redacted_thinking / unknown: preserve as JSON text (production
            # content_part_to_text falls back to json.dumps) so content is never
            # silently dropped. wire_dumps unwraps a WireModel block to its wire
            # dict; a plain dict serializes unchanged.
            text_parts.append(wire_dumps(b, ensure_ascii=False))
    manager_message: dict[str, Any] = {"role": "assistant", "content": "".join(t for t in text_parts if t)}
    if reasoning_parts:
        manager_message["reasoning_content"] = "".join(reasoning_parts)
    if signature_parts:
        # thinking_signature: the extended-thinking provenance token. Joined
        # in block order to match how the trace presents thinking; downstream
        # (ShareGPT export / SFT) carries it as a provenance field.
        manager_message["thinking_signature"] = "".join(signature_parts)
    if encrypted_parts:
        # encrypted reasoning (redacted_thinking): opaque provenance that
        # round-trips through the tree for APIs that require it.
        manager_message["thinking_encrypted_content"] = "".join(encrypted_parts)
    if manager_tcs:
        manager_message["tool_calls"] = manager_tcs
    if has_tool_use:
        stop_reason = _synthesize_stop_reason(True, finish == "length", finish=finish)
    else:
        stop_reason = _synthesize_stop_reason(False, finish == "length", finish=finish)
    return manager_message, stop_reason


async def _sse_stream(request: web.Request, chunks: list[dict]) -> web.StreamResponse:
    """Emit OpenAI-style SSE chunks (data: {json}\\n\\n) + [DONE]."""
    from anyharness.adapters.downstream.sse_renderer import SSEStream
    sse = SSEStream(request)
    await sse.prepare()
    for chunk in chunks:
        await sse.send_data(chunk)
    await sse.send_done()
    return sse.response


def _request_session_id(request: web.Request) -> str:
    """Resolve the session id for an inbound /v1/messages request.

    Deprecated thin shim over :class:`~anyharness.session.SessionIdResolver`
    (the adapter now delegates to ``self._resolver.resolve(request, body)``,
    which also routes on the body's ``metadata.session_id``/``user``). Kept so
    the direct importers (tests + a couple of call sites) keep working; this
    form takes no body, so the body-based sid source is unavailable here —
    prefer ``adapter._session_id(request, body)`` / ``resolver.resolve``.

    Priority: SLIME_SESSION_ID env → Bearer → X-Api-Key → anon-<uuid4> (no
    collision on no-source). See SessionIdResolver for the full chain.
    """
    from anyharness.session import _default_resolver
    return _default_resolver.resolve(request)
