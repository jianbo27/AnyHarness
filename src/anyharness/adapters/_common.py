"""Shared helpers used across multiple downstream wire-format modules.

These are the symbols the messages/chat/responses implementations all reach for,
factored here so no protocol file imports another protocol file (which would
re-introduce the cycle the split removes): each protocol module may top-level
import this ``_common`` and :mod:`anyharness.adapters.common`, and nothing else.

Kept behaviour-identical to the originals in ``anthropic.py`` (verbatim move).
"""

from __future__ import annotations

import json
import os
from typing import Any

from aiohttp import web

from anyharness.adapters.downstream import sid_from_bearer, tool_call_dict


class ContentBlock(dict):
    """Base for all upstream-generated content blocks.

    A ``dict`` subclass with ``__slots__ = ()`` so it round-trips through
    ``json.dumps`` unchanged (the wire boundary is JSON — see
    ``_render_stream``/``_parse_messages_json``), ``==`` stays plain dict
    equality (the ``test_round_trip`` contract), and zero memory overhead.
    Subclasses add typed read properties for the fields their block carries;
    they never replace dict access — the wire still reads ``block["type"]``.

    Construction is via :func:`block_from_dict`, which upgrades a plain dict
    (from ``json.loads``) to the matching subclass, leaving unknown block types
    as plain dict so no information is lost at the type boundary.
    """

    __slots__ = ()

    @property
    def kind(self) -> str:
        """The block's wire ``type`` (e.g. ``"text"``). Stable across subclasses."""
        return self.get("type", "")


class TextBlock(ContentBlock):
    """``{"type": "text", "text": ...}``."""

    __slots__ = ()

    @property
    def text(self) -> str:
        return self.get("text") or ""


class ToolUseBlock(ContentBlock):
    """``{"type": "tool_use", "id", "name", "input"}``."""

    __slots__ = ()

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
    """

    __slots__ = ()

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

    __slots__ = ()

    @property
    def encrypted_content(self) -> str | None:
        return self.get("encrypted_content")


class CodeBlock(ContentBlock):
    """``{"type": "code", "code": ...}`` — code content (folded as text downstream)."""

    __slots__ = ()

    @property
    def code(self) -> str:
        return self.get("code") or ""


_BLOCK_TYPES: dict[str, type[ContentBlock]] = {
    "text": TextBlock,
    "tool_use": ToolUseBlock,
    "thinking": ThinkingBlock,
    "reasoning": ThinkingBlock,      # production converter treats reasoning as thinking
    "analysis": ThinkingBlock,       # likewise
    "redacted_thinking": RedactedThinkingBlock,
    "code": CodeBlock,
}


def block_from_dict(d: dict) -> ContentBlock | dict:
    """Upgrade a plain dict (from ``json.loads``) to its typed ``ContentBlock``
    subclass when its ``type`` is known. Unknown block types (image/audio/video,
    server_tool_use, anything new) stay a plain dict — no information lost at the
    type boundary, and ``json.dumps``/``==`` behave identically either way.

    Idempotent: a block already upgraded (a ``ContentBlock`` subclass) returns
    unchanged (its ``type`` is re-looked-up, mapping back to the same subclass).
    """
    if not isinstance(d, dict):
        return d
    cls = _BLOCK_TYPES.get(d.get("type"))  # type: ignore[arg-type]
    if cls is None:
        return d
    if type(d) is cls:
        return d
    return cls(d)


class ToolMessage(dict):
    """A ``role:tool`` message whose ``content`` is excluded from ``==``.

    Claude Code reclaims tokens by blanking a large ``tool_result`` (e.g. an
    image) to ``""`` on a later turn and restoring it later still. slime's tree
    matches history by full dict equality (``child.message == msg``), so a blank
    replay would NOT equal the stored real-content node -> spurious fork (one
    extra Sample carrying a near-duplicate conversation).

    This subclass compares equal regardless of ``content`` (role + tool_call_id
    + name still must match), while ``content`` is still read by subscript and
    ``json.dumps`` — so the SFT dump keeps the real tool result. Both the stored
    node and the replay go through ``_translate_messages``, so both are
    ``ToolMessage`` and compare equal. (Confirmed: only ~1/4118 real captures
    blank tool results; assistant rewrites are already handled by
    ``_try_merge_assistant_rewrite``.)
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dict):
            return NotImplemented
        return {k: v for k, v in self.items() if k != "content"} == {
            k: v for k, v in other.items() if k != "content"
        }

    __hash__ = None  # mutable; unhashable like dict is fine (dict already is)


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
        if not isinstance(b, dict):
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
                import json as _json
                text_parts.append(_json.dumps(b, ensure_ascii=False))
        elif bt == "tool_use":
            has_tool_use = True
            manager_tcs.append(tool_call_dict(b.get("name", "tool"), b.get("input")))
        elif bt == "code":
            # production converter appends code content as text
            text_parts.append(b.get("code", ""))
        elif bt in ("image", "image_url", "input_image", "input_audio", "audio", "video"):
            # multimodal: emit a reminder the model can't see it (matches production)
            text_parts.append(f"[{bt} omitted]")
        else:
            # redacted_thinking / server_tool_use / unknown: preserve as JSON text
            # (production content_part_to_text falls back to json.dumps) so content
            # is never silently dropped.
            import json as _json
            text_parts.append(_json.dumps(b, ensure_ascii=False))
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
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    return manager_message, stop_reason


async def _sse_stream(request: web.Request, chunks: list[dict]) -> web.StreamResponse:
    """Emit OpenAI-style SSE chunks (data: {json}\\n\\n) + [DONE]."""
    resp = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream", "Cache-Control": "no-cache",
    })
    await resp.prepare(request)
    for chunk in chunks:
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    return resp


def _request_session_id(request: web.Request) -> str:
    """Resolve the session id for an inbound /v1/messages request.

    The sid routes the request to its trajectory tree; it is NOT the upstream
    API key (forwarding the sid upstream would 401). When the harness exports
    SLIME_SESSION_ID, every request in the run carries it as a header so the
    adapter can route without overloading the auth credential. Otherwise we
    fall back to the Bearer / X-Api-Key (legacy, sid == token).
    """
    sid = os.environ.get("SLIME_SESSION_ID")
    if sid:
        return sid
    return sid_from_bearer(request) or (request.headers.get("X-Api-Key") or "").strip() or "default"
