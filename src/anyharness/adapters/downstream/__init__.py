"""Downstream wire-format helpers: inbound translation/rendering primitives + route hooks.

Split out of the former ``adapters/common.py`` monolith. The per-protocol impls
(MessagesDownstream/ChatDownstream/ResponsesDownstream) live in the protocol modules
(``messages.py``/``chat.py``/``responses.py``); this package holds the shared base
(``_DelegatingDownstream``), the ``DownstreamFormat`` contract, and the wire-shape
helpers (``flatten_content``/``tool_call_dict``/``sid_from_bearer``/``sid_from_body``)
plus the inbound route handler ``_health``.

``BaseAdapter``/``Reply`` are referenced only in annotations (string under
``from __future__ import annotations``), so they are imported under TYPE_CHECKING
only — downstream has no runtime import of midstream.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from aiohttp import web

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter, Reply

@runtime_checkable
class DownstreamFormat(Protocol):
    """A downstream (inbound) wire format behind the shared _run_turn pipeline.

    The mirror of :class:`SamplingUpstream` on the inbound side: each format
    (Anthropic messages / OpenAI chat-completions / OpenAI Responses) owns its
    ``translate`` (wire body -> hub-format messages + tools) and ``respond``
    (hub reply -> wire response) logic. ``_run_turn`` calls these two methods and
    never branches on a format string. Adding a downstream format = add a class
    + route wiring, no edit to the shared pipeline body.
    """

    def translate(self, body: dict) -> tuple[list[dict], list[dict] | None]: ...

    async def respond(
        self, request: "web.Request", body: dict, reply: "Reply",
        in_tok: int, out_tok: int, stream: bool,
    ) -> "web.StreamResponse": ...

class _DelegatingDownstream:
    """Base for the downstream impls: holds the adapter and delegates to its
    existing translate/respond hooks (the messages format keeps them on the
    adapter subclass; chat/responses carry their own). Mirrors
    :class:`_DelegatingUpstream`."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter

def flatten_content(c: Any) -> str:
    """Flatten a wire content value into a chat-template string.

    Handles both Anthropic and OpenAI block shapes. A non-list value (str /
    dict / other) is returned via str() unchanged.
    """
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return str(c)
    parts: list[str] = []
    for b in c:
        if isinstance(b, str):
            parts.append(b)
            continue
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type")
        if t in {"text", "input_text", "output_text"}:
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            parts.append(flatten_content(b.get("content")))
        elif t in {"image", "image_url", "input_image"}:
            parts.append("[image omitted]")
        elif "content" in b:
            parts.append(flatten_content(b.get("content")))
        elif "text" in b:
            parts.append(str(b.get("text") or ""))
    # join with "\n\n" to match the production converter's content_part_to_text
    # (export_covered_claude_events_to_glm52_sft.py) so dumped multi-block system
    # prompts tokenize identically to production SFT data.
    return "\n\n".join(p for p in parts if p)

def tool_call_dict(name: str, arguments: dict | None) -> dict:
    """Canonical OpenAI-shape tool call stored on manager_message.

    Returns a :class:`~anyharness.adapters.downstream.tools.ToolCall` (a
    :class:`~anyharness.adapters.wire_model.WireModel` — ``==``/``wire_dumps``/
    ``.get()`` are unchanged). arguments stays a dict (not a JSON string): the
    chat template needs a mapping, and the trajectory manager matches history by
    dict equality, so a sampled leaf and its replayed echo compare equal
    regardless of key order. The wire-only tool-call id is dropped for the same
    reason.
    """
    from anyharness.adapters.downstream.tools import ToolCall
    return ToolCall.model_validate(
        {"type": "function", "function": {"name": name, "arguments": arguments or {}}}
    )

def sid_from_bearer(request: web.Request) -> str | None:
    """sid from the Authorization: Bearer <sid> header, or None if absent."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


def sid_from_body(body: dict | None) -> str | None:
    """sid from the OpenAI-shape body (metadata.session_id / user), or None."""
    if not body:
        return None
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return str(metadata["session_id"])
    if body.get("user"):
        return str(body["user"])
    return None

async def _health(request: web.Request) -> web.Response:
    """Handler for /healthz and /v1/models readiness probes."""
    return web.json_response({"ok": True})


# Concrete DownstreamFormat impls (imported AFTER _DelegatingDownstream is defined
# above so impls.py's `from anyharness.adapters.downstream import _DelegatingDownstream`
# resolves without a partially-initialized-package cycle).
from anyharness.adapters.downstream.impls import (  # noqa: E402
    MessagesDownstream,
    ChatDownstream,
    ResponsesDownstream,
)
from anyharness.adapters.downstream.tools import (  # noqa: E402
    ToolDef,
    ToolCall,
    ToolArg,
    ToolCallParam,
    ToolResult,
    tool_def_from_dict,
    tool_call_from_dict,
)
