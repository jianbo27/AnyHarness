"""Shared SSE renderer — one owner for StreamResponse setup + event framing.

Three SSE renderers were hand-rolled per wire format (Anthropic Messages,
OpenAI chat, OpenAI Responses), each building its own ``StreamResponse``,
setting headers independently, and framing events by hand. Header drift had
already occurred: ``X-Accel-Buffering: no`` (critical for nginx proxy
buffering — Codex CLI requires unbuffered streaming) was only on the Responses
renderer; ``Connection: keep-alive`` was absent from the chat renderer.

This module owns the shared parts: a ``SSEStream`` that prepares the response
with unified headers and provides ``send_event`` / ``send_data`` for the
per-format event sequence. The three renderers now construct an ``SSEStream``
and call its methods, so header changes are one-edit.
"""

from __future__ import annotations

import json
from typing import Any

from aiohttp import web

# Unified SSE headers. X-Accel-Buffering: no is critical for nginx proxies
# (disables response buffering so the client receives events in real time).
# Was missing from _sse_stream (chat) and _render_stream (messages) — a latent
# proxy-buffering bug that affected Codex CLI under nginx.
_SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class SSEStream:
    """Prepared SSE StreamResponse with unified headers + event framing.

    Usage::

        sse = SSEStream(request)
        await sse.prepare()
        await sse.send_event("message_start", {"type": "message_start", ...})
        await sse.send_data({"choices": [{"delta": {...}}]})
        await sse.send_done()
    """

    def __init__(self, request: web.Request) -> None:
        self._resp = web.StreamResponse(status=200, headers=_SSE_HEADERS)
        self._request = request
        self._seq = 0  # monotonic sequence_number (Responses API needs it)

    async def prepare(self) -> None:
        await self._resp.prepare(self._request)

    @property
    def response(self) -> web.StreamResponse:
        return self._resp

    @property
    def seq(self) -> int:
        """Monotonic sequence counter (for Responses API events)."""
        return self._seq

    async def send_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Frame + write a typed SSE event: ``event: <type>\\ndata: <json>\\n\\n``."""
        body = {"type": event_type, "sequence_number": self._seq, **payload}
        self._seq += 1
        await self._resp.write(
            f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n".encode()
        )

    async def send_event_raw(self, event_type: str, data: dict[str, Any]) -> None:
        """Like send_event but the data dict is sent as-is (no sequence_number
        injection — for Anthropic Messages / chat which don't use seq)."""
        await self._resp.write(
            f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        )

    async def send_data(self, data: dict[str, Any]) -> None:
        """Frame + write a data-only SSE event: ``data: <json>\\n\\n``
        (no ``event:`` line — the OpenAI chat format)."""
        await self._resp.write(
            f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()
        )

    async def send_done(self) -> None:
        """Write the terminal ``data: [DONE]\\n\\n`` (OpenAI chat convention)."""
        await self._resp.write(b"data: [DONE]\n\n")


__all__ = ["SSEStream"]
