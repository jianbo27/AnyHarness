"""Session-id resolution + per-sid state, as two cohesive objects.

The session-id and its per-sid handler state were scattered: resolution split
across ``downstream/common.py:_request_session_id`` (env → Bearer → x-api-key
→ anon-uuid), two free functions (``sid_from_bearer`` / ``sid_from_body`` —
the latter dead in production), and ``MetaAdapter._session_id`` (which took a
``body`` it ignored). The per-sid state lived as 8+ dicts/sets directly on
``BaseAdapter`` (``store`` / ``inflight`` / ``closed`` / ``_sid_tools`` /
``_sid_turn_count`` / ``_mint_sessions`` / ``_tinker_sessions`` + their locks),
created/dropped/checked across ~10 sites.

This module owns the two concerns:

* :class:`SessionIdResolver` — one ``resolve(request, body)`` method, one
  priority chain. Wires ``sid_from_body`` in (it was dead), so a body carrying
  ``metadata.session_id`` / ``user`` now routes correctly. Falls back to
  ``anon-<uuid4>`` per request when no source is present (no collision).
* :class:`SessionRegistry` — all per-sid state: register / get / release /
  iterate. Replaces the 8 scattered dicts; ``release(sid)`` drops EVERY per-sid
  slice (incl. the turn-count, which close() previously leaked).

``BaseAdapter`` holds one of each; the old fields are delegated live-dict
properties so tests + external reads keep working; mint/tinker already only
call ``adapter._mint_session_state(sid)`` / ``_tinker_session_state(sid)``
(which delegate to the registry), so they're untouched.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiohttp import web

    from anyharness.adapters.upstream.samplingupstream.core import Session


class SessionIdResolver:
    """One owner for sid resolution. Priority (first wins):

    1. ``SLIME_SESSION_ID`` env — single-sid CLI convenience (the harness
       exports it so every request in a run carries the same sid).
    2. body ``metadata.session_id`` / ``user`` — OpenAI-shape
       (:func:`~anyharness.adapters.downstream.sid_from_body`; was dead in
       production, wired in here).
    3. ``Authorization: Bearer <sid>`` —
       :func:`~anyharness.adapters.downstream.sid_from_bearer` (legacy, sid
       == token).
    4. ``X-Api-Key`` header (legacy, sid == token).
    5. ``anon-<uuid4>`` — fresh per request when no source is present, so
       unidentified concurrent requests don't collide on one tree.
    """

    def resolve(self, request: "web.Request", body: dict | None = None) -> str:
        sid = os.environ.get("SLIME_SESSION_ID")
        if sid:
            return sid
        # Lazy import: sid_from_bearer/sid_from_body live on the downstream
        # package __init__; importing them at module load would cycle.
        from anyharness.adapters.downstream import sid_from_body, sid_from_bearer
        sid = sid_from_body(body) if body is not None else None
        if sid:
            return sid
        sid = sid_from_bearer(request) or (request.headers.get("X-Api-Key") or "").strip()
        if sid:
            return sid
        return f"anon-{uuid.uuid4().hex}"


# Module-level default resolver so the legacy `_request_session_id(request)`
# free function (still imported by tests + a few call sites) can delegate.
_default_resolver = SessionIdResolver()


class SessionRegistry:
    """One owner for per-sid state: register / get / release / iterate.

    Replaces ``BaseAdapter.store`` / ``inflight`` / ``closed`` / ``_sid_tools`` /
    ``_sid_turn_count`` / ``_mint_sessions`` / ``_tinker_sessions`` (+ their
    per-sid locks). The adapter-level config (mint/tinker ``model_id`` /
    ``base_model`` / JWT / their locks) is NOT per-sid and stays on the adapter;
    this registry owns only the per-sid slices.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, "Session"] = {}
        self._inflight: dict[str, set[asyncio.Task]] = {}
        self._closed: set[str] = set()
        self._tools: dict[str, list[dict] | None] = {}
        self._turn_count: dict[str, int] = {}
        self._mint: dict[str, dict[str, Any]] = {}
        self._mint_locks: dict[str, asyncio.Lock] = {}
        self._tinker: dict[str, dict[str, Any]] = {}
        self._tinker_locks: dict[str, asyncio.Lock] = {}

    # -- Session (sampling defaults + context budget) -----------------------

    def session(self, sid: str) -> "Session":
        """Get-or-create the per-sid Session (lazy create like setdefault)."""
        from anyharness.adapters.upstream.samplingupstream.core import Session
        return self._sessions.setdefault(sid, Session())

    def get_session(self, sid: str) -> "Session | None":
        return self._sessions.get(sid)

    def register_session(self, sid: str, session: "Session") -> None:
        """Explicit register (open_session); raises if sid already present."""
        if sid in self._sessions:
            raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
        self._sessions[sid] = session

    def has(self, sid: str) -> bool:
        return sid in self._sessions

    def is_closed(self, sid: str) -> bool:
        return sid in self._closed

    def mark_closed(self, sid: str) -> None:
        self._closed.add(sid)

    # -- inflight tasks ------------------------------------------------------

    def inflight(self, sid: str) -> set:
        """Get-or-create the per-sid in-flight task set."""
        return self._inflight.setdefault(sid, set())

    def pop_inflight(self, sid: str) -> set:
        """Pop + return the per-sid in-flight set (for shutdown drain)."""
        return self._inflight.pop(sid, set())

    # -- tools schema (first-wins per sid) ----------------------------------

    def tools(self, sid: str) -> list[dict] | None:
        return self._tools.get(sid)

    def capture_tools(self, sid: str, tools_schema: list[dict] | None) -> None:
        """First-wins: set the tools schema the model saw this session."""
        if sid not in self._tools:
            self._tools[sid] = tools_schema

    # -- turn count (per-sid cap) -------------------------------------------

    def turn_count(self, sid: str) -> int:
        return self._turn_count.get(sid, 0)

    def inc_turn_count(self, sid: str) -> int:
        prior = self._turn_count.get(sid, 0)
        self._turn_count[sid] = prior + 1
        return self._turn_count[sid]

    # -- mint/tinker per-sid upstream-protocol state ------------------------

    def mint_state(self, sid: str | None) -> tuple[dict, asyncio.Lock]:
        """Per-sid mint state (sampling_session_id + seq_id) + its lock."""
        return self._per_sid_state(self._mint, self._mint_locks, sid)

    def tinker_state(self, sid: str | None) -> tuple[dict, asyncio.Lock]:
        """Per-sid tinker state (sampling_session_id + seq_id) + its lock."""
        return self._per_sid_state(self._tinker, self._tinker_locks, sid)

    @staticmethod
    def _per_sid_state(
        sessions: dict[str, dict[str, Any]],
        locks: dict[str, asyncio.Lock],
        sid: str | None,
    ) -> tuple[dict, asyncio.Lock]:
        sid = sid or f"anon-{uuid.uuid4().hex}"
        if sid in sessions:
            return sessions[sid], locks[sid]
        sessions[sid] = {}
        locks[sid] = asyncio.Lock()
        return sessions[sid], locks[sid]

    # -- release (close) ----------------------------------------------------

    def release(self, sid: str) -> None:
        """Drop ALL per-sid state for ``sid``: session + inflight + closed
        (discard, not pop — closed is a set) + tools + turn count + mint/tinker
        slices. A reopened sid starts fresh (no stale upstream sampling session,
        no leaked turn-count tripping the cap)."""
        self._sessions.pop(sid, None)
        self._inflight.pop(sid, None)
        self._closed.discard(sid)
        self._tools.pop(sid, None)
        self._turn_count.pop(sid, None)
        self._mint.pop(sid, None); self._mint_locks.pop(sid, None)
        self._tinker.pop(sid, None); self._tinker_locks.pop(sid, None)


__all__ = ["SessionIdResolver", "SessionRegistry"]
