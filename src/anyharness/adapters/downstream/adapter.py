"""The AnyHarness adapter subclass — shared downstream hooks + delegation.

``MetaAdapter`` is the concrete :class:`~anyharness.adapters.midstream.BaseAdapter`
subclass: it registers the three inbound routes (``/v1/messages``,
``/v1/chat/completions``, ``/v1/responses``), supplies the shared hooks
(session-id resolution, body preprocessing), and delegates each format's
translate/respond to its :class:`~anyharness.adapters.downstream.DownstreamFormat`
impl in :mod:`anyharness.adapters.downstream.messages` / :mod:`...downstream.chat` / :mod:`...downstream.responses`.

The per-protocol translation and rendering logic lives in those modules (and the
shared helpers in :mod:`anyharness.adapters.downstream.common`); this module holds only
the adapter wiring. Import the protocol functions directly from their modules.
"""

from __future__ import annotations

import logging

from aiohttp import web

from anyharness.adapters.midstream import BaseAdapter, Reply, manager_finish_reason
from anyharness.adapters.downstream.messages import (
    _build_reply_parts,
    _count_tokens,
    _fold_mid_list_system_into_user,
    _render_response,
    _render_stream,
    _strip_cache_control_scope,
    _tools_to_chat_tools,
    _translate_messages,
)
from anyharness.adapters.downstream.common import _request_session_id
from anyharness.adapters.downstream.chat import _respond_chat, _translate_chat
from anyharness.adapters.downstream.responses import _respond_responses, _translate_responses

logger = logging.getLogger(__name__)


class MetaAdapter(BaseAdapter):
    """Anthropic Messages-compatible HTTP adapter: wire translation and reply
    framing only; the turn machinery is inherited from BaseAdapter."""

    logger = logger
    log_prefix = "meta_adapter"
    max_token_keys = ("max_tokens",)
    stop_keys = ("stop_sequences",)

    def _register_routes(self, app: web.Application) -> None:
        app.router.add_post("/v1/messages", self._run_turn)
        app.router.add_post("/v1/messages/count_tokens", _count_tokens)
        # OpenAI chat-completions downstream: lets harnesses that speak
        # chat-completions (OpenAI Agents SDK, smolagents, ...) connect.
        app.router.add_post("/v1/chat/completions", self._run_chat_turn)
        # OpenAI Responses API downstream: lets harnesses that speak the
        # Responses API (Codex CLI, OpenAI Agents SDK default mode) connect.
        app.router.add_post("/v1/responses", self._run_responses_turn)

    def _session_id(self, request: web.Request, body: dict) -> str:
        # Delegate to the cohesive SessionIdResolver (env > body.metadata >
        # Bearer > x-api-key > anon-uuid). body now actually routes (sid_from_body
        # was dead before the registry; wired in here).
        return self._resolver.resolve(request, body)

    def _preprocess_body(self, body: dict) -> None:
        _fold_mid_list_system_into_user(body)
        # Claude Code >=2.1.197 emits cache_control objects carrying a nested
        # "scope" field. Bedrock gateways reject it (400 "Extra inputs are not
        # permitted"). Strip the sub-field but keep cache_control itself, so
        # prompt caching still works. Walks system + message content blocks.
        _strip_cache_control_scope(body)
        # Claude Code >=2.1.197 sends a top-level context_management field
        # (clear_thinking_20251015 edits). Bedrock gateways reject unknown
        # fields with 400 "Extra inputs are not permitted". CC does not require
        # it for correctness; strip it so the upstream accepts the request.
        body.pop("context_management", None)

    def _translate(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        translated = _translate_messages(body.get("messages") or [], body.get("system"))
        tools_schema = _tools_to_chat_tools(body.get("tools"))
        return translated, tools_schema

    def _build_reply(self, parsed, raw_finish, translated, tools_schema) -> Reply:
        blocks, stop_reason, manager_message = _build_reply_parts(parsed, raw_finish)
        return Reply(
            manager_message=manager_message,
            finish_reason=manager_finish_reason(parsed.tool_uses, raw_finish),
            wire=(blocks, stop_reason),
        )

    async def _respond(self, request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
        blocks, stop_reason = reply.wire
        if stream:
            return await _render_stream(request, blocks, stop_reason, in_tok, out_tok)
        return web.json_response(_render_response(body, blocks, stop_reason, in_tok, out_tok))

    # -- chat-completions downstream (OpenAI wire format) --------------------

    async def _run_chat_turn(self, request: web.Request) -> web.StreamResponse:
        """Handle /v1/chat/completions: the OpenAI chat-completions wire format.

        Delegates to the chat DownstreamFormat impl so translate + respond use
        the OpenAI shape (the tree's hub format) directly.
        """
        return await self._run_turn(request, downstream=self.chat_downstream)

    def _translate_chat(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        """Delegate to the chat protocol module."""
        return _translate_chat(body)

    async def _respond_chat(self, request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
        """Delegate to the chat protocol module."""
        return await _respond_chat(request, body, reply, in_tok, out_tok, stream)

    # -- responses downstream (OpenAI Responses API wire format) ------------

    async def _run_responses_turn(self, request: web.Request) -> web.StreamResponse:
        """Handle /v1/responses: the OpenAI Responses API format (Codex CLI, Agents SDK)."""
        return await self._run_turn(request, downstream=self.responses_downstream)

    def _translate_responses(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        """Delegate to the responses protocol module."""
        return _translate_responses(body)

    async def _respond_responses(self, request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
        """Delegate to the responses protocol module."""
        return await _respond_responses(request, body, reply, in_tok, out_tok, stream)
