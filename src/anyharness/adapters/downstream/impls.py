"""The concrete DownstreamFormat implementations.

Each is a thin delegator to the adapter's per-protocol hooks
(``_translate``/``_translate_chat``/``_translate_responses`` +
``_respond``/``_respond_chat``/``_respond_responses``); the wire-translation and
rendering bodies live in the per-protocol modules (``messages.py``/``chat.py``/
``responses.py``). Moved here from those modules so all downstream-class definitions
live under the ``downstream`` subpackage alongside ``_DelegatingDownstream``.
"""

from __future__ import annotations

from anyharness.adapters.downstream import _DelegatingDownstream


class MessagesDownstream(_DelegatingDownstream):
    """Anthropic ``/v1/messages``: the adapter's own hooks (``_translate``,
    ``_build_reply``, ``_respond``) already speak this format, so delegate."""

    def translate(self, body):
        return self._a._translate(body)

    async def respond(self, request, body, reply, in_tok, out_tok, stream):
        return await self._a._respond(request, body, reply, in_tok, out_tok, stream)


class ChatDownstream(_DelegatingDownstream):
    """OpenAI ``/v1/chat/completions``: translate/respond bodies live on the
    adapter (``_translate_chat`` / ``_respond_chat``); delegate there so a
    future move of the body into this class is a verbatim cut, not a rewrite."""

    def translate(self, body):
        return self._a._translate_chat(body)

    async def respond(self, request, body, reply, in_tok, out_tok, stream):
        return await self._a._respond_chat(request, body, reply, in_tok, out_tok, stream)


class ResponsesDownstream(_DelegatingDownstream):
    """OpenAI ``/v1/responses``: translate/respond via ``_translate_responses``
    / ``_respond_responses`` on the adapter."""

    def translate(self, body):
        return self._a._translate_responses(body)

    async def respond(self, request, body, reply, in_tok, out_tok, stream):
        return await self._a._respond_responses(request, body, reply, in_tok, out_tok, stream)
