"""OpenAI ``/v1/chat/completions`` downstream: translate + respond + block extract.

Holds :class:`ChatDownstream` (moved verbatim from ``common.py``) and the
chat-mode functions (moved verbatim from ``anthropic.py``). No behaviour change:
bodies are verbatim moves. ``chat.py`` may top-level import only ``_common`` +
``common``; it does NOT import ``messages`` or ``responses`` (a cross-protocol
top-level import would re-introduce a cycle).
"""

from __future__ import annotations

import json
import secrets
from typing import Any

from aiohttp import web

from anyharness.adapters._common import ToolMessage, _sse_stream, block_from_dict
from anyharness.adapters.common import _DelegatingDownstream


class ChatDownstream(_DelegatingDownstream):
    """OpenAI ``/v1/chat/completions``: translate/respond bodies live on the
    adapter (``_translate_chat`` / ``_respond_chat``); delegate there so a
    future move of the body into this class is a verbatim cut, not a rewrite."""

    def translate(self, body):
        return self._a._translate_chat(body)

    async def respond(self, request, body, reply, in_tok, out_tok, stream):
        return await self._a._respond_chat(request, body, reply, in_tok, out_tok, stream)


def chat_response_to_blocks(response: Any) -> tuple[list[dict], str]:
    """Convert a litellm/openai chat-completions response to Anthropic content blocks.

    chat mode routes through ``litellm.acompletion``, whose response is an
    OpenAI ``ModelResponse``. We re-shape it into the Anthropic content blocks
    that the messages-mode reply path already understands
    (:func:`_build_reply_parts_from_blocks` builds the manager_message from
    them, and ``_respond`` renders them back to Claude Code). This keeps chat
    mode on the *same* trajectory + dump path as messages mode.

    Tool-call arguments are normalized from the JSON **string** that litellm
    emits (live-API shape) to a **dict** (the HF/tree shape ``tool_call_dict``
    expects), so the stored turn matches its replay.

    Returns ``(blocks, stop_reason)`` where ``stop_reason`` is the Anthropic
    value (``tool_use`` / ``end_turn`` / ``max_tokens``).
    """
    choices = getattr(response, "choices", None) or []
    if not choices:
        return [{"type": "text", "text": ""}], "end_turn"
    msg = getattr(choices[0], "message", None)
    finish = getattr(choices[0], "finish_reason", None) or "stop"

    blocks: list[dict] = []
    # reasoning_content (if the chat endpoint returns it — e.g. via litellm's
    # reasoning extraction) -> a thinking block.
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    content = getattr(msg, "content", None)
    if content:
        blocks.append({"type": "text", "text": content})
    for tc in getattr(msg, "tool_calls", None) or []:
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", None) if fn else None
        args = getattr(fn, "arguments", None) if fn else None
        # litellm emits arguments as a JSON string; the tree stores a dict.
        if isinstance(args, str):
            try:
                args = json.loads(args) if args else {}
            except (ValueError, TypeError):
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = args if isinstance(args, dict) else {}
        blocks.append({"type": "tool_use", "id": getattr(tc, "id", None) or "", "name": name or "tool", "input": args})

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    if any(b.get("type") == "tool_use" for b in blocks):
        stop_reason = "tool_use"
    elif finish in ("length", "max_tokens"):
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    blocks = [block_from_dict(b) for b in blocks]
    return blocks, stop_reason


def _translate_chat(body: dict) -> tuple[list[dict], list[dict] | None]:
    """Translate an OpenAI chat-completions request to the tree's hub format.

    chat-completions messages are ALREADY the OpenAI shape the tree stores
    ({role, content, tool_calls, tool_call_id}), so we pass them through
    with only ToolMessage wrapping on tool-role messages (so tool_result
    content trimming doesn't fork, same as the Anthropic path).
    """
    messages = body.get("messages") or []
    translated: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "tool":
            translated.append(ToolMessage(role="tool", content=m.get("content", ""),
                                         tool_call_id=m.get("tool_call_id", "")))
        else:
            translated.append(m)
    tools_schema = body.get("tools")  # already OpenAI function-tool shape
    return translated, tools_schema


async def _respond_chat(request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
    """Render the reply as an OpenAI chat-completions response.

    The manager_message IS already the OpenAI assistant-message shape
    ({role, content, tool_calls, reasoning_content}), so we wrap it in the
    choices envelope. finish_reason maps from the internal finish to the
    OpenAI vocabulary (tool_calls -> "tool_calls", length -> "length").
    """
    mm = reply.manager_message
    fr = reply.finish_reason
    openai_finish = {"tool_calls": "tool_calls", "length": "length"}.get(fr, "stop")
    msg = {"role": "assistant", "content": mm.get("content", "")}
    if mm.get("tool_calls"):
        # The tree stores `arguments` as a dict (see tool_call_dict), but the
        # OpenAI chat wire format requires a JSON *string* — a client that
        # json.loads() it (pi, the OpenAI SDK) otherwise sees no arguments at
        # all and rejects the call. `id` is likewise required for the client to
        # pair the following tool result. Matches what _respond_responses does.
        wire_tcs: list[dict] = []
        for i, tc in enumerate(mm["tool_calls"]):
            if not isinstance(tc, dict):
                continue
            tc2 = dict(tc)
            fn = tc2.get("function")
            if isinstance(fn, dict):
                fn = dict(fn)
                if isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
                tc2["function"] = fn
            tc2.setdefault("type", "function")
            if not tc2.get("id"):
                tc2["id"] = f"call_{secrets.token_hex(8)}"
            wire_tcs.append(tc2)
        msg["tool_calls"] = wire_tcs
    if mm.get("reasoning_content"):
        msg["reasoning_content"] = mm["reasoning_content"]
    resp = {
        "id": f"chatcmpl_{secrets.token_hex(12)}",
        "object": "chat.completion",
        "model": body.get("model", "slime-actor"),
        "choices": [{"index": 0, "message": msg, "finish_reason": openai_finish}],
        "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok},
    }
    if stream:
        # minimal SSE: one chunk with the delta, then [DONE]
        chunk = {"id": resp["id"], "object": "chat.completion.chunk", "model": resp["model"],
                "choices": [{"index": 0, "delta": msg, "finish_reason": None}]}
        return await _sse_stream(request, [chunk, {"choices": [{"index": 0, "delta": {}, "finish_reason": openai_finish}]}])
    return web.json_response(resp)


__all__ = [
    "ChatDownstream",
    "chat_response_to_blocks",
    "_translate_chat",
    "_respond_chat",
]
