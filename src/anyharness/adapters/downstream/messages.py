"""Anthropic ``/v1/messages`` downstream: wire translation + reply rendering.

Holds :class:`MessagesDownstream` (moved verbatim from ``common.py``) and the
messages-mode pure functions (moved verbatim from ``anthropic.py``) so the
Anthropic-wire logic lives in one protocol file. ``anthropic.py`` is now a thin
shell that re-exports these for the existing import paths (tests + common.py's
lazy imports).

No behaviour change: function bodies are verbatim moves. Only imports change,
and ``messages.py`` may top-level import only ``_common`` + ``common`` (any
cross-protocol top-level import would re-introduce a cycle).
"""

from __future__ import annotations

import json
import secrets
from typing import Any

from aiohttp import web

from anyharness.adapters.downstream.common import ToolMessage
from anyharness.adapters.midstream import Reply, manager_finish_reason
from anyharness.adapters.downstream import flatten_content, tool_call_dict
from anyharness.adapters.wire_model import WireModel, to_wire, wire_dumps
from anyharness.parsing import ParsedModelOutput


# MessagesDownstream has moved to anyharness.adapters.downstream.impls
# (alongside the other concrete DownstreamFormat impls).
# --- Translation (Anthropic wire -> chat-template messages) ---


def _translate_messages(msgs: list[dict], system: Any) -> list[dict]:
    """Anthropic messages + system -> chat-template messages. Pure function."""
    translated: list[dict] = []
    if system:
        translated.append({"role": "system", "content": flatten_content(system)})
    for m in msgs:
        if not isinstance(m, (dict, WireModel)):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "user":
            blocks = content if isinstance(content, list) else [{"type": "text", "text": flatten_content(content)}]
            for b in blocks:
                if isinstance(b, (dict, WireModel)) and b.get("type") == "tool_result":
                    # ToolMessage: content excluded from == so a blanked
                    # tool_result replay matches the stored real-content node.
                    translated.append(ToolMessage(role="tool", content=flatten_content(b.get("content"))))
                elif isinstance(b, (dict, WireModel)) and b.get("type") in (
                    "web_search_tool_result", "web_fetch_tool_result",
                    "bash_code_execution_tool_result",
                    "text_editor_code_execution_tool_result",
                    "code_execution_tool_result",
                ):
                    # Server-tool result block (Anthropic-executed, no client
                    # tool_result round trip). Preserve the paired srvtoolu_ id +
                    # the result content so the trajectory doesn't lose the
                    # search/fetch/code output the model saw. flatten_content
                    # doesn't know the *_result/web_result shapes and would
                    # return '' — serialize the whole block wholesale, matching
                    # the assistant-branch handling below (lines ~118).
                    translated.append(ToolMessage(role="tool",
                                                 content=wire_dumps(b, ensure_ascii=False),
                                                 tool_call_id=b.get("tool_use_id") or ""))
                elif isinstance(b, (dict, WireModel)) and b.get("type") == "text":
                    translated.append({"role": "user", "content": b.get("text", "")})
                else:
                    translated.append({"role": "user", "content": flatten_content(b)})
        elif role == "assistant":
            texts, thinkings, sigs, encs, server_tcs, client_tcs, server_results = [], [], [], [], [], [], []
            blocks = content if isinstance(content, list) else [{"type": "text", "text": flatten_content(content)}]
            for b in blocks:
                if not isinstance(b, (dict, WireModel)):
                    continue
                if b.get("type") == "text":
                    texts.append(b.get("text", ""))
                elif b.get("type") in ("thinking", "redacted_thinking"):
                    thinkings.append(b.get("thinking", ""))
                    sig = b.get("signature")
                    if sig:
                        sigs.append(sig)
                    enc = b.get("encrypted_content")
                    if enc:
                        encs.append(enc)
                    elif b.get("type") == "redacted_thinking" and not b.get("thinking"):
                        # redacted_thinking without encrypted_content: preserve as JSON
                        texts.append(wire_dumps(b, ensure_ascii=False))
                elif b.get("type") == "server_tool_use":
                    # Anthropic-executed (no client tool_result round trip); surface
                    # as a tool_call. Goes BEFORE client tool_calls in the emitted
                    # list — Anthropic requires client `tool_use` blocks last in a
                    # mixed turn (Vercel AI SDK #13013), so server calls lead.
                    server_tcs.append(tool_call_dict(b.get("name", "tool"), b.get("input")))
                elif b.get("type") == "tool_use":
                    client_tcs.append(tool_call_dict(b.get("name", "tool"), b.get("input")))
                elif b.get("type") in ("web_search_tool_result", "web_fetch_tool_result",
                                       "bash_code_execution_tool_result",
                                       "text_editor_code_execution_tool_result",
                                       "code_execution_tool_result"):
                    # Server-tool result arrives in the SAME assistant content list
                    # as its server_tool_use (Anthropic runs the tool mid-turn and
                    # inlines the result). In hub/OpenAI shape a result is a
                    # role:tool message that follows the assistant turn, paired by
                    # tool_use_id. Collect + emit after the assistant message.
                    server_results.append(b)
            mo: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if thinkings:
                mo["reasoning_content"] = "".join(thinkings)
            if sigs:
                # carry the signature so this replayed echo compares equal (dict
                # equality) to the generated leaf, which also stores it --
                # otherwise the tree forks on every thinking turn.
                mo["thinking_signature"] = "".join(sigs)
            if encs:
                mo["thinking_encrypted_content"] = "".join(encs)
            tcs = server_tcs + client_tcs  # server calls first, client calls last
            if tcs:
                mo["tool_calls"] = tcs
            translated.append(mo)
            # Server-tool results collected from the assistant content list
            # (Anthropic inlines them mid-turn) are emitted as role:tool
            # messages following the assistant turn, paired by srvtoolu_ id —
            # the hub/OpenAI shape for a tool result. Serialize the whole
            # result block (flatten_content doesn't know web_result/_result
            # shapes and would drop them); wire_dumps keeps every field so the
            # trajectory preserves the search/fetch output the model saw.
            for b in server_results:
                translated.append(ToolMessage(
                    role="tool",
                    content=wire_dumps(b, ensure_ascii=False),
                    tool_call_id=b.get("tool_use_id") or "",
                ))
        elif role == "system":
            translated.append({"role": "system", "content": flatten_content(content)})
    return translated


# Anthropic server-side (provider-executed) tool CALL names. The matching
# result block types differ from the call name (``web_search`` ->
# ``web_search_tool_result``; ``code_execution`` -> ``bash_code_execution_tool_result``
# / ``text_editor_code_execution_tool_result``), so classify a call as a server
# call by its NAME. These are the GA + beta server tools; a name not in this set
# is treated as a client function tool. (computer / text_editor are CLIENT-side
# despite the beta header — Anthropic only defines the schema, the app runs them
# — so they are intentionally NOT here.)
_SERVER_TOOL_CALL_NAMES: frozenset[str] = frozenset({
    "web_search", "web_fetch", "code_execution", "advisor",
    "tool_search", "mcp_connector",
})


def hub_to_anthropic_messages(translated: list[dict]) -> tuple[list[dict], str | None]:
    """Inverse of :func:`_translate_messages`: hub (chat) shape -> Anthropic messages.

    Needed when the downstream wire format is NOT Anthropic (``/v1/chat/completions``
    or ``/v1/responses``) but ``UPSTREAM_MODE=messages``. The raw downstream body
    cannot be forwarded in that case: a Responses body carries ``input`` where
    ``/v1/messages`` requires ``messages`` (hard 400), and a chat body carries
    OpenAI-shaped ``tools``/``tool_calls`` that an Anthropic upstream does not read.

    Returns ``(messages, system)`` where ``system`` is the concatenated system text
    (Anthropic takes it as a top-level field, not a message).

    Two shape rules the Anthropic API enforces that the hub shape does not:

    * ``tool_result`` blocks must carry a ``tool_use_id`` matching a ``tool_use``
      in the preceding assistant turn. :func:`tool_call_dict` deliberately drops
      wire ids (they would fork the trajectory tree), so ids are re-synthesized
      positionally here — ``call_0``, ``call_1``, ... in emission order — and
      consumed by the following tool messages in the same order.
    * consecutive same-role messages must be merged into one message with
      multiple content blocks.

    Server-side tools (``web_search`` / ``code_execution`` / ``web_fetch`` / ...):
    the hub carries a server-tool call as a ``tool_call`` (id dropped) and its
    result as a ``role:tool`` message whose ``content`` is the wire-dumped
    Anthropic ``*_tool_result`` block (carrying the real ``srvtoolu_`` id +
    ``encrypted_content``). Reversing to Anthropic shape must re-emit the call
    as a ``server_tool_use`` block with the REAL id (recovered from the paired
    result's ``tool_use_id``) and INLINE the result block into the same
    assistant content list — NOT as a client ``tool_result``. A client
    ``tool_result`` for a server tool would break the ``encrypted_content``
    contract and a real Anthropic upstream returns 400.
    """
    system_parts: list[str] = []
    msgs: list[dict] = []
    # tool_use ids emitted by the most recent assistant turn, awaiting pairing
    # with the tool messages that follow it.
    pending_ids: list[str] = []
    counter = 0

    # Pre-scan: identify which role:tool messages are server-tool results.
    # A server result's content is the wire-dumped Anthropic ``*_tool_result``
    # block (a JSON object whose ``type`` ends in ``_tool_result``), carrying
    # the real srvtoolu_ id in ``tool_use_id``. We pair each server result back
    # to its server tool_call POSITIONALLY (Anthropic emits calls + results in
    # the same order), so we track the per-message-index result block + id.
    server_results_by_msg_idx: dict[int, dict] = {}
    for i, m in enumerate(translated):
        if not isinstance(m, (dict, WireModel)) or m.get("role") != "tool":
            continue
        content = m.get("content")
        if not isinstance(content, str):
            continue
        try:
            block = json.loads(content)
        except (ValueError, TypeError):
            continue
        if isinstance(block, dict) and isinstance(block.get("type"), str) \
                and block.get("type", "").endswith("_tool_result") \
                and isinstance(block.get("tool_use_id"), str):
            server_results_by_msg_idx[i] = block

    def _append(role: str, blocks: list[dict]) -> None:
        """Append blocks, merging into the previous message when the role repeats."""
        if not blocks:
            return
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"].extend(blocks)
        else:
            msgs.append({"role": role, "content": blocks})

    # server tool_calls emitted by the most recent assistant turn that still
    # await their result block (paired positionally with the following server
    # results). Each entry is the call's (name, input); the id is recovered
    # from the matching result's tool_use_id.
    pending_server_calls: list[tuple[str, dict]] = []

    for i, m in enumerate(translated):
        if not isinstance(m, (dict, WireModel)):
            continue
        role = m.get("role")
        if role == "system":
            text = flatten_content(m.get("content"))
            if text:
                system_parts.append(text)
        elif role == "tool":
            if i in server_results_by_msg_idx:
                # Server-tool result: inline it into the PRECEDING assistant
                # message's content (its real Anthropic shape), paired to the
                # next pending server call by the result's real srvtoolu_ id.
                block = server_results_by_msg_idx[i]
                if pending_server_calls:
                    _name, _input = pending_server_calls.pop(0)
                # Find the server_tool_use block we just emitted (the last
                # assistant block whose type is server_tool_use) and set its
                # id to the real srvtoolu_ id, then append the result block.
                if msgs and msgs[-1].get("role") == "assistant":
                    asst_blocks = msgs[-1]["content"]
                    stu = None
                    for b in reversed(asst_blocks):
                        if isinstance(b, dict) and b.get("type") == "server_tool_use" \
                                and not b.get("id"):
                            stu = b
                            break
                    if stu is not None:
                        stu["id"] = block.get("tool_use_id") or stu.get("id") or ""
                    asst_blocks.append(block)
                continue
            # Client tool result: a user-role tool_result block, paired by id
            # to a preceding client tool_use.
            tool_use_id = pending_ids.pop(0) if pending_ids else f"call_{counter}"
            if not pending_ids:
                counter += 1
            _append("user", [{
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": flatten_content(m.get("content")),
            }])
        elif role == "assistant":
            blocks: list[dict] = []
            reasoning = m.get("reasoning_content")
            if reasoning:
                blocks.append({"type": "text", "text": flatten_content(reasoning)})
            text = flatten_content(m.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            pending_ids = []
            pending_server_calls = []
            for tc in (m.get("tool_calls") or []):
                if not isinstance(tc, (dict, WireModel)):
                    continue
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    from anyharness.adapters.downstream.tools import parse_tool_args
                    args = parse_tool_args(args)
                tname = fn.get("name", "tool")
                # A server-tool call (no real id on the hub path; recovered
                # from the paired result block's tool_use_id below). We detect
                # it by checking whether a following server result exists —
                # tracked via pending_server_calls, drained one-per-result.
                # Heuristic: the call is a server call iff its result arrives
                # as a server *_tool_result block (pre-scanned). Since calls +
                # results pair positionally, we tentatively mark EVERY call as
                # a candidate and let the result path decide. To avoid
                # mis-classifying a client call whose result happens to follow,
                # we classify by name against the known server-tool result
                # types below; here we just emit and let pairing sort it.
                # Simpler + robust: emit as server_tool_use when a server
                # result follows this call positionally. We can't see ahead
                # cheaply, so classify by name against the known server tool
                # name set derived from the pre-scan.
                if tname in _SERVER_TOOL_CALL_NAMES:
                    # Server tool call: emit as server_tool_use; the real id is
                    # back-filled from the paired result block's tool_use_id.
                    pending_server_calls.append((tname, args if isinstance(args, dict) else {}))
                    blocks.append({
                        "type": "server_tool_use",
                        "id": "",  # back-filled from the paired result's tool_use_id
                        "name": tname,
                        "input": args if isinstance(args, dict) else {},
                    })
                    continue
                tid = tc.get("id") or f"call_{counter}"
                counter += 1
                pending_ids.append(tid)
                blocks.append({
                    "type": "tool_use",
                    "id": tid,
                    "name": tname,
                    "input": args if isinstance(args, dict) else {},
                })
            # An assistant turn must be non-empty to be a legal Anthropic message.
            if not blocks:
                blocks = [{"type": "text", "text": ""}]
            _append("assistant", blocks)
        else:
            _append("user", [{"type": "text", "text": flatten_content(m.get("content"))}])

    # Anthropic requires the first message to be user-role.
    if msgs and msgs[0]["role"] == "assistant":
        msgs.insert(0, {"role": "user", "content": [{"type": "text", "text": ""}]})
    return msgs, ("\n\n".join(system_parts) or None)


def chat_tools_to_anthropic_tools(tools_schema: list[dict] | None) -> list[dict] | None:
    """Inverse of :func:`_tools_to_chat_tools`: OpenAI/hub function tools -> Anthropic tools.

    Server-side tool definitions (``type`` other than ``"function"``) pass
    through verbatim — they are already in their provider-native Anthropic shape
    (``{type:"web_search_20250305", name, max_uses, ...}``) and must not be
    re-wrapped as a client ``{name, description, input_schema}`` function tool.
    """
    if not tools_schema:
        return None
    out: list[dict] = []
    for t in tools_schema:
        if not isinstance(t, (dict, WireModel)):
            continue
        if _is_server_tool_def(t):
            out.append(to_wire(t))  # passthrough verbatim
            continue
        fn = t.get("function") if "function" in t else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        out.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or fn.get("input_schema")
            or {"type": "object", "properties": {}},
        })
    return out or None


def _is_server_tool_def(t: Any) -> bool:
    """True if ``t`` is a server-side / built-in tool definition (Anthropic-
    executed: web_search / code_execution / web_fetch / mcp_toolset / computer /
    text_editor / tool_search / advisor / memory), NOT a client function tool.

    Discriminator: a non-empty ``type`` that is NOT ``"function"``. Anthropic
    function tools have no ``type`` key (just name/description/input_schema);
    OpenAI function tools have ``type == "function"``. Server tools carry a
    dated type string (``web_search_20250305``) or a bare one (``mcp_toolset``).

    Server tools are provider-private capabilities — they cannot be normalized
    to a client ``{type:function}`` envelope (that would tell the model the tool
    is client-executed and drop provider-private params like ``max_uses`` /
    ``allowed_domains`` / ``vector_store_ids``). They pass through verbatim to
    the owning provider. See the server-tools passthrough-vs-translation note.
    """
    tt = t.get("type") if isinstance(t, (dict, WireModel)) else None
    return bool(tt) and tt != "function"


def _tools_to_chat_tools(anth_tools: list[dict] | None) -> list[dict] | None:
    """Convert Anthropic tools to tokenizer chat-template tool schema.

    Server-side / built-in tool definitions (``type`` other than ``"function"``)
    pass through VERBATIM — they are provider-private capabilities the chat
    template / upstream server consumes as-is, not client function tools. Only
    plain function tools (``{name, description, input_schema}``, no ``type``)
    are normalized to the OpenAI ``{type:function, function:{...}}`` envelope.
    """
    if not anth_tools:
        return None
    ts: list[dict] = []
    for t in anth_tools:
        if not isinstance(t, (dict, WireModel)):
            continue
        if _is_server_tool_def(t):
            ts.append(to_wire(t))  # passthrough: keep type discriminator + params
            continue
        if "name" not in t:
            continue
        ts.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or t.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    return ts or None


# --- Reply building: parsed output -> Anthropic blocks + manager_message ---


def _build_reply_parts(
    parsed: ParsedModelOutput,
    finish: str,
) -> tuple[list[dict], str, dict[str, Any]]:
    """Return (anthropic blocks, wire stop_reason, manager_message).

    The tool_calls inside manager_message use canonical args (tool_call_dict) so
    this assistant turn compares equal (dict equality) to the same turn replayed
    as history on the next request.
    """
    blocks: list[dict] = []
    if parsed.reasoning:
        blocks.append({"type": "thinking", "thinking": parsed.reasoning})
    if parsed.text:
        blocks.append({"type": "text", "text": parsed.text})

    manager_tcs: list[dict] = []
    for tu in parsed.tool_uses:
        tu_id = f"toolu_{secrets.token_hex(8)}"
        blocks.append({"type": "tool_use", "id": tu_id, "name": tu["name"], "input": tu["input"]})
        # tu_id is wire-only; tool_call_dict drops it so the leaf matches its echo
        manager_tcs.append(tool_call_dict(tu["name"], tu.get("input")))

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    from anyharness.adapters.downstream.common import _synthesize_stop_reason
    stop_reason = _synthesize_stop_reason(bool(parsed.tool_uses), finish == "length", finish=finish)

    manager_message: dict[str, Any] = {"role": "assistant", "content": parsed.text or ""}
    if parsed.reasoning:
        manager_message["reasoning_content"] = parsed.reasoning
    if manager_tcs:
        manager_message["tool_calls"] = manager_tcs

    return blocks, stop_reason, manager_message


def _render_response(body: dict, blocks: list[dict], stop_reason: str, in_tok: int, out_tok: int) -> dict:
    return {
        "id": f"msg_{secrets.token_hex(12)}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model", "slime-actor"),
        # blocks may be WireModel content blocks (upgraded by _parse_messages_json
        # via block_from_dict); unwrap to plain dicts so web.json_response's
        # json.dumps serializes them (a BaseModel is not JSON-serializable).
        "content": to_wire(blocks),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }


def _stream_block_events(blocks: list[dict]) -> list[tuple[str, dict]]:
    """Yield the Anthropic Messages SSE events for a list of content blocks, as
    ``(event_type, data)`` tuples (pure — no I/O). ``_render_stream`` dispatches
    these; tests assert on the sequence directly.

    Block framing per Anthropic:

    * ``text`` / ``thinking``: ``content_block_start`` (empty) +
      ``content_block_delta`` (full text/thinking) + ``content_block_stop``.
    * ``tool_use`` / ``server_tool_use``: ``content_block_start`` carrying
      ``{type, id, name, input:{}}`` + ``content_block_delta`` with
      ``input_json_delta`` (the full input JSON) + ``content_block_stop``.
      ``server_tool_use`` keeps its type (NOT coerced to a client ``tool_use``
      the client would try to execute) — Anthropic streams server_tool_use with
      ``input_json_delta`` exactly like a client tool_use.
    * ``*_tool_result`` (server-tool result): a SINGLE ``content_block_start``
      carrying the FULL result block + ``content_block_stop``, with NO delta —
      Anthropic sends result blocks complete in one event.
    """
    events: list[tuple[str, dict]] = []
    for idx, block in enumerate(blocks):
        bt = block.get("type") if isinstance(block, (dict, WireModel)) else None
        if bt == "thinking":
            start = {"type": "thinking", "thinking": ""}
            delta = {"type": "thinking_delta", "thinking": block.get("thinking", "")}
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": start}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif bt == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block.get("text", "")}
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": start}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif bt in ("tool_use", "server_tool_use"):
            # server_tool_use keeps its own type; only the delta framing is shared.
            start = {"type": bt, "id": block.get("id", ""), "name": block.get("name", "tool"), "input": {}}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False),
            }
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": start}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        elif isinstance(bt, str) and bt.endswith("_tool_result"):
            # Server-tool result: arrives complete, no deltas.
            events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": to_wire(block)}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
        else:
            # Unknown block: pass it through as a single content_block_start so
            # nothing is silently dropped (mirrors the non-stream path's
            # JSON-preserve fallback).
            if isinstance(block, (dict, WireModel)):
                events.append(("content_block_start", {"type": "content_block_start", "index": idx, "content_block": to_wire(block)}))
                events.append(("content_block_stop", {"type": "content_block_stop", "index": idx}))
    return events


async def _render_stream(request, blocks, stop_reason, in_tok, out_tok) -> web.StreamResponse:
    """Stream blocks back as an Anthropic Messages SSE response: message_start,
    (content_block_start, content_block_delta, content_block_stop)*N,
    message_delta, message_stop."""
    from anyharness.adapters.downstream.sse_renderer import SSEStream
    sse = SSEStream(request)
    await sse.prepare()

    ms_data = {
        "type": "message_start",
        "message": {
            "id": f"msg_{secrets.token_hex(12)}",
            "type": "message",
            "role": "assistant",
            "model": "slime-actor",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": in_tok, "output_tokens": 0},
        },
    }
    await sse.send_event_raw("message_start", ms_data)

    for event_type, data in _stream_block_events(blocks):
        await sse.send_event_raw(event_type, data)

    md_data = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }
    await sse.send_event_raw("message_delta", md_data)
    await sse.send_event_raw("message_stop", {"type": "message_stop"})
    return sse.response


# count_tokens runs every turn but the client uses it only as a hint, not a
# hard budget, so returning 0 is fine.
async def _count_tokens(request: web.Request) -> web.Response:
    await request.read()
    return web.json_response({"input_tokens": 0})


# --- Anthropic-specific quirks: mid-list system folding ---


_MID_SYSTEM_WRAP_PREFIX = "<system-reminder>\n"
_MID_SYSTEM_WRAP_SUFFIX = "\n</system-reminder>\n"


def _fold_mid_list_system_into_user(body_obj: dict) -> bool:
    """Fold non-leading role:system messages into a neighbouring user message as
    a <system-reminder> text block. Mutates body_obj in place; returns True iff
    any fold happened.

    Some clients insert a system message in the middle of the message list, but
    many chat templates reject any system message past index 0. Attaching the
    wrapped reminder to the preceding user message (or the next one, if there is
    no prior user message) keeps the history acceptable to the template.
    """
    msgs = body_obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return False

    system_idx = [i for i, m in enumerate(msgs) if isinstance(m, (dict, WireModel)) and m.get("role") == "system" and i > 0]
    if not system_idx:
        return False

    def _promote_to_list(msg: dict) -> list:
        c = msg.get("content")
        if isinstance(c, list):
            return c
        msg["content"] = [{"type": "text", "text": c if isinstance(c, str) else ""}]
        return msg["content"]

    def _wrap(text: str) -> dict:
        return {
            "type": "text",
            "text": _MID_SYSTEM_WRAP_PREFIX + text + _MID_SYSTEM_WRAP_SUFFIX,
        }

    changed = False
    TOMBSTONE: dict = {"__folded__": True}
    for i in system_idx:
        sys_msg = msgs[i]
        wrapped = _wrap(flatten_content(sys_msg.get("content")))
        target = None
        for j in range(i - 1, -1, -1):
            cand = msgs[j]
            if isinstance(cand, (dict, WireModel)) and cand.get("role") == "user":
                target = cand
                _promote_to_list(target).append(wrapped)
                break
        if target is None:
            for j in range(i + 1, len(msgs)):
                cand = msgs[j]
                if isinstance(cand, (dict, WireModel)) and cand.get("role") == "user":
                    target = cand
                    _promote_to_list(target).insert(0, wrapped)
                    break
        if target is None:
            msgs[i] = {"role": "user", "content": [wrapped]}
            changed = True
            continue
        msgs[i] = TOMBSTONE
        changed = True

    if changed:
        body_obj["messages"] = [m for m in msgs if m is not TOMBSTONE]
    return changed


def _strip_cache_control_scope(node: Any) -> None:
    """Recursively delete the "scope" sub-field from every cache_control object.

    Claude Code >=2.1.197 emits cache_control{"type":"ephemeral","scope":{...}};
    Bedrock-backed gateways reject the scope sub-field (400). Walks the request
    body (system blocks + message content blocks) and strips scope in place,
    keeping cache_control itself so prompt caching still works.
    """
    if isinstance(node, dict):
        cc = node.get("cache_control")
        if isinstance(cc, dict) and "scope" in cc:
            del cc["scope"]
        for v in node.values():
            _strip_cache_control_scope(v)
    elif isinstance(node, list):
        for item in node:
            _strip_cache_control_scope(item)


# Re-export _request_session_id for the messages adapter hook that already
# referenced the module-level name; keeps _session_id a one-liner delegate.
__all__ = [
    "MessagesDownstream",
    "ToolMessage",
    "_build_reply_parts",
    "_build_reply_parts_from_blocks",
    "_count_tokens",
    "_fold_mid_list_system_into_user",
    "_render_response",
    "_render_stream",
    "_strip_cache_control_scope",
    "_tools_to_chat_tools",
    "chat_tools_to_anthropic_tools",
    "hub_to_anthropic_messages",
    "_stream_block_events",
    "_translate_messages",
]
