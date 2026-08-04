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
                elif isinstance(b, (dict, WireModel)) and b.get("type") == "text":
                    translated.append({"role": "user", "content": b.get("text", "")})
                else:
                    translated.append({"role": "user", "content": flatten_content(b)})
        elif role == "assistant":
            texts, thinkings, sigs, encs, tcs = [], [], [], [], []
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
                elif b.get("type") == "tool_use":
                    # drop the wire-only id; tool_call_dict keeps arguments a dict
                    tcs.append(tool_call_dict(b.get("name", "tool"), b.get("input")))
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
            if tcs:
                mo["tool_calls"] = tcs
            translated.append(mo)
        elif role == "system":
            translated.append({"role": "system", "content": flatten_content(content)})
    return translated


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
    """
    system_parts: list[str] = []
    msgs: list[dict] = []
    # tool_use ids emitted by the most recent assistant turn, awaiting pairing
    # with the tool messages that follow it.
    pending_ids: list[str] = []
    counter = 0

    def _append(role: str, blocks: list[dict]) -> None:
        """Append blocks, merging into the previous message when the role repeats."""
        if not blocks:
            return
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"].extend(blocks)
        else:
            msgs.append({"role": role, "content": blocks})

    for m in translated:
        if not isinstance(m, (dict, WireModel)):
            continue
        role = m.get("role")
        if role == "system":
            text = flatten_content(m.get("content"))
            if text:
                system_parts.append(text)
        elif role == "tool":
            # Anthropic carries tool results as a user-role tool_result block.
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
            for tc in (m.get("tool_calls") or []):
                if not isinstance(tc, (dict, WireModel)):
                    continue
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except json.JSONDecodeError:
                        args = {"_raw_arguments": args}
                tid = tc.get("id") or f"call_{counter}"
                counter += 1
                pending_ids.append(tid)
                blocks.append({
                    "type": "tool_use",
                    "id": tid,
                    "name": fn.get("name", "tool"),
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
    """Inverse of :func:`_tools_to_chat_tools`: OpenAI function tools -> Anthropic tools."""
    if not tools_schema:
        return None
    out: list[dict] = []
    for t in tools_schema:
        if not isinstance(t, (dict, WireModel)):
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


def _tools_to_chat_tools(anth_tools: list[dict] | None) -> list[dict] | None:
    """Convert Anthropic tools to tokenizer chat-template tool schema."""
    if not anth_tools:
        return None
    ts: list[dict] = []
    for t in anth_tools:
        if not isinstance(t, (dict, WireModel)) or "name" not in t:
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

    if parsed.tool_uses:
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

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


async def _render_stream(request, blocks, stop_reason, in_tok, out_tok) -> web.StreamResponse:
    """Stream blocks back as an Anthropic Messages SSE response: message_start,
    (content_block_start, content_block_delta, content_block_stop)*N,
    message_delta, message_stop."""
    out = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await out.prepare(request)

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
    await out.write(f"event: message_start\ndata: {json.dumps(ms_data, ensure_ascii=False)}\n\n".encode())

    for idx, block in enumerate(blocks):
        bt = block["type"]
        if bt == "thinking":
            start = {"type": "thinking", "thinking": ""}
            delta = {"type": "thinking_delta", "thinking": block["thinking"]}
        elif bt == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:  # tool_use
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {
                "type": "input_json_delta",
                "partial_json": json.dumps(block["input"], ensure_ascii=False),
            }

        cbs_data = {"type": "content_block_start", "index": idx, "content_block": start}
        await out.write(f"event: content_block_start\ndata: {json.dumps(cbs_data, ensure_ascii=False)}\n\n".encode())

        cbd_data = {"type": "content_block_delta", "index": idx, "delta": delta}
        await out.write(f"event: content_block_delta\ndata: {json.dumps(cbd_data, ensure_ascii=False)}\n\n".encode())

        cbe_data = {"type": "content_block_stop", "index": idx}
        await out.write(f"event: content_block_stop\ndata: {json.dumps(cbe_data, ensure_ascii=False)}\n\n".encode())

    md_data = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }
    await out.write(f"event: message_delta\ndata: {json.dumps(md_data, ensure_ascii=False)}\n\n".encode())

    mst_data = {"type": "message_stop"}
    await out.write(f"event: message_stop\ndata: {json.dumps(mst_data, ensure_ascii=False)}\n\n".encode())

    return out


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
    "_translate_messages",
]
