"""OpenAI ``/v1/responses`` downstream: translate + respond + block extract + SSE.

Holds :class:`ResponsesDownstream` (moved verbatim from ``common.py``) and the
responses-mode functions (moved verbatim from ``anthropic.py``). No behaviour
change: bodies are verbatim moves. ``responses.py`` may top-level import only
``_common`` + ``common``; it does NOT import ``messages`` or ``chat`` (a
cross-protocol top-level import would re-introduce a cycle).
"""

from __future__ import annotations

import json
import secrets
from typing import Any

from aiohttp import web

from anyharness.adapters.downstream.common import ToolMessage, block_from_dict
from anyharness.adapters.downstream import tool_call_dict
from anyharness.adapters.downstream.tools import parse_tool_args


# ResponsesDownstream has moved to anyharness.adapters.downstream.impls


def _translate_responses(body: dict) -> tuple[list[dict], list[dict] | None]:
    """Translate a Responses API request to the tree's hub format.

    Responses API ``input`` is either a string or a list of items (messages
    + function_call + function_call_output). We convert to the OpenAI
    chat-completions message shape the tree stores.

    Item types in input:
    - {type:"message", role, content:[{type:"input_text"/"output_text", text}]}
    - {type:"function_call", name, arguments(str), call_id}
    - {type:"function_call_output", call_id, output(str)}
    """
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        return [{"role": "user", "content": raw_input}], body.get("tools")

    translated: list[dict] = []
    # Reasoning arrives as its own item just before the assistant turn it
    # belongs to; held here until that turn is built. See the `reasoning`
    # branch below.
    pending_reasoning = ""
    pending_encrypted = ""
    pending_signature = ""
    instructions = body.get("instructions")
    if instructions:
        translated.append({"role": "system", "content": instructions})

    for item in (raw_input or []):
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        # `type` is optional for message items: the Responses API accepts bare
        # {role, content} entries and that is what the OpenAI SDK and Codex CLI
        # actually send. Treat a typeless item carrying a role as a message --
        # without this the whole prompt is silently dropped and the model is
        # asked to answer nothing.
        if itype is None and item.get("role"):
            itype = "message"
        if itype == "reasoning":
            # Reasoning is replayed as its OWN top-level item, ahead of the
            # assistant message (or function_call) it belongs to. The generated
            # turn stores it as `reasoning_content` ON that assistant message,
            # so it has to be re-attached here or the replay will not compare
            # equal to the stored node and the tree forks on every thinking
            # turn. Codex also sends `encrypted_content` (opaque); we now
            # preserve it alongside the plaintext summary and signature.
            texts = [
                p.get("text", "") for p in (item.get("summary") or [])
                if isinstance(p, dict)
            ]
            pending_reasoning = "".join(texts)
            enc = item.get("encrypted_content")
            if enc:
                pending_encrypted = enc
            sig = item.get("signature")
            if sig:
                pending_signature = sig
            continue
        if itype == "message":
            role = item.get("role", "user")
            content_parts = item.get("content") or []
            # content is a list of {type:"input_text"/"output_text", text}
            if isinstance(content_parts, str):
                msg = {"role": role, "content": content_parts}
            else:
                texts = [p.get("text", "") for p in content_parts if isinstance(p, dict)]
                msg = {"role": role, "content": "".join(texts)}
            # OpenAI Responses uses "developer" for the system prompt; the hub
            # format (and chat templates) use "system", so normalize.
            if msg["role"] == "developer":
                msg["role"] = "system"
            if pending_reasoning and role == "assistant":
                msg["reasoning_content"] = pending_reasoning
                pending_reasoning = ""
                if pending_encrypted:
                    msg["thinking_encrypted_content"] = pending_encrypted
                    pending_encrypted = ""
                if pending_signature:
                    msg["thinking_signature"] = pending_signature
                    pending_signature = ""
            translated.append(msg)
        elif itype in _OPENAI_HOSTED_TOOL_ITEMS:
            # OpenAI hosted-tool item replayed in ``input`` history (a prior
            # server-executed web_search / file_search / code_interpreter /
            # computer call). The Responses API normally carries these via
            # ``previous_response_id`` server state, but a harness that replays
            # full history sends them as input items. Dropping them silently
            # loses the search/exec the model conditioned on AND forks the tree
            # (the stored turn had it, the replayed echo doesn't). Cross-
            # provider translation is impossible (OpenAI-private backends), so
            # preserve the item as a JSON text block on an assistant message,
            # mirroring the output side (responses_output_to_blocks).
            serialized = _serialize_item_passthrough(item)
            prev = translated[-1] if translated else None
            if isinstance(prev, dict) and prev.get("role") == "assistant" \
                    and not isinstance(prev, ToolMessage):
                prev["content"] = (prev.get("content") or "") + "\n" + serialized \
                    if prev.get("content") else serialized
            else:
                translated.append({"role": "assistant", "content": serialized})
        elif itype == "function_call":
            # assistant tool call — arguments is a JSON string
            args = item.get("arguments", "{}")
            args = parse_tool_args(args)
            # The wire-only call id is dropped here on purpose, exactly as the
            # messages-mode replay does via tool_call_dict: the tree matches
            # history by dict equality, so a generated assistant turn (whose id
            # _build_reply_parts_from_blocks also drops) must compare equal to
            # this replayed echo. Keeping the id on one side only would fork the
            # tree on every tool call.
            tc = tool_call_dict(item.get("name", ""), args if isinstance(args, dict) else {})
            # The Responses API splits one assistant turn across items: the
            # text is a `message`, each tool call a sibling `function_call`.
            # The chat shape the tree stores puts text + tool_calls on a SINGLE
            # assistant message, which is what the generated node looks like --
            # so fold this call into the immediately preceding assistant
            # message instead of emitting a second turn (and fold sibling
            # function_calls together into one multi-call turn).
            prev = translated[-1] if translated else None
            if isinstance(prev, dict) and prev.get("role") == "assistant" and not isinstance(prev, ToolMessage):
                prev.setdefault("tool_calls", []).append(tc)
                if pending_reasoning and not prev.get("reasoning_content"):
                    prev["reasoning_content"] = pending_reasoning
                if pending_encrypted and not prev.get("thinking_encrypted_content"):
                    prev["thinking_encrypted_content"] = pending_encrypted
                if pending_signature and not prev.get("thinking_signature"):
                    prev["thinking_signature"] = pending_signature
                pending_reasoning = ""
                pending_encrypted = ""
                pending_signature = ""
            else:
                tc_msg: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": [tc]}
                if pending_reasoning:
                    tc_msg["reasoning_content"] = pending_reasoning
                    pending_reasoning = ""
                if pending_encrypted:
                    tc_msg["thinking_encrypted_content"] = pending_encrypted
                    pending_encrypted = ""
                if pending_signature:
                    tc_msg["thinking_signature"] = pending_signature
                    pending_signature = ""
                translated.append(tc_msg)
        elif itype == "function_call_output":
            # tool result — output is a string
            translated.append(ToolMessage(role="tool",
                content=item.get("output", ""),
                tool_call_id=item.get("call_id") or item.get("id") or ""))

    # tools in Responses API use the same function shape
    return translated, body.get("tools")


# OpenAI hosted-tool (server-executed) output item types in the Responses API.
# These are NOT function_call items (client-side) — they are top-level output
# items the OpenAI backend executed itself (web_search_call / file_search_call
# / code_interpreter_call / computer_call). They cannot be translated to client
# function tools (the search/vector/sandbox backends are OpenAI-private), so the
# adapter preserves them as passthrough JSON rather than coercing or dropping.
_OPENAI_HOSTED_TOOL_ITEMS: frozenset[str] = frozenset({
    "web_search_call", "file_search_call", "code_interpreter_call",
    "computer_call", "image_generation_call", "mcp_call",
})


def _serialize_item_passthrough(item: Any) -> str:
    """Serialize an opaque hosted-tool item (pydantic / _AttrView / dict) to a
    JSON string for passthrough preservation. Falls back to str() when the
    item isn't JSON-serializable (e.g. a pydantic model with custom types)."""
    import json as _json
    from anyharness.adapters.wire_model import to_wire
    # _AttrView wraps a parsed dict; reach the underlying dict. pydantic models
    # expose .model_dump(). Plain dicts pass through to_wire (identity).
    if isinstance(item, dict):
        obj = item
    elif hasattr(item, "model_dump"):
        obj = item.model_dump()
    else:
        # _AttrView / SimpleNamespace-style: best-effort via to_wire (handles
        # WireModel; for _AttrView fall back to str below).
        try:
            obj = to_wire(item)
        except Exception:
            return str(item)
    try:
        return _json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(obj)


def responses_output_to_blocks(response: Any) -> tuple[list[dict], str]:
    """Convert an OpenAI Responses API response to Anthropic content blocks.

    Responses mode targets vLLM's /v1/responses (the only Responses impl with
    logprobs). The response has ``output`` (list of ResponseOutputItem), each with
    ``content`` (list of output parts). We extract text + tool calls into the
    Anthropic block shape the messages-mode reply path expects.

    Returns ``(blocks, stop_reason)``.
    """
    blocks: list[dict] = []
    has_tool_use = False
    status = getattr(response, "status", "completed")

    def _get(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    for item in getattr(response, "output", []) or []:
        item_type = getattr(item, "type", None)

        # `function_call` and `reasoning` are TOP-LEVEL output items in the real
        # Responses API -- they are siblings of the message item, not parts inside
        # its `content`. Only scanning nested content silently drops every tool
        # call and all reasoning (an agent loop then sees an empty assistant turn
        # and stalls). Handle them here, then fall through for message items.
        if item_type == "function_call":
            has_tool_use = True
            args = _get(item, "arguments")
            args = parse_tool_args(args)
            blocks.append({
                "type": "tool_use",
                "id": _get(item, "call_id") or _get(item, "id") or "",
                "name": _get(item, "name") or "tool",
                "input": args if isinstance(args, dict) else {},
            })
            continue
        if item_type in _OPENAI_HOSTED_TOOL_ITEMS:
            # OpenAI hosted-tool output item (web_search_call / file_search_call /
            # code_interpreter_call / computer_call) — server-executed, self-
            # contained: the call is already complete on OpenAI's side. Cross-
            # provider translation is impossible (the search/vector/sandbox
            # backends are OpenAI-private), so we DON'T coerce it to a client
            # tool_use (that would mislabel a server call as client-executed and
            # the harness would try to run it). Preserve the item as JSON text so
            # the trajectory records that the server search/exec happened and
            # the conversation replays with it present (else the tree forks:
            # stored turn had the search, replayed history drops it).
            blocks.append({"type": "text", "text": _serialize_item_passthrough(item)})
            continue
        if item_type == "reasoning":
            texts = []
            for part in _get(item, "summary") or []:
                text = _get(part, "text")
                if text:
                    texts.append(str(text))
            joined = "".join(texts)
            block: dict[str, Any] = {"type": "thinking", "thinking": joined}
            enc = _get(item, "encrypted_content")
            if enc:
                block["encrypted_content"] = enc
            sig = _get(item, "signature")
            if sig:
                block["signature"] = sig
            if joined or enc or sig:
                blocks.append(block)
            continue

        # message item: {role, content:[{type:output_text, text}, ...]}
        content = getattr(item, "content", []) or []
        for part in content:
            if not isinstance(part, dict) and not hasattr(part, "type"):
                continue
            pt = getattr(part, "type", None) if not isinstance(part, dict) else part.get("type")
            if pt == "output_text":
                text = getattr(part, "text", None) if not isinstance(part, dict) else part.get("text")
                if text:
                    blocks.append({"type": "text", "text": text})
            elif pt == "function_call":
                has_tool_use = True
                name = getattr(part, "name", None) if not isinstance(part, dict) else part.get("name")
                args = getattr(part, "arguments", None) if not isinstance(part, dict) else part.get("arguments")
                args = parse_tool_args(args)
                call_id = getattr(part, "call_id", None) or getattr(part, "id", None) if not isinstance(part, dict) else part.get("call_id") or part.get("id")
                blocks.append({"type": "tool_use", "id": call_id or "", "name": name or "tool", "input": args})
            elif pt == "reasoning":
                # reasoning content (vLLM may expose it)
                summary = getattr(part, "summary", None) if not isinstance(part, dict) else part.get("summary")
                if summary:
                    blocks.append({"type": "thinking", "thinking": str(summary)})

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    from anyharness.adapters.downstream.common import _synthesize_stop_reason
    stop_reason = _synthesize_stop_reason(has_tool_use, status in ("incomplete", "failed"))
    blocks = [block_from_dict(b) for b in blocks]
    return blocks, stop_reason


async def _respond_responses(request, body, reply, in_tok, out_tok, stream) -> web.StreamResponse:
    """Render the reply as an OpenAI Responses API response.

    The manager_message (chat shape) is converted to Responses output items:
    - text content -> ResponseOutputMessage with output_text parts
    - tool_calls -> ResponseFunctionToolCall items
    """
    mm = reply.manager_message
    fr = reply.finish_reason
    resp_id = f"resp_{secrets.token_hex(12)}"
    model = body.get("model", "slime-actor")

    output: list[dict] = []
    msg_item: dict[str, Any] = {"id": f"msg_{secrets.token_hex(8)}", "type": "message", "role": "assistant", "status": "completed"}
    content_parts = []
    if mm.get("reasoning_content"):
        reasoning_item: dict[str, Any] = {
            "id": f"rs_{secrets.token_hex(8)}", "type": "reasoning",
            "summary": [{"type": "summary_text", "text": mm["reasoning_content"]}],
        }
        if mm.get("thinking_encrypted_content"):
            reasoning_item["encrypted_content"] = mm["thinking_encrypted_content"]
        if mm.get("thinking_signature"):
            reasoning_item["signature"] = mm["thinking_signature"]
        output.append(reasoning_item)
    if mm.get("content"):
        content_parts.append({"type": "output_text", "text": mm["content"]})
    msg_item["content"] = content_parts
    output.append(msg_item)

    # function_call items from tool_calls
    for tc in mm.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        output.append({"id": f"fc_{secrets.token_hex(8)}", "type": "function_call",
            "call_id": tc.get("id") or f"call_{secrets.token_hex(8)}",
            "name": fn.get("name", ""), "arguments": args})

    status = "completed" if fr not in ("length",) else "incomplete"
    resp = {
        "id": resp_id, "object": "response", "model": model,
        "output": output, "status": status,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
    }
    if not stream:
        return web.json_response(resp)
    return await _responses_sse_stream(request, resp)


async def _responses_sse_stream(request: web.Request, resp: dict) -> web.StreamResponse:
    """Replay a finished Responses payload as the Responses SSE event sequence.

    We already have the complete reply, so this is a faithful re-emission rather
    than incremental generation: each output item is announced, its content sent
    as a single delta, then marked done. Clients that require the lifecycle
    events -- notably the Codex CLI, which hard-fails with "stream closed before
    response.completed" without them -- accept this.

    Event order per the Responses spec:
      response.created -> response.in_progress
        -> response.output_item.added
             (text)     response.output_text.delta / .done
             (reasoning) response.reasoning_summary_text.delta / .done
             (fn call)  response.function_call_arguments.delta / .done
           response.output_item.done
      -> response.completed
    Every event carries a monotonic ``sequence_number`` (managed by SSEStream).
    """
    from anyharness.adapters.downstream.sse_renderer import SSEStream
    sse = SSEStream(request)
    await sse.prepare()

    items = resp.get("output") or []
    # response.created/in_progress advertise the response with output still empty.
    shell = {k: v for k, v in resp.items() if k != "output"}
    await sse.send_event("response.created", {"response": {**shell, "status": "in_progress", "output": []}})
    await sse.send_event("response.in_progress", {"response": {**shell, "status": "in_progress", "output": []}})

    for idx, item in enumerate(items):
        itype = item.get("type")
        await sse.send_event("response.output_item.added", {"output_index": idx, "item": item})
        item_id = item.get("id", "")

        if itype == "message":
            for cidx, part in enumerate(item.get("content") or []):
                if part.get("type") != "output_text":
                    continue
                text = part.get("text") or ""
                await sse.send_event("response.content_part.added", {
                    "item_id": item_id, "output_index": idx, "content_index": cidx,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                })
                if text:
                    await sse.send_event("response.output_text.delta", {
                        "item_id": item_id, "output_index": idx,
                        "content_index": cidx, "delta": text,
                    })
                await sse.send_event("response.output_text.done", {
                    "item_id": item_id, "output_index": idx,
                    "content_index": cidx, "text": text,
                })
                await sse.send_event("response.content_part.done", {
                    "item_id": item_id, "output_index": idx, "content_index": cidx,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                })
        elif itype == "reasoning":
            for sidx, summary in enumerate(item.get("summary") or []):
                text = summary.get("text") or ""
                if text:
                    await sse.send_event("response.reasoning_summary_text.delta", {
                        "item_id": item_id, "output_index": idx,
                        "summary_index": sidx, "delta": text,
                    })
                await sse.send_event("response.reasoning_summary_text.done", {
                    "item_id": item_id, "output_index": idx,
                    "summary_index": sidx, "text": text,
                })
        elif itype == "function_call":
            args = item.get("arguments") or ""
            if args:
                await sse.send_event("response.function_call_arguments.delta", {
                    "item_id": item_id, "output_index": idx, "delta": args,
                })
            await sse.send_event("response.function_call_arguments.done", {
                "item_id": item_id, "output_index": idx, "arguments": args,
            })

        await sse.send_event("response.output_item.done", {"output_index": idx, "item": item})

    terminal = "response.completed" if resp.get("status") == "completed" else "response.incomplete"
    await sse.send_event(terminal, {"response": resp})
    return sse.response


__all__ = [
    "ResponsesDownstream",
    "responses_output_to_blocks",
    "_translate_responses",
    "_respond_responses",
    "_responses_sse_stream",
]
