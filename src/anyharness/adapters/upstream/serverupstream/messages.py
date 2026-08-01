"""Messages server upstream: forward a /v1/messages body (verbatim or rebuilt).

Block-level: the upstream returns Anthropic content blocks (text/thinking/
tool_use carrying signature + encrypted_content), so the pipeline builds the
reply from blocks, not from parsed token output. Streaming is honoured only to
*consume* the upstream response; downstream we always feed decoded text/blocks
into the pipeline.

This module also owns the two Anthropic-messages response parsers
(``_parse_messages_json`` for non-stream, ``_consume_messages_sse`` for stream)
that the midstream ``_call_messages_upstream`` path consumes — they live here so
the caller imports them explicitly rather than reaching into the sampling tree
(fixes a latent NameError where the caller referenced them as bare names).
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import aiohttp

from anyharness.adapters.upstream.samplingupstream.core import SamplingResult
from anyharness.adapters.upstream.serverupstream.core import _DelegatingServerUpstream

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, MessagesUpStreamResponse

logger = logging.getLogger(__name__)


class MessagesUpstream(_DelegatingServerUpstream):
    """``UPSTREAM_MODE=messages``: forward a /v1/messages body verbatim (or rebuilt
    from hub messages when the downstream wire is chat/responses). Block-level."""


    async def sample(self, req: "UpStreamRequest") -> "MessagesUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session_id, inbound_auth = req.session_id, req.inbound_auth
        downstream_format = getattr(req, "downstream_format", "messages")
        turn, blocks, usage = await self._a._call_messages_upstream(
            body, session_id, translated=messages, tools_schema=tools_schema,
            inbound_auth=inbound_auth or {}, downstream_format=downstream_format,
        )
        from anyharness.adapters.types import MessagesUpStreamResponse
        return MessagesUpStreamResponse(turn=turn, content_blocks=blocks, usage=usage)


def _parse_messages_json(data: dict) -> tuple[str, str, int, int, list[dict]]:
    """Pull (text, stop_reason, input_tokens, output_tokens, content_blocks) from a non-stream JSON.

    ``content_blocks`` is the raw Anthropic content list (text/thinking/tool_use)
    so the messages-mode path can build a structured manager_message directly
    from the upstream's canonical blocks — without it, tool_calls would be lost
    (parse_model_output expects model-generation syntax, not Anthropic wire).

    Returns ``input_tokens`` from the upstream's ``usage`` (previously dropped,
    causing ``in_tok=0`` — R4 lossy fix).
    """
    content = data.get("content") if isinstance(data, dict) else None
    blocks: list[dict] = []
    if isinstance(content, list):
        blocks = [b for b in content if isinstance(b, dict)]
    elif isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    text = "".join(texts)
    stop_reason = ""
    in_tok = 0
    if isinstance(data, dict):
        stop_reason = data.get("stop_reason") or ""
        usage = data.get("usage") or {}
        in_tok = usage.get("input_tokens") if isinstance(usage, dict) else None
        out_tok = usage.get("output_tokens") if isinstance(usage, dict) else None
    else:
        out_tok = None
    in_tok = int(in_tok) if isinstance(in_tok, (int, float)) and in_tok is not None else 0
    out_tok = int(out_tok) if isinstance(out_tok, (int, float)) and out_tok is not None else 0
    from anyharness.adapters.downstream.common import block_from_dict  # local: _common imports common
    blocks = [block_from_dict(b) for b in blocks]
    return text, stop_reason or "", in_tok, out_tok, blocks


async def _consume_messages_sse(response: aiohttp.ClientResponse) -> tuple[str, str, int, int, list[dict]]:
    """Consume an Anthropic Messages SSE stream.

    Returns (text, stop_reason, in_tokens, out_tokens, content_blocks).
    ``content_blocks`` reassembles every content block from its deltas so the
    messages-mode path can recover tool_use/thinking blocks the model emitted.
    """
    blocks: dict[int, dict] = {}
    block_order: list[int] = []
    text_parts: list[str] = []
    stop_reason = ""
    in_tokens = 0
    out_tokens = 0
    async for raw in response.content:
        line = raw.decode("utf-8", errors="replace").rstrip("\n")
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            evt = json.loads(payload)
        except Exception:
            continue
        etype = evt.get("type")
        if etype == "content_block_start":
            idx = evt.get("index", 0)
            block = evt.get("content_block") or {}
            blocks[idx] = dict(block)  # {type, text?, name?, id?, input?}
            if "input" not in blocks[idx] and block.get("type") == "tool_use":
                blocks[idx]["input"] = {}  # filled by input_json_delta
            block_order.append(idx)
        elif etype == "content_block_delta":
            delta = evt.get("delta") or {}
            idx = evt.get("index", 0)
            dt = delta.get("type")
            if dt == "text_delta":
                txt = delta.get("text", "")
                text_parts.append(txt)
                if idx in blocks:
                    blocks[idx]["text"] = blocks[idx].get("text", "") + txt
            elif dt == "input_json_delta":
                frag = delta.get("partial_json", "")
                if idx in blocks:
                    blocks[idx]["_input_json"] = blocks[idx].get("_input_json", "") + frag
            elif dt == "thinking_delta":
                if idx in blocks:
                    blocks[idx]["thinking"] = blocks[idx].get("thinking", "") + delta.get("thinking", "")
            elif dt == "signature_delta":
                # Anthropic extended-thinking signature (cryptographic provenance
                # for the thinking block). Accumulate onto the thinking block so it
                # survives into the trajectory — without this the signature is
                # silently dropped and the trace loses its provenance token.
                if idx in blocks:
                    blocks[idx]["signature"] = blocks[idx].get("signature", "") + delta.get("signature", "")
        elif etype == "content_block_stop":
            idx = evt.get("index", 0)
            if idx in blocks and "_input_json" in blocks[idx]:
                raw_input = blocks[idx].pop("_input_json")
                try:
                    blocks[idx]["input"] = json.loads(raw_input) if raw_input else {}
                except (ValueError, TypeError):
                    blocks[idx]["input"] = {"_raw": raw_input}
        elif etype == "message_delta":
            delta = evt.get("delta") or {}
            if delta.get("stop_reason"):
                stop_reason = delta["stop_reason"]
            usage = evt.get("usage") or {}
            if isinstance(usage, dict) and usage.get("output_tokens") is not None:
                out_tokens = int(usage["output_tokens"])
        elif etype == "message_start":
            msg = evt.get("message") or {}
            usage = msg.get("usage") or {}
            if isinstance(usage, dict):
                if usage.get("input_tokens") is not None:
                    in_tokens = int(usage["input_tokens"])
                if usage.get("output_tokens") is not None:
                    out_tokens = int(usage["output_tokens"])
    from anyharness.adapters.downstream.common import block_from_dict  # local: _common imports common
    ordered_blocks = [block_from_dict(blocks[i]) for i in block_order if i in blocks]
    return "".join(text_parts), stop_reason, in_tokens, out_tokens, ordered_blocks


__all__ = ["MessagesUpstream", "_parse_messages_json", "_consume_messages_sse"]
