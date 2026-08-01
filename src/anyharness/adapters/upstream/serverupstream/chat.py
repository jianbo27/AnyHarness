"""Chat server upstream: native aiohttp POST to /v1/chat/completions.

Message-level (text blocks only, no token ids/logprobs) — block-level in the
:class:`ServerUpstream` sense: returns content_blocks the pipeline builds the
reply from. The Responses-API flat tool shape is normalized to the nested
chat-completions shape here (``_nest_tools``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from anyharness.adapters.upstream.samplingupstream.core import SamplingResult
from anyharness.adapters.upstream.serverupstream.core import _DelegatingServerUpstream

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, ChatUpStreamResponse

logger = logging.getLogger(__name__)


def _nest_tools(tools: list[dict] | None) -> list[dict] | None:
    """Wrap flat Responses-API tools ({type,name,parameters}) into the nested
    chat-completions shape ({type,function:{name,parameters}}) the chat upstream
    (litellm/vLLM) requires. Already-nested tools pass through unchanged."""
    if not tools:
        return tools
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if "function" in t:
            out.append(t)
            continue
        if t.get("type") == "function" and t.get("name"):
            out.append({"type": "function", "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters") or t.get("input_schema") or {"type": "object", "properties": {}},
            }})
        else:
            out.append(t)
    return out or None


class ChatUpstream(_DelegatingServerUpstream):
    """``UPSTREAM_MODE=chat``: native aiohttp POST to /v1/chat/completions.
    Message-level (text blocks only, no token ids/logprobs)."""


    async def sample(self, req: "UpStreamRequest") -> "ChatUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id, inbound_auth = req.session, req.session_id, req.inbound_auth
        # The Responses API uses FLAT tool shape ({type:function, name, parameters});
        # the chat upstream (OpenAI/vLLM) needs NESTED ({type:function,
        # function:{name,parameters}}). Normalize once here.
        tools_schema = _nest_tools(tools_schema)
        # Chat is message-level only: the upstream returns text/tool_use blocks,
        # no token ids or logprobs (token-level data comes from sglang /
        # vllm-slash-completions / mint). Both tool-free and tool-call-replay
        # turns go through the single native HTTP path.
        turn, blocks, usage = await self._a._call_chat_upstream(
            messages, tools_schema, body, session, session_id,
            inbound_auth=inbound_auth or {},
        )
        from anyharness.adapters.types import ChatUpStreamResponse
        return ChatUpStreamResponse(turn=turn, content_blocks=blocks, usage=usage)


__all__ = ["ChatUpstream", "_nest_tools"]
