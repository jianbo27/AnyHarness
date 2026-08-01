"""Responses server upstream: native aiohttp POST to /v1/responses.

Block-level (Anthropic content blocks); no TITO token ids on this API. Returns
content_blocks the pipeline builds the reply from.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from anyharness.adapters.upstream.samplingupstream.core import SamplingResult
from anyharness.adapters.upstream.serverupstream.core import _DelegatingServerUpstream

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, ResponsesUpStreamResponse

logger = logging.getLogger(__name__)


class ResponsesUpstream(_DelegatingServerUpstream):
    """``UPSTREAM_MODE=responses``: native aiohttp POST to /v1/responses.
    Block-level; no TITO token ids on this API."""


    async def sample(self, req: "UpStreamRequest") -> "ResponsesUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id, inbound_auth = req.session, req.session_id, req.inbound_auth
        turn, blocks, usage = await self._a._call_responses_upstream(
            messages, tools_schema, body, session, session_id,
            inbound_auth=inbound_auth or {},
        )
        from anyharness.adapters.types import ResponsesUpStreamResponse
        return ResponsesUpStreamResponse(turn=turn, content_blocks=blocks, usage=usage)


__all__ = ["ResponsesUpstream"]
