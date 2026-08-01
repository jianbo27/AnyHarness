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

logger = logging.getLogger(__name__)


class ResponsesUpstream(_DelegatingServerUpstream):
    """``UPSTREAM_MODE=responses``: native aiohttp POST to /v1/responses.
    Block-level; no TITO token ids on this API."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        turn = await self._a._call_responses_upstream(
            messages, tools_schema, body, session, session_id,
            inbound_auth=inbound_auth or {},
        )
        return SamplingResult(turn=turn, content_blocks=self._a._last_content_blocks,
                               usage=self._a._last_usage)


__all__ = ["ResponsesUpstream"]
