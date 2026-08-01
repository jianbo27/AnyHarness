"""Server upstream core: the block-level protocol + the adapter-delegating mixin.

A *server* upstream is block-level: it returns Anthropic-structured content
blocks (text/thinking/tool_use carrying signature + encrypted_content), not raw
token ids. This is distinct from the token-level (TITO)
:class:`~anyharness.adapters.upstream.samplingupstream.SamplingUpstream` tree
(sglang/completions/mint/tinker), which returns output token ids + logprobs.

``BaseAdapter`` is referenced only in annotations (duck-typed at runtime via
``adapter.config.*``), imported under TYPE_CHECKING to keep the runtime edge
midstream -> serverupstream (not the reverse).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from anyharness.adapters.upstream.samplingupstream.core import SamplingResult, Session

if TYPE_CHECKING:  # erase the serverupstream -> midstream runtime edge
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, UpStreamResponse


class ServerUpstream:
    """Block-level upstream: returns Anthropic-structured content blocks.

    Implementations (messages/chat/responses) return an ``UpStreamResponse``
    (IS-A SamplingResult) with ``content_blocks`` populated (text/thinking/
    tool_use blocks carrying signature + encrypted_content) and
    ``turn.output_ids=[]``. The pipeline builds the reply directly from the
    blocks via ``_reply_from_content_blocks``, preserving thinking signature +
    encrypted_content — no parse_model_output.
    """


    async def sample(self, req: "UpStreamRequest") -> "UpStreamResponse":
        """One block-level upstream turn. Takes a single UpStreamRequest carrier
        and returns an UpStreamResponse (the ServerUpStreamResponse subtree —
        IS-A SamplingResult, so the MidStreamResponse pipeline consumes it
        unchanged)."""
        raise NotImplementedError


class _DelegatingServerUpstream(ServerUpstream):
    """Base for block-level upstream impls: holds the adapter, delegates to its
    ``_call_*_upstream`` methods. Block-level (inherits from ServerUpstream)
    (block-level path with thinking signature + encrypted_content preservation)."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter


__all__ = ["ServerUpstream", "_DelegatingServerUpstream"]
