"""HTTP adapters for agent rollouts.

``MetaAdapter`` is the concrete adapter (registers /v1/messages,
/v1/chat/completions, /v1/responses); the per-protocol translate/respond logic
lives in the :mod:`anyharness.adapters.downstream` package —
:mod:`...downstream.messages`, :mod:`...downstream.chat`,
:mod:`...downstream.responses`, with shared wire-shape helpers in
:mod:`...downstream.common`. This package facade re-exports the adapter + the
commonly-used protocol functions so callers can
``from anyharness.adapters import MetaAdapter, _translate_messages`` without
reaching into the protocol submodules. The upstream call inside
BaseAdapter._run_turn is pluggable via UPSTREAM_MODE
(sglang | messages | chat | responses | mint | completions).
"""

from anyharness.adapters.downstream.common import (
    ContentBlock,
    TextBlock,
    ToolUseBlock,
    ThinkingBlock,
    RedactedThinkingBlock,
    CodeBlock,
    MediaBlock,
    ImageBlock,
    VideoBlock,
    AudioBlock,
    DocumentBlock,
    ToolMessage,
    block_from_dict,
    _build_reply_parts_from_blocks,
    _request_session_id,
    _sse_stream,
)
from anyharness.adapters.downstream.adapter import MetaAdapter
from anyharness.adapters.downstream.chat import (
    _respond_chat,
    _translate_chat,
    chat_response_to_blocks,
)
from anyharness.adapters.midstream import BaseAdapter, MultimodalProcessor
from anyharness.adapters.downstream import (
    DownstreamFormat,
    MessagesDownstream,
    ChatDownstream,
    ResponsesDownstream,
    ToolDef,
    ToolCall,
    ToolArg,
    ToolCallParam,
    ToolResult,
    tool_def_from_dict,
    tool_call_from_dict,
)
from anyharness.adapters.upstream import (
    PromptChunk,
    EncodedTextChunk,
    ImageChunk,
    ImageAssetPointerChunk,
    chunk_from_dict,
)
from anyharness.adapters.downstream.messages import (
    _build_reply_parts,
    _count_tokens,
    _fold_mid_list_system_into_user,
    _render_response,
    _render_stream,
    _strip_cache_control_scope,
    _tools_to_chat_tools,
    _translate_messages,
    chat_tools_to_anthropic_tools,
    hub_to_anthropic_messages,
)
from anyharness.adapters.downstream.responses import (
    _respond_responses,
    _responses_sse_stream,
    _translate_responses,
    responses_output_to_blocks,
)

__all__ = ["MetaAdapter", "BaseAdapter"]
