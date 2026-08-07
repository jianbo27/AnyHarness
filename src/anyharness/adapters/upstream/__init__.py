"""Upstream sampling + server backends (HTTP adapters for agent rollouts).

Two protocol trees, each its own subpackage:
  * :mod:`anyharness.adapters.upstream.samplingupstream` — token-level (TITO)
    backends: sglang / vllm-completions / mint / tinker. Take raw prompt token
    ids, return output token ids + logprobs.
  * :mod:`anyharness.adapters.upstream.serverupstream` — block-level backends:
    messages / chat / responses. Return Anthropic content blocks (text/thinking/
    tool_use carrying signature + encrypted_content).

This module is a thin re-export facade: midstream, the adapters facade, and the
tests import the flat names (``from anyharness.adapters.upstream import
SamplingParams, call_mint_sample, ...``) and patch ``upstream.aiohttp`` — all of
which keep working unchanged via these re-exports. The ``call_*`` module functions
and ``aiohttp`` live in the subpackages; aiohttp is an interpreter-wide
singleton, so patching this package's ``aiohttp`` (re-exported below) reaches
the same object ``call_*`` resolves at runtime.

Split out of the former ``adapters/common.py`` monolith, then further split from
a single 1316-line ``upstream/__init__.py`` into the two per-protocol subpackages
(the backend pairs are now one file each: sglang/completions/mint/tinker and
messages/chat/responses).
"""

from __future__ import annotations

# Re-exported so tests that `monkeypatch upstream.aiohttp.ClientSession` reach
# the same interpreter-wide-singleton aiohttp the call_* functions import.
import aiohttp  # noqa: F401

from anyharness.adapters.upstream.chunks import (
    PromptChunk,
    EncodedTextChunk,
    ImageChunk,
    ImageAssetPointerChunk,
    chunk_from_dict,
)
from anyharness.adapters.upstream.samplingupstream import (
    Session,
    SamplingParams,
    SamplingResult,
    SamplingUpstream,
    _DelegatingSamplingUpstream,
    _warn_if_tokenizer_mismatched,
    _TINKER_SDK_VERSION,
    _TINKER_STAINLESS_HEADERS,
    _TINKER_JWT_REFRESH_SECS,
    _upstream_session,
    _INITIAL_RETRY_DELAY,
    _MAX_RETRY_DELAY,
    _RETRY_DELAY_RAMP,
    _retry_transient,
    _is_transient_network_error,
    _UPSTREAM_TRANSIENT_MAX_ATTEMPTS,
    UpstreamServerError,
    _raise_for_upstream_status,
    SglangUpstream,
    call_sglang_generate,
    _sglang_topk_to_typed,
    CompletionsUpstream,
    call_completions,
    _completions_topk_to_typed,
    MintUpstream,
    call_mint_sample,
    _mint_get_session,
    _mint_retrieve_future,
    TinkerUpstream,
    call_tinker_sample,
    _tinker_get_jwt,
    _tinker_get_sampling_session,
    _tinker_retrieve_future,
)
from anyharness.adapters.upstream.serverupstream import (
    ServerUpstream,
    _DelegatingServerUpstream,
    MessagesUpstream,
    _parse_messages_json,
    _consume_messages_sse,
    ChatUpstream,
    _nest_tools,
    ResponsesUpstream,
)
