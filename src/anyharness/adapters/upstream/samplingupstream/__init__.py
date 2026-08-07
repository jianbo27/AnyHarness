"""Token-level (TITO) sampling upstreams: sglang / vllm-completions / mint / tinker.

Each backend lives in its own module (sglang.py, completions.py, mint.py,
tinker.py) sharing :mod:`.core` (Session, SamplingParams, SamplingResult, the
SamplingUpstream protocol, the _DelegatingSamplingUpstream mixin, the shared
mint/tinker tokenizer-mismatch warning, and the tinker SDK headers). This
package facade re-exports the lot so callers can import a flat name.

Distinct from :mod:`anyharness.adapters.upstream.serverupstream` (block-level:
messages/chat/responses, which return Anthropic content blocks not token ids).
"""

from anyharness.adapters.upstream.samplingupstream.core import (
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
)
from anyharness.adapters.upstream.samplingupstream.sglang import (
    SglangUpstream,
    call_sglang_generate,
    _sglang_topk_to_typed,
)
from anyharness.adapters.upstream.samplingupstream.completions import (
    CompletionsUpstream,
    call_completions,
    _completions_topk_to_typed,
)
from anyharness.adapters.upstream.samplingupstream.mint import (
    MintUpstream,
    call_mint_sample,
    _mint_get_session,
    _mint_retrieve_future,
)
from anyharness.adapters.upstream.samplingupstream.tinker import (
    TinkerUpstream,
    call_tinker_sample,
    _tinker_get_jwt,
    _tinker_get_sampling_session,
    _tinker_retrieve_future,
)

__all__ = [
    "Session",
    "SamplingParams",
    "SamplingResult",
    "SamplingUpstream",
    "_DelegatingSamplingUpstream",
    "_warn_if_tokenizer_mismatched",
    "SglangUpstream",
    "call_sglang_generate",
    "_sglang_topk_to_typed",
    "CompletionsUpstream",
    "call_completions",
    "_completions_topk_to_typed",
    "MintUpstream",
    "call_mint_sample",
    "_mint_get_session",
    "_mint_retrieve_future",
    "TinkerUpstream",
    "call_tinker_sample",
    "_tinker_get_jwt",
    "_tinker_get_sampling_session",
    "_tinker_retrieve_future",
]
