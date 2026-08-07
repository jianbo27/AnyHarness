"""Sampling upstream core: shared types, the token-level protocol, and the
adapter-delegating mixin shared by the per-backend files (sglang/completions/
mint/tinker).

A *sampling* upstream is token-level (TITO): it takes raw prompt token ids and
returns output token ids + logprobs. This is distinct from the block-level
:class:`~anyharness.adapters.upstream.serverupstream.ServerUpstream` tree
(messages/chat/responses), which returns Anthropic content blocks.

``BaseAdapter`` is referenced only in annotations (duck-typed at runtime via
``adapter.config.*``/``adapter._mint_state``), imported under TYPE_CHECKING to
keep the runtime edge midstream -> samplingupstream (not the reverse).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from anyharness.trajectory import TopkLogprobs, TurnRecord

if TYPE_CHECKING:  # erase the samplingupstream -> midstream runtime edge
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, UpStreamResponse

logger = logging.getLogger(__name__)


class Session(BaseModel):
    """Per-sid adapter state: sampling defaults and context budget.

    Trajectory state lives in the shared TrajectoryManager (BaseAdapter.manager),
    not here.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    sampling_defaults: dict = {}
    max_context_tokens: int = 0


class SamplingParams(BaseModel):
    """Sampling parameters parsed once from the request body + session defaults.

    A neutral representation each upstream reads to build its wire-specific
    sampling payload (sglang adds detokenize knobs; completions/mint drop
    them; chat/responses forward temperature/top_p/stop — a fix, previously
    dropped). Replaces the sglang-shaped ``_sampling_params`` dict.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    temperature: float | None = None
    max_tokens: int = 4096
    top_p: float | None = None
    top_k: int | None = None
    stop: list | str | None = None
    seed: int | None = None

    @classmethod
    def from_body(
        cls,
        body: dict,
        session: "Session",
        *,
        max_token_keys: tuple[str, ...],
        stop_keys: tuple[str, ...],
    ) -> "SamplingParams":
        """Parse from body, merging session.sampling_defaults (verbatim from the
        old ``_sampling_params``: defaults underwrite, body overrides)."""
        sp = cls()
        # session defaults underwrite everything
        defaults = session.sampling_defaults or {}
        sp.temperature = defaults.get("temperature")
        sp.max_tokens = defaults.get("max_new_tokens", sp.max_tokens)
        sp.top_p = defaults.get("top_p")
        sp.top_k = defaults.get("top_k")
        sp.stop = defaults.get("stop")
        sp.seed = defaults.get("seed")
        # body overrides
        for key in max_token_keys:
            if body.get(key) is not None:
                sp.max_tokens = min(int(sp.max_tokens), int(body[key]))
                break
        if "temperature" in body:
            sp.temperature = body["temperature"]
        if "top_p" in body:
            sp.top_p = body["top_p"]
        if "top_k" in body:
            sp.top_k = body["top_k"]
        for key in stop_keys:
            if body.get(key):
                sp.stop = body[key]
                break
        return sp

    def to_sglang(self) -> dict[str, Any]:
        """sglang /generate sampling_params: max_tokens -> max_new_tokens +
        the detokenize knobs AnyHarness relies on (no_stop_trim keeps stop
        tokens in the captured sequence)."""
        sp: dict[str, Any] = {
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "no_stop_trim": True,
            "max_new_tokens": int(self.max_tokens),
        }
        if self.temperature is not None:
            sp["temperature"] = self.temperature
        if self.top_p is not None:
            sp["top_p"] = self.top_p
        if self.top_k is not None:
            sp["top_k"] = self.top_k
        if self.stop is not None:
            sp["stop"] = self.stop
        if self.seed is not None:
            sp["seed"] = self.seed
        return sp

    def _to_openai_like(self) -> dict[str, Any]:
        """max_tokens + temperature/top_p/top_k/stop/seed — the OpenAI-shaped
        payload mint/tinker/completions all accept (to_mint/to_completions are
        byte-identical; this is the shared body)."""
        sp: dict[str, Any] = {"max_tokens": int(self.max_tokens)}
        for k in ("temperature", "top_p", "top_k", "stop", "seed"):
            v = getattr(self, k)
            if v is not None:
                sp[k] = v
        return sp

    def to_completions(self) -> dict[str, Any]:
        """vLLM /v1/completions: the OpenAI-shaped sampling payload."""
        return self._to_openai_like()

    def to_mint(self) -> dict[str, Any]:
        """Mint asample SamplingParams: the OpenAI-shaped payload (the TM/Mint
        gateway accepts the same fields). ``to_tinker`` was this verbatim —
        dropped; tinker now calls ``to_mint`` directly."""
        return self._to_openai_like()

    def to_chat(self) -> dict[str, Any]:
        """OpenAI /v1/chat/completions sampling: the OpenAI-shaped payload +
        forward seed (was silently dropped before — chat hand-forwarded only
        up to ``stop``). max_tokens stays ``max_tokens`` (chat wire name)."""
        return self._to_openai_like()

    def to_responses(self) -> dict[str, Any]:
        """OpenAI /v1/responses sampling: same as chat but max_tokens is renamed
        to ``max_output_tokens`` (the Responses API name). Forwards seed (was
        dropped)."""
        sp = self._to_openai_like()
        sp["max_output_tokens"] = sp.pop("max_tokens")
        return sp

    @classmethod
    def for_turn(
        cls,
        prompt_ids: list[int],
        body: dict,
        session: "Session",
        adapter: "BaseAdapter",
    ) -> tuple["SamplingParams", bool]:
        """Build the SamplingParams for one upstream turn, centralizing the
        from_body parse + context-budget clamp that every call_* backend repeats.

        Returns ``(sp, over_budget)``: ``sp`` is the parsed SamplingParams with
        ``max_tokens`` clamped to the remaining context budget; ``over_budget`` is
        True when the prompt already exceeds ``session.max_context_tokens`` (the
        caller short-circuits with an empty length-finished TurnRecord in that
        case — the return *shape* differs per backend, so this method flags the
        condition rather than building the record).
        """
        sp = cls.from_body(
            body, session,
            max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys,
        )
        over_budget = False
        if session.max_context_tokens > 0:
            remaining_context = session.max_context_tokens - len(prompt_ids)
            if remaining_context <= 0:
                over_budget = True
            else:
                sp.max_tokens = min(int(sp.max_tokens), remaining_context)
        return sp, over_budget


class SamplingResult(BaseModel):
    """One upstream turn. Exactly one of (content_blocks | token-level ids) is
    meaningful; the consumer branches on ``content_blocks``, not on a mode string.

    Block-level backends (messages/chat/responses) set ``content_blocks`` and leave
    ``turn.output_ids`` empty; token-level backends (sglang/mint) leave
    ``content_blocks`` None and populate ``turn.output_ids``/``output_log_probs``.
    ``top_logprobs`` carries the per-turn top-k (sglang only), carried by value
    on the response (no side-channel).

    The list/dict-typed fields are typed ``Any`` deliberately: pydantic v2
    deep-copies ``list``/``dict`` fields during validation, which would break
    the reference-passthrough contract
    (``mid.content_blocks is result.content_blocks``) — ``Any`` keeps the exact
    object the caller handed in. ``__setattr__`` is overridden to raise
    ``AttributeError`` (not pydantic's ``ValidationError``) so the frozen-
    assignment tests on the ``_BaseUpStreamResponse`` subclasses keep matching.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    turn: TurnRecord
    content_blocks: Any = None
    top_logprobs: Any = None
    # Upstream-reported token counts (None = token-level backend, or upstream
    # omitted usage; caller falls back to len(prompt_ids)/len(turn.output_ids)).
    # Keys: input_tokens, output_tokens.
    usage: Any = None

    def __setattr__(self, name: str, value: Any) -> None:
        # Frozen: surface the same AttributeError the dataclass raised (not
        # pydantic's ValidationError) so the read-only-view assignment tests
        # on _BaseUpStreamResponse (output_ids = ...) keep passing.
        raise AttributeError(
            f"{type(self).__name__} is frozen; cannot assign field {name!r}"
        )


class SamplingUpstream:
    """Token-level upstream: samples raw token ids + logprobs.

    Implementations (sglang/completions/mint) return ``SamplingResult`` with
    ``turn.output_ids`` populated (real TITO token ids) and ``content_blocks=None``.
    The pipeline decodes the ids → ``parse_model_output`` → ``_build_reply``.
    No thinking signature (the raw text doesn't carry cryptographic provenance —
    that only exists in Anthropic content blocks returned by ServerUpstream).
    """


    async def sample(self, req: "UpStreamRequest") -> "UpStreamResponse":
        """One upstream turn. Takes a single UpStreamRequest carrier (messages,
        tools_schema, body, session, session_id, inbound_auth — MidStreamRequest
        satisfies this and adds prompt_ids/downstream_format) and returns an
        UpStreamResponse (IS-A SamplingResult, so the MidStreamResponse pipeline
        consumes it unchanged)."""
        raise NotImplementedError


class _DelegatingSamplingUpstream(SamplingUpstream):
    """Base for token-level upstream impls: holds the adapter, delegates to its
    ``call_*`` module functions. Token-level (inherits from SamplingUpstream)."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter


# mint/tinker share this: both render the chat template locally, so a tokenizer
# from a different family yields a prompt the server misreads. Module-level set
# dedups the warning across turns.
_mint_mismatch_warned: set[str] = set()


def _warn_if_tokenizer_mismatched(adapter: "BaseAdapter", session_id: str | None) -> None:
    """Warn once when the local tokenizer looks unrelated to the served model.

    mint/tinker mode renders the chat template locally, so a tokenizer from a
    different model family silently produces a prompt the server never expects —
    the symptom is the model echoing the prompt back rather than answering it,
    which is easy to mistake for a bad checkpoint. Only a heuristic (the served
    name is free-form), so this warns rather than raises.
    """
    served = adapter.config.mint.base_model or ""
    tok = getattr(adapter, "tokenizer", None)
    local = str(getattr(tok, "name_or_path", "") or "")
    if not served or not local:
        return
    key = f"{local}->{served}"
    if key in _mint_mismatch_warned:
        return

    def _family(name: str) -> str:
        """Leading alphabetic run of the model name: Qwen3.6-35B-A3B -> "qwen"."""
        leaf = name.rstrip("/").split("/")[-1].lower()
        return "".join(itertools.takewhile(str.isalpha, leaf))

    if _family(local) != _family(served):
        _mint_mismatch_warned.add(key)
        adapter.logger.warning(
            "[%s] sid=%s local tokenizer %r may not match served model %r; mint "
            "mode renders the chat template locally, so a mismatch yields prompts "
            "the server misreads (often echoing the prompt back). Point MODEL_PATH "
            "at the served model's tokenizer.",
            adapter.log_prefix, session_id, local, served,
        )


# Stainless headers + SDK version the tinker/mint gateway expects (captured from
# the official SDK 0.24.0's actual request; notably it does NOT send
# x-stainless-lang). Shared by mint.py (create_session sdk_version) and tinker.py
# (full header set + JWT refresh).
_TINKER_SDK_VERSION = "0.24.0"
_TINKER_STAINLESS_HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "user-agent": f"AsyncTinker/Python {_TINKER_SDK_VERSION}",
    "x-stainless-package-version": _TINKER_SDK_VERSION,
    "x-stainless-os": "Linux",
    "x-stainless-arch": "x64",
    "x-stainless-runtime": "CPython",
    "x-stainless-runtime-version": "3.14.5",
    "x-stainless-async": "async:asyncio",
}
# Refresh the JWT well inside its ~60min TTL to avoid a race at the boundary.
_TINKER_JWT_REFRESH_SECS = 3000  # 50min

# Retry/backoff constants shared by mint + tinker retrieve_future polling.
# Were copy-pasted in both backends; centralizing here so changes are one-edit.
_INITIAL_RETRY_DELAY = 0.5  # seconds
_MAX_RETRY_DELAY = 5.0       # seconds
_RETRY_DELAY_RAMP = 1.5      # delay *= ramp each iteration, capped at max

# cap on transient-retry attempts across all upstream POSTs. A flaky/shared
# node (e.g. an AReaL-MinT test backend that goes 000 for tens of seconds then
# recovers) should not turn a single turn into an unbounded retry storm; this
# bounds it so a genuinely-down node surfaces as an error within the turn
# budget rather than looping forever. 8 attempts at the ramp above = ~13s of
# backoff worst case, well under the per-turn retrieve_timeout.
_UPSTREAM_TRANSIENT_MAX_ATTEMPTS = 8


class UpstreamServerError(RuntimeError):
    """An upstream HTTP 5xx — the gateway is up but the backend (e.g. an
    AReaL-MinT sampling server) is intermittently crashing/overloaded.

    Distinct from a plain RuntimeError (raised on 4xx — the server's verdict,
    retrying won't help): a 5xx is often a transient backend blip that a retry
    rides out, so ``_is_transient_network_error`` classifies this as transient
    and ``_retry_transient`` retries it. The 6 per-mode paths raise this on
    ``>=500`` (and a RuntimeError on 4xx), so the retry loop can tell them
    apart.
    """

    def __init__(self, label: str, status: int, detail: str) -> None:
        super().__init__(f"{label} {status}: {detail}")
        self.status = status
        self.label = label


def _raise_for_upstream_status(label: str, status: int, detail: str) -> "None":
    """Raise the right error for an upstream HTTP >=400 status.

    ``>=500`` -> :class:`UpstreamServerError` (transient — the backend is up but
    intermittently failing/overloaded; the retry loop rides it out). ``4xx`` ->
    plain ``RuntimeError`` (the server's verdict — retrying a 400/401/404 won't
    change the outcome). ``label`` (e.g. ``"mint asample"``) prefixes the
    message so the source is identifiable. Message format ``"{label} {status}: {detail}"``
    matches the pre-5xx-retry shape so existing test assertions hold.
    """
    if status >= 500:
        raise UpstreamServerError(label, status, detail[:400])
    raise RuntimeError(f"{label} {status}: {detail[:400]}")


def _is_transient_network_error(exc: BaseException) -> bool:
    """True for network-level transient errors worth retrying: a flaky or
    briefly-down upstream node returns these (connection refused / reset /
    DNS / read timeout), distinct from a real HTTP error (>=400 -> RuntimeError
    raised by the per-mode paths, which is NOT retried — it carries the server's
    verdict, not a transient outage).

    aiohttp.ClientError covers ClientConnectorError (node down -> 000),
    ServerDisconnectedError, ClientOSError (the [WinError 64] tunnel-drop
    case). asyncio.TimeoutError covers a hung read. OSError is the base of
    ConnectionResetError and the WinError variants that surface before aiohttp
    wraps them. UpstreamServerError covers an HTTP 5xx (gateway up, backend
    intermittently crashing/overloaded) — the AReaL-MinT flaky-node case.
    """
    if isinstance(exc, UpstreamServerError):
        return True
    import aiohttp
    if isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError, OSError)):
        return True
    # A plain RuntimeError is raised by the paths on 4xx statuses — NOT
    # transient (the server's verdict; retrying won't change a 400/401/404).
    return False


async def _retry_transient(
    fn,
    *,
    label: str,
    adapter: "BaseAdapter | None",
    session_id: str | None,
    max_attempts: int = _UPSTREAM_TRANSIENT_MAX_ATTEMPTS,
) -> Any:
    """Call ``fn()`` (an async zero-arg callable doing one upstream POST +
    parse). On a transient network error (``_is_transient_network_error``),
    back off (``_INITIAL_RETRY_DELAY``..``_MAX_RETRY_DELAY`` ramp) and retry up
    to ``max_attempts``; a non-transient error (RuntimeError on >=400, or
    CancelledError) propagates immediately so the caller / client sees the real
    failure rather than a masked retry-exhausted error.

    Used by the per-mode ``_call_*_upstream`` paths (messages/chat/responses/
    completions/mint/tinker) so a briefly-down upstream node does not 500 the
    whole agent turn — the adapter rides out the outage and resumes once the
    node recovers. ``fn`` must be idempotent to re-run: sampling is read-only
    (no side effects on the upstream), and mint/tinker's seq_id is claimed
    once before the retry-wrapped POST so a retry reuses the same seq_id (no
    gap in the tinker protocol's sequence contract).
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    delay = _INITIAL_RETRY_DELAY
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 — classified below
            if not _is_transient_network_error(exc):
                raise
            last_exc = exc
            if attempt >= max_attempts:
                break
            if adapter is not None:
                adapter.logger.warning(
                    "[%s] sid=%s %s transient upstream error (attempt %d/%d): %s; retrying in %.1fs",
                    getattr(adapter, "log_prefix", "adapter"), session_id, label,
                    attempt, max_attempts, type(exc).__name__, delay,
                )
            await asyncio.sleep(delay)
            delay = min(delay * _RETRY_DELAY_RAMP, _MAX_RETRY_DELAY)
    assert last_exc is not None
    raise last_exc


def _upstream_session(retrieve_timeout: float) -> "aiohttp.ClientSession":
    """Build an aiohttp ClientSession with the unified timeout pattern.

    All upstream HTTP calls (sglang/completions/mint/tinker/chat/responses/messages)
    used the same ``ClientTimeout(total=None, sock_read=cfg.retrieve_timeout)``
    pattern — copy-pasted 8 times. This is the one factory; the two outliers (the
    tokenize-fallback session that had NO timeout — a latent hang bug; the abort
    session with a hardcoded 5s) are handled by their callers.
    """
    import aiohttp
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_read=retrieve_timeout)
    )


__all__ = [
    "Session",
    "SamplingParams",
    "SamplingResult",
    "SamplingUpstream",
    "_DelegatingSamplingUpstream",
    "_SamplingSessionUpstream",
    "_warn_if_tokenizer_mismatched",
    "_TINKER_SDK_VERSION",
    "_TINKER_STAINLESS_HEADERS",
    "_TINKER_JWT_REFRESH_SECS",
    "_retry_transient",
    "_is_transient_network_error",
    "UpstreamServerError",
    "_raise_for_upstream_status",
]


# ===========================================================================
# _SamplingSessionUpstream — shared base for mint + tinker (the asample twins)
# ===========================================================================


def _decode_sequences(data: dict, adapter: "BaseAdapter", session_id: str | None,
                      label: str) -> tuple[list[int], list[float], str]:
    """Parse the asample retrieve_future response: sequences[0] →
    (output_ids, output_log_probs, finish_reason). Drops logprobs on a
    length mismatch (the server pairs them; a mismatch is a shape change
    we should not paper over). Was a 2-way verbatim copy in mint.py +
    tinker.py.

    Returns ``(output_ids, output_log_probs, finish_reason)``.
    """
    seqs = data.get("sequences") or []
    if not seqs:
        raise RuntimeError(f"{label} future had no sequences: {str(data)[:200]}")
    seq = seqs[0]
    output_ids = [int(t) for t in (seq.get("tokens") or [])]
    output_log_probs = [float(x) for x in (seq.get("logprobs") or [])]
    if output_log_probs and len(output_log_probs) != len(output_ids):
        adapter.logger.warning(
            "[%s] sid=%s %s tokens (%d) != logprobs (%d); dropping logprobs",
            adapter.log_prefix, session_id, label,
            len(output_ids), len(output_log_probs),
        )
        output_log_probs = []
    finish = {"length": "length", "stop": "stop", "abort": "abort"}.get(
        seq.get("stop_reason") or "stop", seq.get("stop_reason") or "stop"
    )
    return output_ids, output_log_probs, finish


def _build_asample_payload(prompt_ids: list[int], sp: "SamplingParams", ssid: str,
                           seq_id: int, cfg: Any, *, chunks: list | None = None) -> dict[str, Any]:
    """Build the asample POST body shared by mint + tinker.

    Both send the same payload shape (num_samples/prompt.chunks/sampling_params/
    sampling_session_id/seq_id/prompt_logprobs/topk_prompt_logprobs/type).
    Was a 2-way verbatim copy differing only by the enclosing function.
    """
    from anyharness.adapters.upstream.chunks import EncodedTextChunk
    return {
        "num_samples": 1,
        "prompt": {"chunks": chunks or [EncodedTextChunk.from_tokens(prompt_ids)]},
        "sampling_params": sp.to_mint(),
        "sampling_session_id": ssid,
        "seq_id": seq_id,
        "prompt_logprobs": cfg.capture_logprobs,
        "topk_prompt_logprobs": cfg.capture_prompt_topk if cfg.capture_logprobs else 0,
        "type": "sample",
    }


def _check_over_budget(prompt_ids: list[int], session: "Session", sp: "SamplingParams",
                       body: dict, adapter: "BaseAdapter", session_id: str | None,
                       ) -> "SamplingParams | None":
    """Run the for_turn parse + over_budget check. Returns None if over budget
    (after logging the warning); returns the parsed SamplingParams if OK.
    Was a 4-way copy-pasted block (sglang/completions/mint/tinker).
    """
    sp2, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    if over_budget:
        adapter.logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return None
    return sp2


def _build_sampling_session_body(session_id: str, cfg_state: dict) -> dict[str, Any]:
    """Build the create_sampling_session POST body. model_id (training step)
    wins when set; else base_model (served base). Was a 2-way copy in
    _mint_get_session + _tinker_get_sampling_session.
    """
    body: dict[str, Any] = {
        "session_id": session_id, "sampling_session_seq_id": 0,
        "type": "create_sampling_session",
    }
    if cfg_state.get("model_id"):
        body["model_id"] = cfg_state["model_id"]
    else:
        body["base_model"] = cfg_state.get("base_model") or ""
    return body
