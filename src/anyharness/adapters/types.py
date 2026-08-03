"""Data-carrier types for the adapter pipeline.

These six type families make the data exchange between the four pipeline stages
explicit and typed, so lossy conversions surface at the type layer instead of
slipping through as bare dicts:

    body (dict)
      -> DownStreamRequest          (the inbound wire body + its format tag)
      -> [downstream.translate]
      -> MidStreamRequest           (hub messages, tools, prompt_ids, auth)
      -> [upstream.sample]
      -> MidStreamResponse          (turn record + content blocks / usage)
      -> UpStreamResponse           (the per-backend output shape, see below)
      -> [downstream.respond]
      -> DownStreamResponse         (reply + token counts + stream flag)

``MidStreamResponse`` is deliberately a *separate* type from
``UpStreamResponse``: the former is what the shared pipeline consumes (turn +
content_blocks + usage, i.e. the :class:`~anyharness.adapters.upstream.SamplingResult`
shape), the latter is the per-backend output contract (ids + logprobs +
content_blocks + usage + finish_reason). They are not aliases of
:class:`~anyharness.adapters.upstream.SamplingResult`; the existing carrier is
reused unchanged (tests construct it directly and call ``sample()`` by
position), and these types wrap/annotate the pipeline boundary.

Design notes
------------
* ``DownStreamRequest`` / ``DownStreamResponse`` / ``UpStreamRequest`` /
  ``UpStreamResponse`` are ``Protocol`` (structural): the concrete downstream
  and upstream objects already satisfy them, so adopting them is zero-diff at
  the call sites.
* ``MidStreamRequest`` / ``MidStreamResponse`` are concrete dataclasses: there is
  exactly one mid-stream shape, so a single concrete type beats a one-impl
  protocol.
* The ``translate`` / ``respond`` / ``to_*_payload`` methods are *part of the
  protocol's shape*, not duplicated logic: a ``DownStreamRequest`` carries the
  downstream object that already owns ``translate``/``respond``, so the method
  delegates. This keeps behaviour byte-identical (the contract is delegation,
  not a re-implementation).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from anyharness.trajectory import TurnRecord
from anyharness.adapters.upstream.samplingupstream.core import SamplingResult

if TYPE_CHECKING:  # avoid a runtime cycle: types <-> upstream
    from aiohttp import web

__all__ = [
    "DownStreamRequest",
    "MessagesDownStreamRequest",
    "ChatDownStreamRequest",
    "ResponsesDownStreamRequest",
    "DownStreamResponse",
    "MessagesDownStreamResponse",
    "ChatDownStreamResponse",
    "ResponsesDownStreamResponse",
    "MidStreamRequest",
    "MidStreamResponse",
    "UpStreamRequest",
    "MessagesUpStreamRequest",
    "ChatUpStreamRequest",
    "ResponsesUpStreamRequest",
    "SglangUpStreamRequest",
    "MintUpStreamRequest",
    "TinkerUpStreamRequest",
    "CompletionsUpStreamRequest",
    "UpStreamResponse",
    "MessagesUpStreamResponse",
    "ChatUpStreamResponse",
    "ResponsesUpStreamResponse",
    "SglangUpStreamResponse",
    "MintUpStreamResponse",
    "TinkerUpStreamResponse",
    "CompletionsUpStreamResponse",
]


# ===========================================================================
# Downstream (inbound) wire-format request
# ===========================================================================


@runtime_checkable
class DownStreamRequest(Protocol):
    """The inbound wire body plus its format tag.

    Wraps the raw parsed ``body`` and the :class:`DownstreamFormat` object that
    owns this wire's ``translate``/``respond``. ``translate`` delegates to that
    object so the translation logic lives in exactly one place (the per-protocol
    module) and stays byte-identical.
    """

    body: dict
    format: str

    def translate(self) -> tuple[list[dict], list[dict] | None]: ...

    @property
    def downstream(self) -> Any: ...


class MessagesDownStreamRequest:
    """``/v1/messages`` inbound body (Anthropic wire)."""

    format = "messages"

    def __init__(self, body: dict, downstream: Any) -> None:
        self.body = body
        self._downstream = downstream

    @property
    def downstream(self) -> Any:
        return self._downstream

    def translate(self) -> tuple[list[dict], list[dict] | None]:
        return self._downstream.translate(self.body)


class ChatDownStreamRequest:
    """``/v1/chat/completions`` inbound body (OpenAI chat wire)."""

    format = "chat"

    def __init__(self, body: dict, downstream: Any) -> None:
        self.body = body
        self._downstream = downstream

    @property
    def downstream(self) -> Any:
        return self._downstream

    def translate(self) -> tuple[list[dict], list[dict] | None]:
        return self._downstream.translate(self.body)


class ResponsesDownStreamRequest:
    """``/v1/responses`` inbound body (OpenAI Responses wire)."""

    format = "responses"

    def __init__(self, body: dict, downstream: Any) -> None:
        self.body = body
        self._downstream = downstream

    @property
    def downstream(self) -> Any:
        return self._downstream

    def translate(self) -> tuple[list[dict], list[dict] | None]:
        return self._downstream.translate(self.body)


def make_downstream_request(
    downstream: Any, body: dict
) -> DownStreamRequest:
    """Build the right ``DownStreamRequest`` subclass for ``downstream``.

    Single ``isinstance`` dispatch at the request boundary — the only place the
    pipeline reads a format tag — mirroring the previous local. Kept here so
    ``_run_turn`` stays free of format branching.
    """
    # Lazy import: the impl classes live in anyharness.adapters.downstream.
    from anyharness.adapters.downstream import MessagesDownstream, ChatDownstream

    if isinstance(downstream, MessagesDownstream):
        return MessagesDownStreamRequest(body, downstream)
    if isinstance(downstream, ChatDownstream):
        return ChatDownStreamRequest(body, downstream)
    return ResponsesDownStreamRequest(body, downstream)


# ===========================================================================
# Downstream (outbound) wire-format response
# ===========================================================================


@runtime_checkable
class DownStreamResponse(Protocol):
    """The outbound reply plus the token counts and stream flag the wire
    renderer needs. ``render`` delegates to the downstream object's
    ``respond`` (single source of truth)."""

    reply: Any  # Reply
    in_tok: int
    out_tok: int
    stream: bool

    async def render(
        self, request: "web.Request", body: dict
    ) -> "web.StreamResponse": ...

    @property
    def downstream(self) -> Any: ...


class _BaseDownStreamResponse:
    """Shared carrier for the three downstream responses (delegation only)."""

    def __init__(
        self,
        downstream: Any,
        reply: Any,
        in_tok: int,
        out_tok: int,
        stream: bool,
    ) -> None:
        self._downstream = downstream
        self.reply = reply
        self.in_tok = in_tok
        self.out_tok = out_tok
        self.stream = stream

    @property
    def downstream(self) -> Any:
        return self._downstream

    async def render(
        self, request: "web.Request", body: dict
    ) -> "web.StreamResponse":
        return await self._downstream.respond(
            request, body, self.reply, self.in_tok, self.out_tok, self.stream
        )


class MessagesDownStreamResponse(_BaseDownStreamResponse):
    """Outbound reply for ``/v1/messages`` (Anthropic wire)."""

    format = "messages"


class ChatDownStreamResponse(_BaseDownStreamResponse):
    """Outbound reply for ``/v1/chat/completions`` (OpenAI chat wire)."""

    format = "chat"


class ResponsesDownStreamResponse(_BaseDownStreamResponse):
    """Outbound reply for ``/v1/responses`` (OpenAI Responses wire)."""

    format = "responses"


# ===========================================================================
# Mid-stream: the single concrete request/response pair the pipeline threads
# between downstream.translate and upstream.sample.
# ===========================================================================


class MidStreamRequest(BaseModel):
    """Everything the upstream needs for one turn, gathered from the downstream
    translate + the request headers. Replaces the loose ``(translated,
    tools_schema, body, prompt_ids, inbound_auth, downstream_format)`` locals
    that ``_run_turn`` threaded into ``_call_upstream``.

    IS-A :class:`UpStreamRequest`: exposes ``messages`` (alias of ``translated``)
    + ``session``/``session_id`` so it satisfies the UpStreamRequest Protocol and
    can be handed to ``sample(req)`` whole. ``prompt_ids``/``downstream_format``
    are extras the Protocol permits (runtime_checkable never forbids extras)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    translated: list[dict]
    tools_schema: list[dict] | None
    body: dict
    prompt_ids: list[int]
    inbound_auth: dict
    downstream_format: str
    # Carried on the request so sample(req) has the session budget + id without a
    # second positional arg. Defaults keep the legacy constructor call sites
    # (which don't pass these) working until S3 rewires them.
    session: Any = None
    session_id: str | None = None

    @property
    def messages(self) -> list[dict]:
        """UpStreamRequest Protocol names this ``messages``; we keep ``translated``
        as the stored field (rename would ripple through _call_upstream/_run_turn),
        so alias it here."""
        return self.translated


class MidStreamResponse(BaseModel):
    """One upstream turn's outcome as the shared pipeline consumes it.

    Deliberately *not* ``UpStreamResponse``: this carries exactly what
    ``_run_turn`` reads (turn + content_blocks + usage + top_logprobs) — the
    :class:`~anyharness.adapters.upstream.SamplingResult` shape — whereas
    ``UpStreamResponse`` is the per-backend output contract (ids + logprobs).
    Built from a ``SamplingResult`` via :meth:`from_result`.

    The list/dict fields are ``Any``-typed so pydantic does not deep-copy the
    caller's blocks list — :meth:`from_result` passes ``content_blocks`` by
    reference (``mid.content_blocks is result.content_blocks``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    turn: TurnRecord
    content_blocks: Any = None
    top_logprobs: Any = None
    usage: Any = None

    @classmethod
    def from_result(cls, result: "SamplingResult") -> "MidStreamResponse":
        """Adapt a ``SamplingResult`` (the upstream carrier) to the pipeline
        shape — a field-for-field copy, no transformation."""
        return cls(
            turn=result.turn,
            content_blocks=result.content_blocks,
            top_logprobs=result.top_logprobs,
            usage=result.usage,
        )


# ===========================================================================
# Upstream (outbound) request — per-backend
# ===========================================================================


@runtime_checkable
class UpStreamRequest(Protocol):
    """The arguments handed to one upstream backend's ``sample``. One subclass
    per upstream; the concrete backends already accept these by position, so the
    protocol documents the contract without forcing a call-site change."""

    messages: list[dict]
    tools_schema: list[dict] | None
    body: dict
    session: Any
    session_id: str | None
    inbound_auth: dict


class _BaseUpStreamRequest:
    """Shared carrier for all upstream requests."""

    def __init__(
        self,
        messages: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: Any,
        session_id: str | None,
        inbound_auth: dict,
    ) -> None:
        self.messages = messages
        self.tools_schema = tools_schema
        self.body = body
        self.session = session
        self.session_id = session_id
        self.inbound_auth = inbound_auth


# --- ServerUpStreamRequest: block-level, no TITO, supports encrypted thinking ---
class ServerUpStreamRequest(_BaseUpStreamRequest):
    """Base for block-level upstreams (messages/chat/responses).

    No TITO token ids / logprobs (the upstream returns structured content blocks).
    Supports encrypted thinking blocks (signature + encrypted_content).
    """


class MessagesUpStreamRequest(ServerUpStreamRequest):
    """``UPSTREAM_MODE=messages``: forward a /v1/messages body (verbatim or
    rebuilt from hub messages). Block-level."""

    mode = "messages"


class ChatUpStreamRequest(ServerUpStreamRequest):
    """``UPSTREAM_MODE=chat``: native /v1/chat/completions. Message-level."""

    mode = "chat"


class ResponsesUpStreamRequest(ServerUpStreamRequest):
    """``UPSTREAM_MODE=responses``: native /v1/responses. Block-level."""

    mode = "responses"


# --- SamplingUpStreamRequest: token-level, TITO + logprobs, no encrypted thinking ---
class SamplingUpStreamRequest(_BaseUpStreamRequest):
    """Base for token-level upstreams (sglang/completions/mint).

    TITO: prompt is token ids (server uses verbatim), output_ids + logprobs
    come from the server's own sampling. No encrypted thinking blocks (the raw
    text doesn't carry cryptographic provenance).
    """


class SglangUpStreamRequest(SamplingUpStreamRequest):
    """``UPSTREAM_MODE=sglang-slash-generate``: native /generate with
    return_logprob. Token-level."""

    mode = "sglang-slash-generate"


class MintUpStreamRequest(SamplingUpStreamRequest):
    """``UPSTREAM_MODE=mint-slash-asample``: native asample + retrieve_future.
    Token-in token-out."""

    mode = "mint-slash-asample"


class TinkerUpStreamRequest(SamplingUpStreamRequest):
    """``UPSTREAM_MODE=tinker-slash-asample``: Thinking Machines native asample,
    6-step PJWT protocol (client/config -> auth/token -> create_session ->
    create_sampling_session -> asample -> retrieve_future). Token-in token-out."""

    mode = "tinker-slash-asample"


class CompletionsUpStreamRequest(SamplingUpStreamRequest):
    """``UPSTREAM_MODE=vllm-slash-completions``: /v1/completions with a
    token-id prompt. Token-in token-out."""

    mode = "vllm-slash-completions"


# ===========================================================================
# Upstream response — per-backend output contract
# ===========================================================================


@runtime_checkable
class UpStreamResponse(Protocol):
    """The per-backend output shape. Carries the :class:`TurnRecord` (the source
    of truth: prompt_ids + output_ids + output_log_probs + finish_reason, with
    the logprob-length invariant enforced by TurnRecord.__post_init__) plus the
    block-level extras ``content_blocks``/``top_logprobs``/``usage``.

    This IS the :class:`~anyharness.adapters.upstream.SamplingResult` shape:
    ``SamplingUpStreamResponse`` subclasses SamplingResult so the response object
    is usable both as an UpStreamResponse (Protocol) and as the SamplingResult
    the ``MidStreamResponse.from_result`` pipeline already consumes — no adapter,
    no field copy. ``output_ids``/``output_log_probs``/``finish_reason`` are
    read-only views derived off ``turn`` (never duplicated), so a misaligned
    backend still fails at the TurnRecord boundary, not after."""

    turn: TurnRecord
    content_blocks: list[dict] | None
    top_logprobs: list | None
    usage: dict | None
    # derived (read-only) off turn:
    output_ids: list[int]
    output_log_probs: list[float]
    finish_reason: str


class _BaseUpStreamResponse(SamplingResult):
    """Shared carrier for all upstream responses. IS-A SamplingResult (multi-
    inherit as a base per the design: SamplingResult is reused, not deleted), so
    ``turn``/``content_blocks``/``top_logprobs``/``usage`` are the inherited
    model fields and the UpStreamResponse Protocol fields
    ``output_ids``/``output_log_probs``/``finish_reason`` are read-only
    ``@property`` views derived off ``turn`` — never duplicated, never out of
    sync. Constructed with the SamplingResult kwargs (turn=..., content_blocks=...,
    top_logprobs=..., usage=...); the old output_ids=/output_log_probs=/
    finish_reason= kwargs are rejected (they'd desync from turn).

    Pydantic turns every non-annotated class attr into a field, so ``__init__``
    is overridden to preserve the dataclass-era contract: the read-only view
    names and any other unexpected kwargs raise ``TypeError`` (not pydantic's
    ``ValidationError``), and a missing ``turn`` raises ``TypeError`` too — the
    shapes the tests pin (``pytest.raises(TypeError)``). The read-only views
    stay plain ``@property`` (no backing field), so they are not constructor
    kwargs, and assignment raises ``AttributeError`` (via SamplingResult's
    frozen ``__setattr__``)."""

    # Read-only view names + the only kwargs SamplingResult accepts. Used by
    # __init__ to reject the dataclass-rejected shapes with TypeError.
    _READ_ONLY_PROPS: ClassVar[frozenset] = frozenset(
        {"output_ids", "output_log_probs", "finish_reason"}
    )
    _VALID_KWARGS: ClassVar[frozenset] = frozenset(
        {"turn", "content_blocks", "top_logprobs", "usage"}
    )

    @property
    def output_ids(self) -> list[int]:
        return list(self.turn.output_ids)

    @property
    def output_log_probs(self) -> list[float]:
        return list(self.turn.output_log_probs)

    @property
    def finish_reason(self) -> str:
        return self.turn.finish_reason

    def __init__(self, /, **kwargs: Any) -> None:  # type: ignore[no-untyped-def]
        bad = type(self)._READ_ONLY_PROPS & set(kwargs)
        if bad:
            raise TypeError(
                f"{type(self).__name__}() got unexpected keyword arguments: "
                f"{sorted(bad)} (read-only views derived off turn)"
            )
        extra = set(kwargs) - type(self)._VALID_KWARGS
        if extra:
            raise TypeError(
                f"{type(self).__name__}() got unexpected keyword arguments: {sorted(extra)}"
            )
        if "turn" not in kwargs:
            raise TypeError(
                f"{type(self).__name__}() missing 1 required keyword argument: 'turn'"
            )
        super().__init__(**kwargs)


# --- ServerUpStreamResponse: block-level, no TITO, supports encrypted thinking ---
class ServerUpStreamResponse(_BaseUpStreamResponse):
    """Base for block-level upstream responses (messages/chat/responses).

    ``content_blocks`` populated (text/thinking/tool_use with signature +
    encrypted_content). ``turn.output_ids`` empty (no TITO). Supports encrypted
    thinking blocks.
    """


class MessagesUpStreamResponse(ServerUpStreamResponse):
    """messages upstream output: structured content blocks (text/thinking/
    tool_use), no token ids."""

    mode: ClassVar[str] = "messages"


class ChatUpStreamResponse(ServerUpStreamResponse):
    """chat upstream output: re-shaped content blocks, no token ids."""

    mode: ClassVar[str] = "chat"


class ResponsesUpStreamResponse(ServerUpStreamResponse):
    """responses upstream output: content blocks; no token ids on this API."""

    mode: ClassVar[str] = "responses"


# --- SamplingUpStreamResponse: token-level, TITO + logprobs, no encrypted thinking ---
class SamplingUpStreamResponse(_BaseUpStreamResponse):
    """Base for token-level upstream responses (sglang/completions/mint/tinker).

    ``turn.output_ids`` + ``turn.output_log_probs`` populated (real TITO from
    server). ``content_blocks`` None (no structured blocks, no encrypted thinking).
    """


class SglangUpStreamResponse(SamplingUpStreamResponse):
    """sglang upstream output: real output_ids + logprobs (+ per-turn top-k
    carried in top_logprobs)."""

    mode: ClassVar[str] = "sglang-slash-generate"


class MintUpStreamResponse(SamplingUpStreamResponse):
    """mint upstream output: real output_ids + logprobs."""

    mode: ClassVar[str] = "mint-slash-asample"


class TinkerUpStreamResponse(SamplingUpStreamResponse):
    """tinker (Thinking Machines) upstream output: real output_ids + logprobs.
    No output top-k (TM's asample returns only the chosen token's logprob)."""

    mode: ClassVar[str] = "tinker-slash-asample"


class CompletionsUpStreamResponse(SamplingUpStreamResponse):
    """completions upstream output: paired token_ids + logprobs."""

    mode: ClassVar[str] = "vllm-slash-completions"
