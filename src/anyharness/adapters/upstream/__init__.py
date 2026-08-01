"""Upstream sampling backends: sglang / vllm-completions / mint / tinker HTTP calls
plus the token-level SamplingUpstream protocol and its implementations.

Split out of the former ``adapters/common.py`` monolith. The ``call_*`` module
functions and module-level ``aiohttp`` live here so tests that
``monkeypatch.setattr(upstream.aiohttp, "ClientSession", ...)`` reach them —
aiohttp is an interpreter-wide singleton, so patching this package's ``aiohttp``
mutates the same object ``call_*`` resolves at runtime.

``BaseAdapter`` is referenced only in annotations (duck-typed at runtime via
adapter.config.*/adapter._mint_state), so it is imported under TYPE_CHECKING only
to keep the upstream → midstream edge out of runtime import (``midstream`` imports
us, not the reverse).
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import logging
import os
import time
import uuid
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import aiohttp
from aiohttp import web

from anyharness.parsing import parse_model_output
from anyharness.trajectory import MASK_LOGPROB, TopkLogprobs, TurnRecord
from anyharness.adapters.upstream.chunks import (
    PromptChunk,
    EncodedTextChunk,
    ImageChunk,
    ImageAssetPointerChunk,
    chunk_from_dict,
)

if TYPE_CHECKING:  # erase the upstream -> midstream runtime edge
    from anyharness.adapters.midstream import BaseAdapter

logger = logging.getLogger(__name__)

@dataclasses.dataclass
class Session:
    """Per-sid adapter state: sampling defaults and context budget.

    Trajectory state lives in the shared TrajectoryManager (BaseAdapter.manager),
    not here.
    """

    sampling_defaults: dict = dataclasses.field(default_factory=dict)
    max_context_tokens: int = 0


@dataclasses.dataclass
class SamplingParams:
    """Sampling parameters parsed once from the request body + session defaults.

    A neutral representation each upstream reads to build its wire-specific
    sampling payload (sglang adds detokenize knobs; completions/mint drop
    them; chat/responses forward temperature/top_p/stop — a fix, previously
    dropped). Replaces the sglang-shaped ``_sampling_params`` dict.
    """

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

    def to_completions(self) -> dict[str, Any]:
        """vLLM /v1/completions: max_tokens + temperature/top_p/top_k/stop."""
        sp: dict[str, Any] = {"max_tokens": int(self.max_tokens)}
        for k in ("temperature", "top_p", "top_k", "stop", "seed"):
            v = getattr(self, k)
            if v is not None:
                sp[k] = v
        return sp

    def to_mint(self) -> dict[str, Any]:
        """Mint asample: max_tokens + the fields Mint accepts."""
        sp: dict[str, Any] = {"max_tokens": int(self.max_tokens)}
        for k in ("temperature", "top_p", "top_k", "stop", "seed"):
            v = getattr(self, k)
            if v is not None:
                sp[k] = v
        return sp

    def to_tinker(self) -> dict[str, Any]:
        """Tinker asample SamplingParams: same shape as to_mint (the TM gateway
        accepts the same SamplingParams fields as Mint)."""
        return self.to_mint()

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


@dataclasses.dataclass(frozen=True)
class SamplingResult:
    """One upstream turn. Exactly one of (content_blocks | token-level ids) is
    meaningful; the consumer branches on ``content_blocks``, not on a mode string.

    Block-level backends (messages/chat/responses) set ``content_blocks`` and leave
    ``turn.output_ids`` empty; token-level backends (sglang/mint) leave
    ``content_blocks`` None and populate ``turn.output_ids``/``output_log_probs``.
    ``top_logprobs`` carries the per-turn top-k (sglang only) that used to live on
    the ``_last_top_logprobs`` side-effect channel.
    """

    turn: TurnRecord
    content_blocks: list[dict] | None = None
    top_logprobs: list | None = None
    # Upstream-reported token counts (None = token-level backend, or upstream
    # omitted usage; caller falls back to len(prompt_ids)/len(turn.output_ids)).
    # Keys: input_tokens, output_tokens.
    usage: dict | None = None


class SamplingUpstream:
    """Token-level upstream: samples raw token ids + logprobs.

    Implementations (sglang/completions/mint) return ``SamplingResult`` with
    ``turn.output_ids`` populated (real TITO token ids) and ``content_blocks=None``.
    The pipeline decodes the ids → ``parse_model_output`` → ``_build_reply``.
    No thinking signature (the raw text doesn't carry cryptographic provenance —
    that only exists in Anthropic content blocks returned by ServerUpstream).
    """


    async def sample(
        self,
        messages: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: "Session",
        session_id: str | None,
        *,
        inbound_auth: dict | None = None,
        downstream_format: str = "messages",
    ) -> SamplingResult:
        raise NotImplementedError


class ServerUpstream:
    """Block-level upstream: returns Anthropic-structured content blocks.

    Implementations (messages/chat/responses) return ``SamplingResult`` with
    ``content_blocks`` populated (text/thinking/tool_use blocks carrying
    signature + encrypted_content) and ``turn.output_ids=[]``. The pipeline
    builds the reply directly from the blocks via ``_reply_from_content_blocks``,
    preserving thinking signature + encrypted_content — no parse_model_output.
    """


    async def sample(
        self,
        messages: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: "Session",
        session_id: str | None,
        *,
        inbound_auth: dict | None = None,
        downstream_format: str = "messages",
    ) -> SamplingResult:
        raise NotImplementedError


def _sglang_topk_to_typed(
    raw: list | None, k: int
) -> TopkLogprobs | None:
    """Convert sglang ``output_top_logprobs`` to a sentinel-padded TopkLogprobs.

    sglang returns ``list[list[(logprob, token_id)]]`` — per position, up to k
    alternatives (fewer when the position had fewer candidates). We split into
    paired dense arrays and pad short positions with ``(0, MASK_LOGPROB)`` so the
    pair is rectangular ``(num_tokens, k)`` — the Mint SDK TopkPromptLogprobs
    convention. None when the upstream returned no top-k.
    """
    if not raw:
        return None
    token_ids: list[list[int]] = []
    logprobs: list[list[float]] = []
    for position in raw:
        if not position:
            token_ids.append([0] * k)
            logprobs.append([MASK_LOGPROB] * k)
            continue
        ids = [int(tid) for _, tid in position]
        lps = [float(lp) for lp, _ in position]
        if len(ids) < k:
            pad = k - len(ids)
            ids += [0] * pad
            lps += [MASK_LOGPROB] * pad
        token_ids.append(ids)
        logprobs.append(lps)
    return TopkLogprobs(token_ids=token_ids, logprobs=logprobs)


class _DelegatingSamplingUpstream(SamplingUpstream):
    """Base for token-level upstream impls: holds the adapter, delegates to its
    ``call_*`` module functions. Token-level (inherits from SamplingUpstream)."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter


class _DelegatingServerUpstream(ServerUpstream):
    """Base for block-level upstream impls: holds the adapter, delegates to its
    ``_call_*_upstream`` methods. Block-level (inherits from ServerUpstream)
    (block-level path with thinking signature + encrypted_content preservation)."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter


class MessagesUpstream(_DelegatingServerUpstream):
    """``UPSTREAM_MODE=messages``: forward a /v1/messages body verbatim (or rebuilt
    from hub messages when the downstream wire is chat/responses). Block-level."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        turn, blocks = await self._a._call_messages_upstream(
            body, session_id, translated=messages, tools_schema=tools_schema,
            inbound_auth=inbound_auth or {}, downstream_format=downstream_format,
        )
        return SamplingResult(turn=turn, content_blocks=blocks, usage=self._a._last_usage)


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


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        # The Responses API uses FLAT tool shape ({type:function, name, parameters});
        # the chat upstream (OpenAI/vLLM) needs NESTED ({type:function,
        # function:{name,parameters}}). Normalize once here.
        tools_schema = _nest_tools(tools_schema)
        # Chat is message-level only: the upstream returns text/tool_use blocks,
        # no token ids or logprobs (token-level data comes from sglang /
        # vllm-slash-completions / mint). Both tool-free and tool-call-replay
        # turns go through the single native HTTP path.
        turn = await self._a._call_chat_upstream(
            messages, tools_schema, body, session, session_id,
            inbound_auth=inbound_auth or {},
        )
        return SamplingResult(turn=turn, content_blocks=self._a._last_content_blocks,
                               usage=self._a._last_usage)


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


class SglangUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=sglang``: native ``/generate`` with return_logprob.
    Token-level (real output_ids + logprobs); carries per-turn top-k."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        # sglang >= 0.5.12 exposes /v1/tokenize with messages, so the server can
        # render the chat template itself and we skip the local tokenizer entirely
        # (TITO-safe: the ids come from the server, not from re-encoding text).
        # Fall back to local render when the server can't (old sglang / no URL).
        prompt_ids = await self._a._tokenize_messages_server(
            self._a.sglang_url, messages, tools_schema, session_id
        )
        if not prompt_ids:
            prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        image_data = self._a.tokenizer.image_data_uris(messages) if self._a.tokenizer is not None else None
        turn, top_k = await call_sglang_generate(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            image_data=image_data,
        )
        k = self._a.config.sglang.top_logprobs or None
        return SamplingResult(turn=turn, top_logprobs=_sglang_topk_to_typed(top_k, k or 0))


class MintUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=mint``: native ``/api/v1/asample`` + retrieve_future.
    Token-in token-out (real output_ids + logprobs)."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        chunks = self._a._render_prompt_chunks_for(messages, tools_schema)
        turn, _ = await call_mint_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            chunks=chunks,
        )
        return SamplingResult(turn=turn)


class TinkerUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=tinker-slash-asample``: Thinking Machines native
    ``/api/v1/asample`` — the 6-step PJWT protocol (client/config -> auth/token
    -> create_session -> create_sampling_session -> asample -> retrieve_future).
    Token-in token-out (real output_ids + logprobs). JWT + sampling_session are
    cached per-adapter across turns. Distinct from mint-slash-asample: TM's
    gateway requires the PJWT exchange + ``x-tinker-sampling-backpressure`` header
    that mint's two-step Bearer flow does not."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        chunks = self._a._render_prompt_chunks_for(messages, tools_schema)
        turn = await call_tinker_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            chunks=chunks,
        )
        return SamplingResult(turn=turn)


class CompletionsUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=completions``: vLLM (or sglang's OpenAI-serve) ``/v1/completions``.

    A text-completion endpoint that is natively token-in/token-out: the prompt is
    passed as a token-id array (the server uses our ids verbatim — input-side
    TITO) and ``choice.token_ids`` + ``logprobs.token_logprobs`` come back paired
    from one response (output-side TITO, no separate re-issue like the chat path
    needs). Structurally parallel to :class:`SglangUpstream` — it routes through
    the token-level ``parse_model_output`` → ``_build_reply`` pipeline, avoiding
    the chat upstream's messages+tools-shape workarounds entirely.
    """


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        # Same render path as sglang: the server's /tokenize renders the chat
        # template itself (TITO-safe: ids from the server, not re-encoded text),
        # falling back to local render. The completions endpoint then takes
        # these ids as a raw `prompt` array.
        prompt_ids = await self._a._tokenize_messages_server(
            self._a._completions_url(), messages, tools_schema, session_id
        )
        if not prompt_ids:
            prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        image_data = (self._a.tokenizer.image_base64_list(messages)
                      if self._a.tokenizer is not None else None)
        turn, top_k = await call_completions(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            inbound_auth=inbound_auth or {}, image_data=image_data,
        )
        k = self._a.config.completions.top_logprobs or None
        return SamplingResult(
            turn=turn,
            top_logprobs=_completions_topk_to_typed(top_k, k or 0, self._a.tokenizer),
        )


def _completions_topk_to_typed(
    raw: list | None, k: int, tokenizer
) -> TopkLogprobs | None:
    """Convert vLLM completions ``top_logprobs`` to a sentinel-padded TopkLogprobs.

    vLLM ``/v1/completions`` returns ``choice.logprobs.top_logprobs`` as a
    ``list[dict[str, float]]`` — per position, a mapping of token *string* to
    logprob (up to k alternatives). We map each string to an id via the local
    tokenizer and build the same dense ``(token_ids, logprobs)`` pair as sglang,
    padding short positions with ``(0, MASK_LOGPROB)``.

    Note the token-string→id lookup is used ONLY for the auxiliary top-k
    alternatives, never for the sampled sequence (those ids come from
    ``choice.token_ids``, the server's own). A string that fails to map takes the
    sentinel pair rather than being dropped, keeping the array rectangular.

    Returns ``None`` when no top-k was requested (k == 0) or the upstream
    returned none — matching the Mint/sglang None-when-not-requested convention.
    """
    if not raw or not k:
        return None
    token_ids: list[list[int]] = []
    logprobs: list[list[float]] = []
    for position in raw:
        if not position:
            token_ids.append([0] * k)
            logprobs.append([MASK_LOGPROB] * k)
            continue
        # dict is ordered by descending logprob in vLLM; take the top-k entries.
        items = list(position.items())[:k]
        ids: list[int] = []
        lps: list[float] = []
        # unk_token_id marks "string not in vocab" for HF tokenizers; comparing
        # against it (rather than assuming non-positive) is robust to vocabs
        # whose unk id is positive.
        unk_id = None
        if tokenizer is not None:
            try:
                unk_id = tokenizer.unk_token_id
            except Exception:
                unk_id = None
        for tok_str, lp in items:
            tid = None
            if tokenizer is not None:
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok_str)
                except Exception:
                    tid = None
            # convert_tokens_to_ids may return the unk id for unknown strings,
            # or a non-scalar (list/container) on odd tokenizers. Treat any
            # non-int, the unk id, or None as unmapped -> sentinel id.
            if not isinstance(tid, int) or tid == unk_id:
                ids.append(0)
                lps.append(float(lp))  # keep the real logprob, mask only the id
            else:
                ids.append(int(tid))
                lps.append(float(lp))
        if len(ids) < k:
            pad = k - len(ids)
            ids += [0] * pad
            lps += [MASK_LOGPROB] * pad
        token_ids.append(ids)
        logprobs.append(lps)
    return TopkLogprobs(token_ids=token_ids, logprobs=logprobs)
async def call_sglang_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
    image_data: list[str] | None = None,
) -> TurnRecord:
    """POST one turn to sglang /generate and pack the reply into a TurnRecord.

    Module-level (not a method) so tests can monkeypatch it.

    Multimodal: ``image_data`` (list of data-URI strings ``data:<mime>;base64,...``)
    is forwarded to sglang's ``image_data`` field. sglang pairs each image to the
    ``<|image_pad|>`` placeholder run(s) in ``prompt_ids`` (which the chat template
    rendered) and runs the vision encoder. The placeholder tokens stay in
    ``prompt_ids`` (sglang expands them) — unlike tinker/mint where image chunks
    replace the placeholders.
    """
    logger = adapter.logger
    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")

    sglang_url = adapter.sglang_url
    rid = uuid.uuid4().hex
    headers = {"X-SMG-Routing-Key": session_id} if session_id and session_id != "default" else None
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    # top-k logprobs: SLIME_TOP_LOGPROBS=N requests the top-N alternative tokens
    # per position from sglang (output_top_logprobs in meta_info). Read from the
    # centralized config (read once at construction), not per request.
    top_logprobs_num = adapter.config.sglang.top_logprobs
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess, sess.post(
            f"{sglang_url}/generate",
            json={
                "rid": rid,
                "input_ids": prompt_ids,
                "sampling_params": sp.to_sglang(),
                "return_logprob": True,
                **({"image_data": image_data} if image_data else {}),
                **({"top_logprobs_num": top_logprobs_num} if top_logprobs_num > 0 else {}),
            },
            headers=headers,
        ) as r:
            if r.status >= 400:
                text = await r.text()
                logger.warning(
                    "[%s] sid=%s rid=%s sglang upstream %d: %.200s",
                    adapter.log_prefix,
                    session_id,
                    rid,
                    r.status,
                    text,
                )
                raise RuntimeError(f"sglang upstream {r.status}: {text[:400]}")
            data = await r.json(content_type=None)
        meta = data.get("meta_info") or {}
        output_token_logprobs = meta.get("output_token_logprobs") or []
        output_ids = [x[1] for x in output_token_logprobs]
        output_log_probs = [float(x[0]) for x in output_token_logprobs]
        # top-k alternative logprobs per position: list of [(logprob, token_id), ...]
        # (None when SLIME_TOP_LOGPROBS not set / upstream didn't return them).
        output_top_logprobs = meta.get("output_top_logprobs") or None
        finish = (meta.get("finish_reason") or {}).get("type", "stop") or "stop"
    except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError) as e:
        # free the sglang slot eagerly on client cancel/timeout, else the
        # orphaned generation keeps occupying KV until its own length cap
        logger.debug("[%s] sid=%s rid=%s turn aborted: %s", adapter.log_prefix, session_id, rid, type(e).__name__)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s2:
                await s2.post(f"{sglang_url}/abort_request", json={"rid": rid})
        except Exception:
            pass
        raise

    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    ), output_top_logprobs


async def call_completions(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
    inbound_auth: dict | None = None,
    image_data: list[str] | None = None,
) -> tuple[TurnRecord, list[dict[str, float]] | None]:
    """POST one turn to a vLLM (or sglang OpenAI-serve) ``/v1/completions`` and pack
    the reply into a TurnRecord. Token-in token-out: the prompt goes out as a raw
    token-id array and ``choice.token_ids`` + ``logprobs.token_logprobs`` come back
    paired from the same response (no separate re-issue like the chat path).

    Module-level (not a method) so tests can monkeypatch it, matching
    :func:`call_sglang_generate`. The optional top-k (``top_logprobs``) is returned
    raw for ``_completions_topk_to_typed`` to convert — it is a ``list[dict[str,
    float]]`` here, not the sglang list-of-pairs shape.

    Multimodal: ``image_data`` (list of base64 strings, NOT data-URIs — vLLM decodes
    the base64 payload directly) is forwarded as vLLM's ``multi_modal_data.image``.
    Like sglang, the placeholder tokens stay in ``prompt_ids`` (vLLM pairs them to
    the image_data). Omitted when there are no images.
    """
    logger = adapter.logger
    cfg = adapter.config.completions
    base_url = (cfg.base_url or "").rstrip("/")
    if not base_url:
        raise RuntimeError("UPSTREAM_MODE=completions requires SLIME_COMPLETIONS_BASE_URL")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    _auth = inbound_auth if inbound_auth is not None else adapter._inbound_auth
    api_key = cfg.api_key or _auth.get("authorization") or ""
    if api_key.lower().startswith("bearer "):
        api_key = api_key[7:]
    model = cfg.model or "qwen3-9b"

    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None
    completions_sp = sp.to_completions()

    want_logprobs = cfg.logprobs
    top_k = cfg.top_logprobs

    # Input-side TITO: prompt is a raw token-id array; vLLM uses these ids
    # verbatim (verified: prompt_token_ids echoes the input). The server never
    # re-tokenizes text, so the prompt ids are exactly what the tree forks on.
    payload: dict[str, Any] = {
        "model": model,
        "prompt": list(prompt_ids),
        **completions_sp,
        "stream": False,
        "return_token_ids": True,  # top-level, the only place vLLM reads it
    }
    if image_data:
        payload["multi_modal_data"] = {"image": image_data}
    if want_logprobs:
        payload["logprobs"] = max(1, top_k) if top_k > 0 else 1

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
    headers.update(extra)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)

    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.post(f"{base_url}/completions", json=payload, headers=headers) as r:
            if r.status >= 400:
                text = await r.text()
                logger.warning(
                    "[%s] sid=%s completions upstream %d: %.200s",
                    adapter.log_prefix, session_id, r.status, text,
                )
                raise RuntimeError(f"completions upstream {r.status}: {text[:400]}")
            data = await r.json(content_type=None)

    choice = (data.get("choices") or [{}])[0]
    # Output-side TITO: ids come from the server's own choice.token_ids, and
    # logprobs from the SAME response's logprobs.token_logprobs. A length mismatch
    # is a server bug we surface by letting TurnRecord construction raise (the
    # SampledSequence invariant), never by re-deriving ids from text.
    output_ids: list[int] = []
    ids = choice.get("token_ids")
    if isinstance(ids, list) and ids and all(isinstance(i, int) for i in ids):
        output_ids = list(ids)
    output_log_probs: list[float] = []
    if want_logprobs:
        lp_entries = (choice.get("logprobs") or {}).get("token_logprobs") or []
        output_log_probs = [float(x) for x in lp_entries
                             if isinstance(x, (int, float))]
        # logprobs without paired ids is unsafe to keep (TITO); drop both rather
        # than pair server logprobs with re-derived ids.
        if output_log_probs and not output_ids:
            logger.warning(
                "[%s] sid=%s completions returned %d logprobs but no token_ids "
                "(needs return_token_ids); dropping logprobs — re-deriving ids "
                "would violate token-in-token-out",
                adapter.log_prefix, session_id, len(output_log_probs),
            )
            output_log_probs = []
    # TurnRecord.__post_init__ -> SampledSequence asserts len(ids)==len(logprobs)
    # when logprobs is non-empty; a mismatch raises here at the upstream boundary.
    top_raw = (choice.get("logprobs") or {}).get("top_logprobs") if want_logprobs and top_k > 0 else None
    finish = choice.get("finish_reason") or "stop"
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    ), top_raw
_mint_mismatch_warned: set[str] = set()


def _warn_if_tokenizer_mismatched(adapter: BaseAdapter, session_id: str | None) -> None:
    """Warn once when the local tokenizer looks unrelated to the served model.

    mint mode renders the chat template locally, so a tokenizer from a different
    model family silently produces a prompt the server never expects — the symptom
    is the model echoing the prompt back rather than answering it, which is easy to
    mistake for a bad checkpoint. Only a heuristic (the served name is free-form),
    so this warns rather than raises.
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


async def _mint_get_session(
    sess: aiohttp.ClientSession,
    base: str,
    api_key: str,
    state: dict,
) -> str:
    """Return the cached sampling_session_id, building it on first call.

    Mint's gateway (tinker 0.22.x protocol, pjwt_auth_enabled=false) needs a
    service session + a sampling session before asample — without them asample
    fails with "invalid resource transition from failed/closed to accept_task"
    (the LoRA resource is never loaded). No auth/token exchange (unlike tinker):
    the tml-key authenticates every endpoint directly. sampling_session_id is
    cached per-adapter for reuse across turns.
    """
    ssid = state.get("sampling_session_id")
    if ssid:
        return ssid
    hdr = {"accept": "application/json", "content-type": "application/json"}
    if api_key:
        hdr["authorization"] = f"Bearer {api_key}"
        hdr["x-api-key"] = api_key
    # 1. create_session -> service session_id
    async with sess.post(f"{base}/api/v1/create_session", json={
        "tags": [], "user_metadata": {}, "sdk_version": _TINKER_SDK_VERSION,
        "project_id": None, "type": "create_session"}, headers=hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"mint create_session {r.status}: {(await r.text())[:300]}")
        session_id = (await r.json(content_type=None))["session_id"]
    # 2. create_sampling_session -> sampling_session_id (base_model loads the LoRA)
    css_body: dict[str, Any] = {
        "session_id": session_id, "sampling_session_seq_id": 0,
        "type": "create_sampling_session",
    }
    if state.get("model_id"):
        css_body["model_id"] = state["model_id"]
    else:
        css_body["base_model"] = state.get("base_model") or ""
    async with sess.post(f"{base}/api/v1/create_sampling_session", json=css_body, headers=hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"mint create_sampling_session {r.status}: {(await r.text())[:300]}")
        ssid = (await r.json(content_type=None))["sampling_session_id"]
    state["sampling_session_id"] = ssid
    return ssid


async def call_mint_sample(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
    chunks: list[dict] | None = None,
) -> TurnRecord:
    """POST one turn to a Mint/Mint ``/api/v1/asample`` and await its future.

    Natively token-in token-out: ``prompt`` carries raw token ids and the reply's
    ``sequences[0]`` returns ``tokens`` alongside an equal-length ``logprobs``, so
    ids never round-trip through text and the TITO invariant holds by construction
    (no ``return_token_ids``-style opt-in, no vocab lookups).

    Two-step by design — ``asample`` returns ``{"request_id": ...}`` and the result
    is collected from ``/api/v1/retrieve_future``. Module-level (not a method) so
    tests can monkeypatch it, matching :func:`call_sglang_generate`.

    Multimodal (VLM) — **UNSOLVED on mint**: ``chunks`` may carry ``image``/
    ``image_asset_pointer`` chunks (the gateway accepts them, HTTP 200), but the
    served mint checkpoints do not run the vision encoder — the model says "I
    cannot see images". Verified across Qwen3.5-{4B,9B} + Qwen3.6-{27B,35B-A3B}
    with 4 chunk shapes (PNG/JPEG × with/without expected_tokens); all fail while
    tinker-prod with the same chunks succeeds (model describes "solid red square").
    Likely mint deploys text-only checkpoints; revisit when mint serves a
    vision-capable checkpoint. The ``chunks`` kwarg is wired so a future mint
    vision checkpoint works without code change.
    """
    logger = adapter.logger
    cfg = adapter.config.mint
    base = (cfg.base_url or "").rstrip("/")
    api_key = cfg.api_key or ""
    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    _warn_if_tokenizer_mismatched(adapter, session_id)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None

    # Per-adapter cached protocol state (sampling_session_id + seq counter).
    st = adapter._mint_state
    seq_id = st.get("seq_id", 0)
    st["seq_id"] = seq_id + 1

    headers = {"accept": "application/json", "content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)

    async with aiohttp.ClientSession(timeout=timeout) as sess:
        # create_session + create_sampling_session run only on first turn; cached after.
        ssid = await _mint_get_session(sess, base, api_key, st)
        asample_hdr = {**headers, "x-tinker-sampling-backpressure": "1"}
        payload: dict[str, Any] = {
            "num_samples": 1,
            "prompt": {"chunks": chunks or [EncodedTextChunk.from_tokens(prompt_ids)]},
            "sampling_params": sp.to_mint(),
            "sampling_session_id": ssid,
            "seq_id": seq_id,
            "prompt_logprobs": cfg.logprobs,
            "topk_prompt_logprobs": int(cfg.topk_prompt_logprobs or 0) if cfg.logprobs else 0,
            "type": "sample",
        }
        async with sess.post(f"{base}/api/v1/asample", json=payload, headers=asample_hdr) as r:
            if r.status >= 400:
                text = await r.text()
                logger.warning(
                    "[%s] sid=%s mint asample %d: %.200s", adapter.log_prefix, session_id, r.status, text
                )
                raise RuntimeError(f"mint asample {r.status}: {text[:400]}")
            submit = await r.json(content_type=None)
        request_id = submit.get("request_id")
        if not request_id:
            raise RuntimeError(f"mint asample returned no request_id: {str(submit)[:200]}")

        data = await _mint_retrieve_future(
            sess, base, headers, request_id, adapter=adapter, session_id=session_id
        )

    seqs = data.get("sequences") or []
    if not seqs:
        raise RuntimeError(f"mint future had no sequences: {str(data)[:200]}")
    seq = seqs[0]
    output_ids = [int(t) for t in (seq.get("tokens") or [])]
    output_log_probs = [float(x) for x in (seq.get("logprobs") or [])]
    # The server pairs these itself; a mismatch means a shape change we should not
    # paper over, since record_turn asserts on it and training would consume it.
    if output_log_probs and len(output_log_probs) != len(output_ids):
        logger.warning(
            "[%s] sid=%s mint tokens (%d) != logprobs (%d); dropping logprobs",
            adapter.log_prefix, session_id, len(output_ids), len(output_log_probs),
        )
        output_log_probs = []
    finish = {"length": "length", "stop": "stop", "abort": "abort"}.get(
        seq.get("stop_reason") or "stop", seq.get("stop_reason") or "stop"
    )
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    ), None


async def _mint_retrieve_future(
    sess: aiohttp.ClientSession,
    base: str,
    headers: dict,
    request_id: str,
    *,
    adapter: BaseAdapter,
    session_id: str | None,
) -> dict:
    """Poll ``/api/v1/retrieve_future`` until the sample result materialises.

    Two not-ready signals: (a) a 200 reply without ``sequences`` (tinker-style),
    or (b) a 408 ``{"type":"try_again","retry_after_s":N}`` (Mint-style — the
    gateway signals pending with 408, not 200). Both mean back off and retry.
    Any other >=400 status is a real error.
    """
    poll_timeout = adapter.config.mint.future_timeout
    delay, waited = 0.5, 0.0
    while True:
        async with sess.post(
            f"{base}/api/v1/retrieve_future", json={"request_id": request_id}, headers=headers
        ) as r:
            data = await r.json(content_type=None) if r.status < 500 else {}
            if r.status == 408 or (isinstance(data, dict) and data.get("type") == "try_again"):
                # Mint pending signal: honor retry_after_s, then poll again.
                retry_after = float(data.get("retry_after_s") or delay) if isinstance(data, dict) else delay
                if waited >= poll_timeout:
                    raise RuntimeError(f"mint future {request_id} not ready after {poll_timeout}s")
                await asyncio.sleep(min(retry_after, 5.0))
                waited += min(retry_after, 5.0)
                continue
            if r.status >= 400:
                text = await r.text()
                raise RuntimeError(f"mint retrieve_future {r.status}: {text[:400]}")
        if data.get("sequences"):
            return data
        if waited >= poll_timeout:
            raise RuntimeError(f"mint future {request_id} not ready after {poll_timeout}s")
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * 1.5, 5.0)  # ramp down polling pressure on long generations


# ---------------------------------------------------------------------------
# Tinker (Thinking Machines) native /api/v1/asample — 6-step PJWT protocol.
# Distinct from mint-slash-asample: TM's gateway requires (1) a tml-key -> JWT
# exchange via /auth/token, (2) a /create_sampling_session before asample, and
# (3) the `x-tinker-sampling-backpressure: 1` header — without it asample
# returns "Tinker SDK is outdated". JWT + sampling_session are cached per-adapter
# (JWT TTL ~60min; refreshed on a 50min guard). See memory
# tinker-native-asample-protocol.md for the full protocol capture.
# ---------------------------------------------------------------------------

# Stainless headers the TM gateway expects (verified by capturing the official
# SDK 0.24.0's actual request). Notably it does NOT send x-stainless-lang.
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


async def _tinker_get_session(
    sess: aiohttp.ClientSession,
    base: str,
    api_key: str,
    state: dict,
) -> tuple[str, str]:
    """Return (jwt, sampling_session_id), building + caching them on first call.

    Runs the 4 setup steps (client/config, auth/token, create_session,
    create_sampling_session) only when the cached JWT is missing or stale. The
    JWT comes from /auth/token (tml-key in, PJWT out); sampling_session_id from
    /create_sampling_session (needs a service session_id from /create_session).
    """
    jwt = state.get("jwt")
    # 50min guard inside the ~60min JWT TTL.
    if jwt and (time.time() - state.get("jwt_obtained_at", 0)) < _TINKER_JWT_REFRESH_SECS:
        ssid = state.get("sampling_session_id")
        if ssid:
            return jwt, ssid
    base_hdr = {**_TINKER_STAINLESS_HEADERS, "x-api-key": api_key}
    # 1. client/config (no-op for us, but the gateway expects it; some flows
    #    reject asample as "outdated" if client/config was never called this run)
    async with sess.post(f"{base}/client/config", json={"sdk_version": _TINKER_SDK_VERSION},
                         headers=base_hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"tinker client/config {r.status}: {(await r.text())[:300]}")
    # 2. auth/token: tml-key -> PJWT
    async with sess.post(f"{base}/auth/token", json={}, headers=base_hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"tinker auth/token {r.status}: {(await r.text())[:300]}")
        jwt = (await r.json(content_type=None))["jwt"]
    jwt_hdr = {**_TINKER_STAINLESS_HEADERS, "x-api-key": jwt}
    # 3. create_session -> service session_id
    async with sess.post(f"{base}/create_session", json={
        "tags": [], "user_metadata": {}, "sdk_version": _TINKER_SDK_VERSION,
        "project_id": None, "type": "create_session"}, headers=jwt_hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"tinker create_session {r.status}: {(await r.text())[:300]}")
        session_id = (await r.json(content_type=None))["session_id"]
    # 4. create_sampling_session -> sampling_session_id (<session_id>:sample:<seq>)
    async with sess.post(f"{base}/create_sampling_session", json={
        "session_id": session_id, "sampling_session_seq_id": 0,
        "base_model": state["base_model"], "type": "create_sampling_session"},
        headers=jwt_hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"tinker create_sampling_session {r.status}: {(await r.text())[:300]}")
        ssid = (await r.json(content_type=None))["sampling_session_id"]
    state["jwt"] = jwt
    state["jwt_obtained_at"] = time.time()
    state["sampling_session_id"] = ssid
    return jwt, ssid


async def call_tinker_sample(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
    chunks: list[dict] | None = None,
) -> TurnRecord:
    """POST one turn to a Thinking Machines Tinker ``/api/v1/asample`` and await
    its future. Natively token-in token-out (TITO): ``prompt.chunks[].tokens``
    carries raw token ids and the reply's ``sequences[0]`` returns ``tokens``
    alongside an equal-length ``logprobs``. Six-step PJWT protocol (vs mint's
    two-step): the adapter caches the JWT + sampling_session across turns.

    Known limit: TM's asample returns only the chosen token's logprob per
    position — no top-k alternatives (output top-k is unsupported, same as the
    OAI gateway). prompt_logprobs + topk_prompt_logprobs capture prompt-side
    logprobs only.
    """
    logger = adapter.logger
    cfg = adapter.config.tinker
    # base_url is the host root (e.g. .../services/tinker-prod); the 6 endpoints
    # all live under /api/v1 (mirrors the official SDK's base_url convention).
    base = (cfg.base_url or "").rstrip("/") + "/api/v1"
    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    _warn_if_tokenizer_mismatched(adapter, session_id)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")

    # Per-adapter cached protocol state (JWT + sampling_session_id + seq counter).
    st = adapter._tinker_state  # populated by _build_upstream on construction
    seq_id = st.get("seq_id", 0)
    st["seq_id"] = seq_id + 1

    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        # Steps 1-4 run only on first turn / JWT refresh; cached after.
        jwt, ssid = await _tinker_get_session(sess, base, cfg.api_key or "", st)
        hdr = {**_TINKER_STAINLESS_HEADERS, "x-api-key": jwt,
               "x-tinker-sampling-backpressure": "1",
               "x-idempotency-key": f"stainless-python-retry-{uuid.uuid4().hex}",
               "x-stainless-retry-count": "0", "x-stainless-read-timeout": "60"}
        payload: dict[str, Any] = {
            "num_samples": 1,
            "prompt": {"chunks": chunks or [EncodedTextChunk.from_tokens(prompt_ids)]},
            "sampling_params": sp.to_tinker(),
            "sampling_session_id": ssid,
            "seq_id": seq_id,
            "prompt_logprobs": cfg.logprobs,
            "topk_prompt_logprobs": int(cfg.topk_prompt_logprobs or 0) if cfg.logprobs else 0,
            "type": "sample",
        }
        async with sess.post(f"{base}/asample", json=payload, headers=hdr) as r:
            if r.status >= 400:
                text = await r.text()
                logger.warning(
                    "[%s] sid=%s tinker asample %d: %.200s", adapter.log_prefix, session_id, r.status, text
                )
                raise RuntimeError(f"tinker asample {r.status}: {text[:400]}")
            submit = await r.json(content_type=None)
        rid = submit.get("request_id")
        if not rid:
            raise RuntimeError(f"tinker asample returned no request_id: {str(submit)[:200]}")
        data = await _tinker_retrieve_future(sess, base, hdr, rid, adapter=adapter, session_id=session_id)

    seqs = data.get("sequences") or []
    if not seqs:
        raise RuntimeError(f"tinker future had no sequences: {str(data)[:200]}")
    seq = seqs[0]
    output_ids = [int(t) for t in (seq.get("tokens") or [])]
    output_log_probs = [float(x) for x in (seq.get("logprobs") or [])]
    if output_log_probs and len(output_log_probs) != len(output_ids):
        logger.warning(
            "[%s] sid=%s tinker tokens (%d) != logprobs (%d); dropping logprobs",
            adapter.log_prefix, session_id, len(output_ids), len(output_log_probs),
        )
        output_log_probs = []
    finish = {"length": "length", "stop": "stop", "abort": "abort"}.get(
        seq.get("stop_reason") or "stop", seq.get("stop_reason") or "stop"
    )
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    )


async def _tinker_retrieve_future(
    sess: aiohttp.ClientSession,
    base: str,
    headers: dict,
    request_id: str,
    *,
    adapter: BaseAdapter,
    session_id: str | None,
) -> dict:
    """Poll ``/api/v1/retrieve_future`` until the result materialises.

    TM's response carries ``sequences`` at the TOP LEVEL (not nested under
    ``sample_output``); a reply without ``sequences`` means not-ready yet, so
    back off and retry until the deadline.
    """
    poll_timeout = adapter.config.tinker.future_timeout
    delay, waited = 0.5, 0.0
    while True:
        async with sess.post(
            f"{base}/retrieve_future", json={"request_id": request_id}, headers=headers
        ) as r:
            if r.status >= 400:
                text = await r.text()
                raise RuntimeError(f"tinker retrieve_future {r.status}: {text[:400]}")
            data = await r.json(content_type=None)
        if data.get("sequences"):
            return data
        if waited >= poll_timeout:
            raise RuntimeError(f"tinker future {request_id} not ready after {poll_timeout}s")
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * 1.5, 5.0)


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
    from anyharness.adapters._common import block_from_dict  # local: _common imports common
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
    from anyharness.adapters._common import block_from_dict  # local: _common imports common
    ordered_blocks = [block_from_dict(blocks[i]) for i in block_order if i in blocks]
    return "".join(text_parts), stop_reason, in_tokens, out_tokens, ordered_blocks


async def _health(request: web.Request) -> web.Response:
    """Handler for /healthz and /v1/models readiness probes."""
    return web.json_response({"ok": True})
