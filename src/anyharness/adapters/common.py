"""Shared adapter primitives for token-capturing agent rollouts.

A protocol adapter (Anthropic / OpenAI) subclasses BaseAdapter and fills in the
wire-specific hooks (_register_routes, _session_id, _translate, _build_reply,
_respond, and optionally _preprocess_body) plus a few class attributes (logger,
log_prefix, max_token_keys, stop_keys). The session lifecycle, per-sid turn cap,
inflight-task bookkeeping and the one-turn _run_turn pipeline are inherited.

flatten_content, tool_call_dict and manager_finish_reason cover the parts both
protocols handle identically.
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
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import aiohttp
from aiohttp import web

from anyharness.parsing import parse_model_output
from anyharness.trajectory import MASK_LOGPROB, TopkLogprobs, TrajectoryManager, TurnRecord
from anyharness.adapters.types import (
    ChatDownStreamResponse,
    MessagesDownStreamResponse,
    ResponsesDownStreamResponse,
    MidStreamRequest,
    MidStreamResponse,
    make_downstream_request,
)

__all__ = ["TurnRecord", "MidStreamRequest", "MidStreamResponse"]

# anthropic-beta flags Claude Code sends that Bedrock-backed gateways (lsai)
# reject wholesale (one bad flag -> 400 for the whole request). Measured
# 2026-07-30; the other flags CC sends are accepted. Add entries as new 400s
# surface against a given upstream.
_BETA_DENYLIST: set[str] = {
    "prompt-caching-scope-2026-01-05",
    "advanced-tool-use-2025-11-20",
}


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


@dataclasses.dataclass
class Reply:
    """Output of an adapter's _build_reply, consumed by _run_turn.

    manager_message and finish_reason feed record_turn and the debug callback;
    wire is opaque to the pipeline and only the adapter's own _respond reads it.
    """

    manager_message: dict
    finish_reason: str
    wire: Any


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
        turn, top_k = await call_sglang_generate(
            prompt_ids, session, body, adapter=self._a, session_id=session_id
        )
        k = self._a.config.sglang.top_logprobs or None
        return SamplingResult(turn=turn, top_logprobs=_sglang_topk_to_typed(top_k, k or 0))


class MintUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=mint``: native ``/api/v1/asample`` + retrieve_future.
    Token-in token-out (real output_ids + logprobs)."""


    async def sample(self, messages, tools_schema, body, session, session_id,
                     *, inbound_auth=None, downstream_format="messages"):
        prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        turn, _ = await call_mint_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id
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
        turn = await call_tinker_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id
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
        turn, top_k = await call_completions(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            inbound_auth=inbound_auth or {},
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


# ===========================================================================
# Downstream (inbound) wire-format abstraction
# ===========================================================================


@runtime_checkable
class DownstreamFormat(Protocol):
    """A downstream (inbound) wire format behind the shared _run_turn pipeline.

    The mirror of :class:`SamplingUpstream` on the inbound side: each format
    (Anthropic messages / OpenAI chat-completions / OpenAI Responses) owns its
    ``translate`` (wire body -> hub-format messages + tools) and ``respond``
    (hub reply -> wire response) logic. ``_run_turn`` calls these two methods and
    never branches on a format string. Adding a downstream format = add a class
    + route wiring, no edit to the shared pipeline body.
    """

    def translate(self, body: dict) -> tuple[list[dict], list[dict] | None]: ...

    async def respond(
        self, request: "web.Request", body: dict, reply: "Reply",
        in_tok: int, out_tok: int, stream: bool,
    ) -> "web.StreamResponse": ...


class _DelegatingDownstream:
    """Base for the downstream impls: holds the adapter and delegates to its
    existing translate/respond hooks (the messages format keeps them on the
    adapter subclass; chat/responses carry their own). Mirrors
    :class:`_DelegatingUpstream`."""

    def __init__(self, adapter: "BaseAdapter") -> None:
        self._a = adapter


# The three downstream impl classes (MessagesDownstream / ChatDownstream /
# ResponsesDownstream) have moved to the per-protocol modules
# (adapters.messages / .chat / .responses) alongside the wire logic they
# delegate to. BaseAdapter.__init__ constructs them via a lazy import there
# (see below) so a top-level ``from .messages import ...`` here would cycle
# (messages top-level imports common). The lazy import keeps the cycle at bay:
# the class object is resolved only at construction time, after common.py has
# finished loading. The names remain importable from the protocol modules and
# from the per-protocol modules (messages/chat/responses), so existing ``isinstance`` checks and
# ``from anyharness.adapters.X import Y`` lines keep resolving.


def _render_token_ids(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Render a chat-message list to token ids with the served chat template."""
    # Chat templates call .items() on tool_call arguments, so a JSON *string*
    # (the OpenAI wire shape some harnesses replay) breaks rendering. Normalize
    # string arguments to dicts for the template; the tree is untouched.
    renderable = messages
    if any(isinstance(m, dict) and m.get("tool_calls") for m in messages):
        renderable = []
        for m in messages:
            if not (isinstance(m, dict) and isinstance(m.get("tool_calls"), list)):
                renderable.append(m)
                continue
            m2 = dict(m)
            m2["tool_calls"] = []
            for tc in m["tool_calls"]:
                tc2 = tc if isinstance(tc, dict) else tc
                if isinstance(tc2, dict):
                    tc2 = dict(tc2)
                    fn = tc2.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        fn = dict(fn)
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except json.JSONDecodeError:
                            fn["arguments"] = {"_raw": fn["arguments"]}
                        tc2["function"] = fn
                m2["tool_calls"].append(tc2)
            renderable.append(m2)
    enc = tokenizer.apply_chat_template(
        renderable,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
    return list(ids)


class _AttrView:
    """Read-only attribute view over a parsed JSON dict.

    ``responses_output_to_blocks`` reads the upstream payload with ``getattr``
    (it normally receives a pydantic model). When we parse a Responses body
    ourselves we hand it this instead, so nested items expose ``.type`` /
    ``.content`` while leaf parts stay plain dicts -- which that function already
    handles via its ``isinstance(part, dict)`` branches.
    """

    __slots__ = ("_d",)

    def __init__(self, d: dict) -> None:
        self._d = d

    def __getattr__(self, name: str) -> Any:
        try:
            val = self._d[name]
        except KeyError:
            raise AttributeError(name) from None
        if isinstance(val, dict):
            return _AttrView(val)
        if isinstance(val, list):
            return [_AttrView(v) if isinstance(v, dict) else v for v in val]
        return val

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"_AttrView({self._d!r})"


def flatten_content(c: Any) -> str:
    """Flatten a wire content value into a chat-template string.

    Handles both Anthropic and OpenAI block shapes. A non-list value (str /
    dict / other) is returned via str() unchanged.
    """
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return str(c)
    parts: list[str] = []
    for b in c:
        if isinstance(b, str):
            parts.append(b)
            continue
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type")
        if t in {"text", "input_text", "output_text"}:
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            parts.append(flatten_content(b.get("content")))
        elif t in {"image", "image_url", "input_image"}:
            parts.append("[image omitted]")
        elif "content" in b:
            parts.append(flatten_content(b.get("content")))
        elif "text" in b:
            parts.append(str(b.get("text") or ""))
    # join with "\n\n" to match the production converter's content_part_to_text
    # (export_covered_claude_events_to_glm52_sft.py) so dumped multi-block system
    # prompts tokenize identically to production SFT data.
    return "\n\n".join(p for p in parts if p)


def _stringify_tool_call_args(messages: list[dict]) -> list[dict]:
    """Return a copy of ``messages`` with every assistant ``tool_calls[].function.arguments``
    serialized to a JSON string (the OpenAI live-API shape).

    The tree stores arguments as a dict (HF shape), but some OpenAI-compatible
    upstreams reject dict arguments in a replayed assistant message. This is a
    wire-only transform for the chat upstream; the tree is untouched (dict).
    """
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "assistant" or not isinstance(m.get("tool_calls"), list):
            out.append(m)
            continue
        m2 = dict(m)
        tcs = []
        for tc in m["tool_calls"]:
            if isinstance(tc, dict):
                tc2 = dict(tc)
                fn = tc2.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), dict):
                    fn = dict(fn)
                    fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
                    tc2["function"] = fn
                tcs.append(tc2)
            else:
                tcs.append(tc)
        m2["tool_calls"] = tcs
        out.append(m2)
    return out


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


def _ensure_tool_call_ids(messages: list[dict]) -> list[dict]:
    """Re-synthesize missing tool_call ids and pair them onto following tool msgs.

    The tree stores tool_calls via ``tool_call_dict`` which deliberately drops the
    wire id (so a generated turn compares dict-equal to its replayed echo). But
    vLLM 0.26 requires every tool_call to carry an ``id`` and the tool message a
    matching ``tool_call_id``. We emit one positional id per assistant tool_call
    (``call_0``, ``call_1``, ...) and assign it to the next ``len(tool_calls)``
    tool messages in order — mirroring hub_to_anthropic. Tree is untouched.
    """
    out: list[dict] = []
    counter = 0
    pending: list[str] = []  # ids emitted by the last assistant turn, awaiting tool msgs
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        role = m.get("role")
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            m2 = dict(m)
            tcs = []
            pending = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    tcs.append(tc)
                    continue
                tc2 = dict(tc)
                tid = tc2.get("id") or f"call_{counter}"
                if not tc2.get("id"):
                    counter += 1
                tc2["id"] = tid
                tc2.setdefault("type", "function")
                pending.append(tid)
                tcs.append(tc2)
            m2["tool_calls"] = tcs
            out.append(m2)
        elif role == "tool":
            m2 = dict(m)
            if not m2.get("tool_call_id") and pending:
                m2["tool_call_id"] = pending.pop(0)
            out.append(m2)
        else:
            out.append(m)
    return out


def tool_call_dict(name: str, arguments: dict | None) -> dict:
    """Canonical OpenAI-shape tool call stored on manager_message.

    arguments stays a dict (not a JSON string): the chat template needs a
    mapping, and the trajectory manager matches history by dict equality, so a
    sampled leaf and its replayed echo compare equal regardless of key order.
    The wire-only tool-call id is dropped for the same reason.
    """
    return {"type": "function", "function": {"name": name, "arguments": arguments or {}}}


def manager_finish_reason(tool_uses: list[dict], raw_finish: str) -> str:
    """Finish reason stored on the manager turn: tool_calls if the turn called a
    tool, else the raw sglang finish."""
    return "tool_calls" if tool_uses else (raw_finish or "stop")


class BaseAdapter:
    """Base HTTP adapter: session lifecycle plus the shared one-turn pipeline.

    See the module docstring for the class attributes and hooks a subclass must
    supply; everything else is inherited.
    """

    logger: logging.Logger = logging.getLogger(__name__)
    log_prefix: str = "adapter"
    # body keys that cap max_new_tokens and carry stop sequences, in priority order
    max_token_keys: tuple[str, ...] = ()
    stop_keys: tuple[str, ...] = ()
    manager: Any

    def __init__(
        self,
        *,
        tokenizer,
        sglang_url,
        config=None,
        tool_parser=None,
        reasoning_parser=None,
        max_turns_per_sid: int | None = None,
        fork_threshold_tokens: int | None = None,
        debug_callback: Callable[..., None] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.sglang_url = sglang_url.rstrip("/") if isinstance(sglang_url, str) else sglang_url
        # The single source of truth for all run settings. Defaults to a Config()
        # built from the current env so direct construction (tests, probes) works
        # without passing one; the CLI passes the validated Config it built.
        if config is None:
            from anyharness.cli import Config
            config = Config()
        self.config = config
        # upstream backend: "sglang-slash-generate" (default) POSTs /generate with return_logprob;
        # "messages" forwards the raw /v1/messages body to an arbitrary messages API.
        mode = config.upstream_mode
        if mode not in (
            "sglang-slash-generate", "messages", "chat", "responses",
            "mint-slash-asample", "tinker-slash-asample", "vllm-slash-completions",
        ):
            raise ValueError(
                f"UPSTREAM_MODE={mode!r} must be 'sglang-slash-generate', 'messages', "
                "'chat', 'responses', 'mint-slash-asample', 'tinker-slash-asample', "
                "or 'vllm-slash-completions'"
            )
        self.upstream_mode = mode
        # The unified sampling backend (Protocol). Built once at construction: this is
        # the single place a mode string is read to pick an implementation — every
        # later dispatch is through self.upstream.sample(...) + isinstance(self.upstream, ServerUpstream) at finish_session.
        self.upstream = self._build_upstream(mode)
        # The three inbound (downstream) wire formats, built once: per-route
        # selection (the route handler passes the right one into _run_turn) so
        # the shared pipeline never branches on a downstream_format string.
        # Lazy import: the impl classes now live in the per-protocol modules
        # (adapters.messages/.chat/.responses), which top-level import common,
        # so importing them at module load here would cycle. Constructed at
        # __init__ time (after common.py is fully loaded) -> no cycle.
        from anyharness.adapters.messages import MessagesDownstream
        from anyharness.adapters.chat import ChatDownstream
        from anyharness.adapters.responses import ResponsesDownstream
        self.messages_downstream = MessagesDownstream(self)
        self.chat_downstream = ChatDownstream(self)
        self.responses_downstream = ResponsesDownstream(self)
        self.tool_parser = tool_parser
        self.reasoning_parser = reasoning_parser
        self.store: dict[str, Any] = {}
        self.inflight: dict[str, set[asyncio.Task]] = {}
        self.closed: set[str] = set()
        # tools_schema the model saw at rollout, keyed by sid (first-wins: tools
        # don't change within a session). Surfaced onto message-level SFT samples
        # by get_trajectory_messages so the dumped record keeps the tool defs.
        self._sid_tools: dict[str, list[dict] | None] = {}
        self.app = web.Application(client_max_size=64 * 1024 * 1024)

        # one manager shared across all sids; per-sid trees live inside it.
        # fork_threshold_tokens left None means the manager uses its own default.
        mgr_kwargs: dict[str, int] = {}
        if fork_threshold_tokens is not None:
            mgr_kwargs["fork_threshold_tokens"] = fork_threshold_tokens
        self.manager = TrajectoryManager(**mgr_kwargs)

        self.debug_callback: Callable[..., None] | None = debug_callback
        # per-sid turn cap: return 429 to kill the run once exceeded
        self.max_turns_per_sid: int | None = max_turns_per_sid
        self._sid_turn_count: dict[str, int] = {}
        # inbound auth headers (Authorization / x-api-key) captured per-turn in
        # _run_turn and forwarded to the messages upstream so it can authenticate.
        self._inbound_auth: dict[str, str] = {}
        # messages-mode only: the structured content blocks from the last upstream
        # response, so _run_turn can build a manager_message carrying tool_calls /
        # reasoning_content directly from Anthropic wire (parse_model_output can't
        # recover tool_use blocks from decoded text — it expects model-gen syntax).
        self._last_content_blocks: list[dict] = []
        # sglang-only: per-turn top-k alternative logprobs (from output_top_logprobs)
        self._last_top_logprobs: list | None = None
        # message-level upstreams: the upstream's own usage, surfaced onto
        # SamplingResult.usage so _run_turn reports truthful token counts.
        self._last_usage: dict | None = None

        self.app.router.add_get("/healthz", _health)
        self.app.router.add_get("/v1/models", _health)
        self._register_routes(self.app)

    # -- upstream dispatch ------------------------------------------------------

    def _build_upstream(self, mode: str) -> SamplingUpstream | ServerUpstream:
        """Pick the sampling backend implementation. The single mode-string read;
        every later dispatch goes through the returned object."""
        if mode == "messages":
            return MessagesUpstream(self)
        if mode == "chat":
            return ChatUpstream(self)
        if mode == "responses":
            return ResponsesUpstream(self)
        if mode == "mint-slash-asample":
            # Per-adapter cached protocol state (sampling_session_id + seq_id).
            # model_id/base_model fixed at construction; sampling_session built lazily.
            self._mint_state = {"model_id": self.config.mint.model_id or "",
                                "base_model": self.config.mint.base_model or ""}
            return MintUpstream(self)
        if mode == "tinker-slash-asample":
            # Per-adapter cached 6-step protocol state (JWT, sampling_session_id,
            # seq_id counter). base_model is fixed at construction (the served
            # model); JWT is fetched lazily on first sample + refreshed on TTL.
            self._tinker_state = {"base_model": self.config.tinker.base_model
                                  or self.config.tinker.model_id or ""}
            return TinkerUpstream(self)
        if mode == "vllm-slash-completions":
            return CompletionsUpstream(self)
        return SglangUpstream(self)  # sglang-slash-generate (default)

    def _render_prompt_for(
        self, translated: list[dict], tools_schema: list[dict] | None
    ) -> list[int]:
        """Render hub-format messages to token ids (sglang/mint). No-op when no
        tokenizer is configured (returns []); server-backed backends don't call this."""
        tok = self.tokenizer
        if tok is None:
            return []
        return _render_token_ids(translated, tok, tools=tools_schema, add_generation_prompt=True)

    def _completions_url(self) -> str:
        """The base URL for the completions upstream (SLIME_COMPLETIONS_BASE_URL),
        normalized like sglang_url. Empty string when unset (falsy, so
        _tokenize_messages_server falls back to local render)."""
        url = self.config.completions.base_url or ""
        return url.rstrip("/") if isinstance(url, str) else ""

    async def _tokenize_messages_server(
        self,
        base_url: str,
        translated: list[dict],
        tools_schema: list[dict] | None,
        session_id: str | None,
    ) -> list[int] | None:
        """Render messages to token ids via the upstream server's tokenize endpoint.

        Avoids the local tokenizer entirely when the server can render the chat
        template itself. Verified against vLLM 0.26 (``POST /tokenize`` with
        ``messages``) and sglang >= 0.5.12 (``POST /v1/tokenize`` with ``messages``).
        Returns ``None`` (caller falls back to local render) on any failure — a
        missing/old/errored endpoint is a silent degradation, not a hard error.
        """
        if not base_url:
            return None
        url = base_url.rstrip("/")
        # vLLM exposes /tokenize; sglang exposes /v1/tokenize. Try both shapes; the
        # server that doesn't recognise the path 404s and we fall back.
        for path in ("/tokenize", "/v1/tokenize"):
            payload: dict[str, Any] = {
                "messages": translated,
                "add_generation_prompt": True,
            }
            if tools_schema:
                payload["tools"] = tools_schema
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                        f"{url}{path}", json=payload,
                        headers={"Content-Type": "application/json", **self._inbound_auth},
                    ) as r:
                        if r.status >= 400:
                            continue  # try the other path / fall back
                        data = await r.json(content_type=None)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                return None
            ids = data.get("input_ids") or data.get("tokens") or []
            if isinstance(ids, list) and ids:
                self.logger.debug(
                    "[%s] sid=%s server-side tokenize -> %d ids", self.log_prefix, session_id, len(ids),
                )
                return [int(i) for i in ids]
        return None

    async def _call_upstream(
        self,
        prompt_ids: list[int],
        session: Any,
        body: dict,
        session_id: str | None,
        *,
        translated: list[dict] | None = None,
        tools_schema: list[dict] | None = None,
        inbound_auth: dict | None = None,
        downstream_format: str = "messages",
        mid: MidStreamRequest | None = None,
    ) -> SamplingResult:
        """Forward one turn to the configured upstream backend.

        ``inbound_auth`` and ``downstream_format`` are per-turn locals (not
        instance state) so concurrent requests don't clobber each other across
        the await.

        When ``mid`` (a :class:`~anyharness.adapters.types.MidStreamRequest`) is
        given it is the single typed carrier for the whole call; the legacy
        keyword arguments are unpacked from it so callers may pass either form.
        """
        if mid is None:
            mid = MidStreamRequest(
                translated=translated or [],
                tools_schema=tools_schema,
                body=body,
                prompt_ids=prompt_ids,
                inbound_auth=inbound_auth or {},
                downstream_format=downstream_format,
            )
        result = await self.upstream.sample(
            mid.translated, mid.tools_schema, mid.body, session, session_id,
            inbound_auth=mid.inbound_auth, downstream_format=mid.downstream_format,
        )
        return result

    def _anthropic_body_from_hub(
        self,
        body: dict,
        translated: list[dict] | None,
        tools_schema: list[dict] | None,
    ) -> dict:
        """Build a legal Anthropic /v1/messages body from hub-format messages.

        Used when the downstream wire format is chat/responses but the upstream
        speaks the messages API. ``max_tokens`` is required by the Anthropic API,
        so a default is supplied when the downstream body omits it (the Responses
        API spells it ``max_output_tokens``).
        """
        from anyharness.adapters.messages import (
            chat_tools_to_anthropic_tools,
            hub_to_anthropic_messages,
        )

        msgs, system = hub_to_anthropic_messages(translated or [])
        out: dict[str, Any] = {
            "model": self.config.messages.model or body.get("model") or "slime-actor",
            "messages": msgs,
            "max_tokens": int(
                body.get("max_tokens") or body.get("max_output_tokens") or 4096
            ),
        }
        if system:
            out["system"] = system
        anth_tools = chat_tools_to_anthropic_tools(tools_schema)
        if anth_tools:
            out["tools"] = anth_tools
        for k in ("temperature", "top_p", "stop_sequences"):
            if body.get(k) is not None:
                out[k] = body[k]
        return out

    async def _call_messages_upstream(
        self,
        body: dict,
        session_id: str | None,
        *,
        translated: list[dict] | None = None,
        tools_schema: list[dict] | None = None,
        inbound_auth: dict | None = None,
        downstream_format: str = "messages",
    ) -> TurnRecord:
        """Forward a /v1/messages body to an arbitrary messages-API upstream.

        When the downstream wire format is already Anthropic (``/v1/messages``),
        ``body`` is forwarded verbatim as before. When it is ``chat`` or
        ``responses``, the body is rebuilt from the hub-format ``translated``
        messages via :func:`hub_to_anthropic_messages`, because the raw body is
        not a legal ``/v1/messages`` payload: a Responses body carries ``input``
        instead of ``messages`` (hard 400 from the upstream), and a chat body
        carries OpenAI-shaped ``tools`` an Anthropic upstream will not read.

        No tokenizer round-trip is performed on the prompt (we forward ``body``
        verbatim), so ``prompt_ids`` is empty and only the assistant text is
        recovered from the upstream response. The text is re-tokenized (when a
        tokenizer is available) so :func:`parse_model_output` and the trajectory
        tree see real output tokens; ``output_log_probs`` is empty (no upstream
        logprobs). When no tokenizer is configured, ``output_ids`` is empty too
        and the tree is built purely from ``prompt_messages``/``response_message``
        (acceptable for message-level SFT).
        """
        logger = self.logger
        upstream = (self.config.messages.upstream_url or "").strip()
        if not upstream:
            raise RuntimeError(
                "UPSTREAM_MODE=messages requires SLIME_MESSAGES_UPSTREAM_URL to be set"
            )
        upstream = upstream.rstrip("/")

        # Forward the body verbatim. Streaming is honoured only to *consume* the
        # upstream response; downstream we always feed decoded text into
        # parse_model_output, so we collapse any stream to its final assistant text.
        want_stream = bool(body.get("stream"))
        if downstream_format == "messages":
            fwd_body = dict(body)
        else:
            fwd_body = self._anthropic_body_from_hub(body, translated, tools_schema)
        fwd_body["stream"] = want_stream
        # Inject thinking.display=summarized: Bedrock-backed gateways (lsai)
        # default to "omitted", which returns the thinking block with a signature
        # but an EMPTY plaintext (the reasoning text is dropped). CC asks for
        # adaptive thinking but does not set display, so we override it here so
        # the plaintext reasoning_content is actually captured. Mirrors
        # cc_log_proxy's -thinking-display summarized.
        thinking = fwd_body.get("thinking")
        if isinstance(thinking, dict):
            thinking["display"] = "summarized"
        elif fwd_body.get("thinking") is None and isinstance(fwd_body.get("messages"), list):
            fwd_body["thinking"] = {"type": "adaptive", "display": "summarized"}
        timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
        finish_reason = "stop"
        text = ""
        usage_out = 0
        content_blocks: list[dict] = []
        try:
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.post(
                    f"{upstream}/v1/messages",
                    json=fwd_body,
                    headers={"Content-Type": "application/json", **self._inbound_auth},
                ) as r:
                    if r.status >= 400:
                        detail = await r.text()
                        logger.warning(
                            "[%s] sid=%s messages upstream %d: %.200s",
                            self.log_prefix,
                            session_id,
                            r.status,
                            detail,
                        )
                        raise RuntimeError(f"messages upstream {r.status}: {detail[:400]}")
                    if want_stream and r.headers.get("Content-Type", "").startswith("text/event-stream"):
                        text, finish_reason, usage_in, usage_out, content_blocks = await _consume_messages_sse(r)
                    else:
                        data = await r.json(content_type=None)
                        text, finish_reason, usage_in, usage_out, content_blocks = _parse_messages_json(data)
        except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.debug(
                "[%s] sid=%s messages upstream aborted: %s",
                self.log_prefix,
                session_id,
                type(e).__name__,
            )
            raise

        # Map Anthropic stop_reason -> sglang finish_reason shape.
        finish = {
            "max_tokens": "length",
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }.get(finish_reason, finish_reason or "stop")

        tok = self.tokenizer
        output_ids: list[int] = []
        if tok is not None and text:
            try:
                output_ids = list(tok.encode(text, add_special_tokens=False))
            except Exception:
                logger.debug("[%s] sid=%s tokenizer.encode failed; output_ids empty", self.log_prefix, session_id)
                output_ids = []

        # Stash the upstream's own usage for MessagesUpstream.sample to surface onto
        # SamplingResult (input_tokens isn't parsed by _parse_messages_json yet, so
        # only output_tokens is truthful here; input falls back to local render).
        if usage_out or usage_in:
            self._last_usage = {"output_tokens": int(usage_out), "input_tokens": int(usage_in) if usage_in else None}
        return TurnRecord(
            prompt_ids=[],
            output_ids=output_ids,
            finish_reason=finish,
            output_log_probs=[],
        ), content_blocks

    async def _call_chat_upstream(
        self,
        translated: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: "Session",
        session_id: str | None,
        *,
        inbound_auth: dict | None = None,
    ) -> TurnRecord:
        """Route one turn to an OpenAI-compatible /v1/chat/completions endpoint.

        chat mode hands the *chat-completions* shape (the tree's internal hub
        format — already produced by ``_translate_messages``) directly to the
        upstream via aiohttp (no litellm — its request validator rejected
        standard tool_calls on vLLM 0.26). The response is re-shaped to Anthropic
        content blocks via :func:`chat_response_to_blocks`, stashed on
        ``self._last_content_blocks`` so ``_run_turn``'s messages-mode reply path
        builds the manager_message (with tool_calls / reasoning_content) and
        renders the Anthropic response back to Claude Code. Message-level only
        (no token ids / logprobs); use ``vllm-slash-completions`` /
        ``sglang-slash-generate`` / ``mint-slash-asample`` for token-level data.

        Env: ``SLIME_CHAT_BASE_URL``, ``SLIME_CHAT_API_KEY``, ``SLIME_CHAT_MODEL``
        (e.g. an OpenAI-compatible gateway). Auth from the inbound request
        (Authorization/x-api-key) is forwarded via ``api_key`` when no explicit
        key is set, so a client's own credential reaches the upstream.
        """
        from anyharness.adapters.chat import chat_response_to_blocks

        cfg = self.config.chat
        base_url = cfg.base_url or ""
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"
        model = cfg.model or "gpt-4o"
        _auth = inbound_auth if inbound_auth is not None else self._inbound_auth
        api_key = cfg.api_key or _auth.get("authorization") or ""
        # strip "Bearer " prefix if we forwarded the raw Authorization header
        if api_key.lower().startswith("bearer "):
            api_key = api_key[7:]
        if not base_url:
            raise RuntimeError("UPSTREAM_MODE=chat requires SLIME_CHAT_BASE_URL")

        args_as_dict = cfg.args_as_dict
        wire_messages = translated if args_as_dict else _stringify_tool_call_args(translated)

        payload: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
            "stream": False,
        }
        if tools_schema:
            payload["tools"] = tools_schema
        sp = SamplingParams.from_body(body, session, max_token_keys=self.max_token_keys, stop_keys=self.stop_keys)
        payload["max_tokens"] = int(sp.max_tokens)
        if sp.temperature is not None:
            payload["temperature"] = sp.temperature
        if sp.top_p is not None:
            payload["top_p"] = sp.top_p
        if sp.top_k is not None:
            payload["top_k"] = sp.top_k
        if sp.stop is not None:
            payload["stop"] = sp.stop

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
        headers.update(extra)

        timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.post(f"{base_url}/chat/completions", json=payload, headers=headers) as resp:
                    if resp.status >= 400:
                        text = await resp.text()
                        raise RuntimeError(f"chat upstream {resp.status}: {text[:400]}")
                    data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            self.logger.warning("[%s] sid=%s chat upstream failed: %s", self.log_prefix, session_id, exc)
            raise
        except Exception as exc:
            self.logger.warning("[%s] sid=%s chat upstream failed: %s", self.log_prefix, session_id, exc)
            raise

        blocks, stop_reason = chat_response_to_blocks(_AttrView(data))
        self._last_content_blocks = blocks
        # Surface the upstream's own usage so SamplingResult.usage reports
        # truthful prompt/completion token counts instead of len(local render)/0.
        u = data.get("usage")
        if isinstance(u, dict):
            self._last_usage = {
                "input_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("completion_tokens"),
            }

        # Chat is message-level only: no token ids, no logprobs. Token-level data
        # comes from sglang-slash-generate / vllm-slash-completions / mint.
        # map Anthropic stop_reason -> sglang finish_reason shape (tool_use->tool_calls etc.)
        finish = {
            "max_tokens": "length",
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }.get(stop_reason, stop_reason or "stop")
        return TurnRecord(
            prompt_ids=[], output_ids=[], finish_reason=finish, output_log_probs=[]
        )

    async def _call_responses_upstream(
        self,
        translated: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: "Session",
        session_id: str | None,
        *,
        inbound_auth: dict | None = None,
    ) -> TurnRecord:
        """Route one turn to an OpenAI-compatible /v1/responses endpoint.

        responses mode targets vLLM's /v1/responses endpoint (the only one that
        implements logprobs on the Responses API). The chat-completions hub shape
        is adapted to the Responses API input format, the response is re-shaped
        to Anthropic content blocks, and logprobs are extracted from
        output_text.logprobs.

        Env: ``SLIME_RESPONSES_BASE_URL``, ``SLIME_RESPONSES_API_KEY``,
        ``SLIME_RESPONSES_MODEL``. ``SLIME_RESPONSES_LOGPROBS=1`` enables
        ``include=["message.output_text.logprobs"]``;
        ``SLIME_RESPONSES_TOP_LOGPROBS=N`` sets top-k.
        """
        from anyharness.adapters.responses import responses_output_to_blocks

        cfg = self.config.responses
        base_url = cfg.base_url or ""
        model = cfg.model or "gpt-4o"
        _auth = inbound_auth if inbound_auth is not None else self._inbound_auth
        api_key = cfg.api_key or _auth.get("authorization") or ""
        if api_key.lower().startswith("bearer "):
            api_key = api_key[7:]
        if not base_url:
            raise RuntimeError("UPSTREAM_MODE=responses requires SLIME_RESPONSES_BASE_URL")
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"

        # Responses API uses `input` (messages or string) instead of `messages`.
        include = []
        want_logprobs = cfg.logprobs
        if want_logprobs:
            include.append("message.output_text.logprobs")
        top_k = cfg.top_logprobs

        payload: dict[str, Any] = {
            "model": model,
            "input": translated,  # Responses API accepts chat messages as input
        }
        if tools_schema:
            # Tools arrive in the OpenAI chat-completions shape
            # ({type:function, function:{name,description,parameters}}) because the
            # hub format is chat-shaped. The Responses API wants them FLAT
            # ({type:function, name, description, parameters}).
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}},
                }
                for t in tools_schema
                if isinstance(t, dict) and t.get("function")
            ]
        sp = SamplingParams.from_body(body, session, max_token_keys=self.max_token_keys, stop_keys=self.stop_keys)
        payload["max_output_tokens"] = int(sp.max_tokens)
        if sp.temperature is not None:
            payload["temperature"] = sp.temperature
        if sp.top_p is not None:
            payload["top_p"] = sp.top_p
        if sp.top_k is not None:
            payload["top_k"] = sp.top_k
        if sp.stop is not None:
            payload["stop"] = sp.stop
        if include:
            payload["include"] = include
        if top_k > 0:
            payload["top_logprobs"] = top_k

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
        headers.update(extra)

        timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(f"{base_url}/responses", json=payload, headers=headers) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    raise RuntimeError(f"responses upstream {resp.status}: {text[:400]}")
                data = await resp.json(content_type=None)

        response = _AttrView(data)
        blocks, stop_reason = responses_output_to_blocks(response)
        self._last_content_blocks = blocks
        u = data.get("usage")
        if isinstance(u, dict):
            self._last_usage = {
                "input_tokens": u.get("input_tokens"),
                "output_tokens": u.get("output_tokens"),
            }

        # extract logprobs from output_text.logprobs (if requested)
        output_log_probs: list[float] = []
        if want_logprobs:
            try:
                for item in getattr(response, "output", []) or []:
                    for content in getattr(item, "content", []) or []:
                        lp = getattr(content, "logprobs", None)
                        if lp:
                            for entry in lp:
                                val = getattr(entry, "logprob", None)
                                if val is not None:
                                    output_log_probs.append(float(val))
            except (AttributeError, TypeError):
                pass

        # Same TITO requirement as the chat path: the Responses API exposes no
        # token-id field, so captured logprobs are always dropped here rather than
        # paired with re-derived ids. Passing None keeps that explicit (and logged).
        output_log_probs = []  # Responses API exposes no token ids; no logprobs.
        output_ids = []

        finish = {
            "max_tokens": "length",
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }.get(stop_reason, stop_reason or "stop")
        return TurnRecord(
            prompt_ids=[], output_ids=output_ids, finish_reason=finish, output_log_probs=output_log_probs
        )

    def _recover_text_tool_calls(
        self, blocks: list[dict], tools_schema: list[dict] | None
    ) -> list[dict]:
        """Promote tool calls the upstream left as raw text into ``tool_use`` blocks.

        An upstream that has no tool parser configured (or that does not recognise
        the model's tool syntax) returns the call as literal text such as
        ``<tool_call>read<arg_key>file_path</arg_key>...</tool_call>``. Downstream
        that reads as an assistant message with no tool call at all, so the agent
        loops asking for a file it never receives.

        Only applied when the upstream returned NO structured ``tool_use`` block and
        the text carries the marker, so a well-behaved upstream is untouched.
        """
        if not tools_schema or not blocks:
            return blocks
        if any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks):
            return blocks
        if not any(
            isinstance(b, dict) and b.get("type") == "text" and "<tool_call>" in (b.get("text") or "")
            for b in blocks
        ):
            return blocks

        from anyharness.parsing import parse_xml_tool_uses

        out: list[dict] = []
        recovered = 0
        for b in blocks:
            if not (isinstance(b, dict) and b.get("type") == "text"):
                out.append(b)
                continue
            cleaned, tool_uses = parse_xml_tool_uses(b.get("text") or "", tools_schema)
            if not tool_uses:
                out.append(b)
                continue
            if cleaned.strip():
                out.append({"type": "text", "text": cleaned})
            for tu in tool_uses:
                recovered += 1
                out.append({
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:16]}",
                    "name": tu["name"],
                    "input": tu.get("input") or {},
                })
        if recovered:
            self.logger.info(
                "[%s] recovered %d tool call(s) from raw upstream text "
                "(upstream returned no structured tool_use)",
                self.log_prefix,
                recovered,
            )
        return out

    def _reply_from_content_blocks(
        self, blocks: list[dict], finish: str, tools_schema: list[dict] | None
    ) -> "Reply":
        """Build a Reply directly from Anthropic-structured content blocks.

        Messages-mode only: the upstream (an Anthropic-compatible API) returns
        canonical content blocks (text/thinking/tool_use), not model-generation
        text. We convert them to a manager_message in OpenAI chat shape — the same
        shape the tree stores and the SFT dump emits — so tool_calls and
        reasoning_content are preserved. The wire reply (Anthropic blocks + SSE
        rendering) is left to the adapter's _respond, which re-renders from the
        original body; here we only populate what the trajectory records.
        """
        from anyharness.adapters._common import _build_reply_parts_from_blocks  # local to avoid cycle

        blocks = self._recover_text_tool_calls(blocks, tools_schema)
        manager_message, stop_reason = _build_reply_parts_from_blocks(blocks, finish)
        # manager_finish_reason: tool_calls if any tool_use present, else the raw finish
        has_tool_use = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in blocks)
        fr = "tool_calls" if has_tool_use else (finish or "stop")
        return Reply(manager_message=manager_message, finish_reason=fr, wire=(blocks, stop_reason))


    # -- wire hooks (subclass overrides) -------------------------------------

    def _register_routes(self, app: web.Application) -> None:
        """Register the protocol's POST route(s) and bind self._run_turn."""
        raise NotImplementedError

    def _session_id(self, request: web.Request, body: dict) -> str:
        raise NotImplementedError

    def _preprocess_body(self, body: dict) -> None:
        """Mutate the parsed body in place before sid resolution (default no-op)."""

    def _translate(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        """Return (chat_messages, tools_schema) from the wire body."""
        raise NotImplementedError

    def _build_reply(self, parsed, raw_finish: str, translated: list[dict], tools_schema: list[dict] | None) -> Reply:
        """Pack parsed model output into a Reply."""
        raise NotImplementedError

    async def _respond(
        self,
        request: web.Request,
        body: dict,
        reply: Reply,
        in_tok: int,
        out_tok: int,
        stream: bool,
    ) -> web.StreamResponse:
        raise NotImplementedError

    # -- session lifecycle ---------------------------------------------------

    def open_session(
        self,
        sid: str,
        *,
        sampling_defaults: dict | None = None,
        max_context_tokens: int = 0,
    ) -> None:
        """Register a fresh per-sid Session; sids must be unique."""
        if sid in self.store:
            raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
        self.store[sid] = Session(
            sampling_defaults=dict(sampling_defaults or {}),
            max_context_tokens=int(max_context_tokens or 0),
        )

    async def shutdown_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        """Mark a sid closed and drain its in-flight turn tasks."""
        self.closed.add(sid)
        tasks = [t for t in self.inflight.pop(sid, ()) if not t.done()]
        if not tasks:
            return

        async def _drain() -> None:
            _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        loop = tasks[0].get_loop()
        try:
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_drain(), loop))
        except Exception:
            self.logger.exception("[%s] sid=%s shutdown drain failed", self.log_prefix, sid)

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list:
        """Drain a session's trajectory into fully-formed Sample objects.

        Waits out in-flight requests for the sid, linearises the per-sid tree,
        then decodes each sample's trained tail into .response (the manager is
        tokenizer-free, so the adapter that owns the tokenizer fills this in).
        Idempotent: a second call for an already-popped sid returns [].
        """
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        session = self.store.pop(sid, None)
        max_sample_tokens = int(getattr(session, "max_context_tokens", 0) or 0) if session is not None else 0

        # messages mode carries no tokens (output_ids == []): the token-level
        # get_trajectory would return [] -- and it pops the per-sid tree while
        # doing so, leaving nothing for a message-level fallback to read. So in
        # ServerUpstream backends (messages/chat/responses) carry no tokens
        # (output_ids == []): the token-level get_trajectory would return [] and
        # pop the per-sid tree while doing so, leaving nothing for a message-level
        # fallback. Branch to the message-level path BEFORE touching get_trajectory.
        if isinstance(self.upstream, ServerUpstream):
            return self._finish_messages_session(
                sid, base_sample=base_sample, reward=reward, extra_metadata=extra_metadata
            )

        samples = self.manager.get_trajectory(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            max_sample_tokens=max_sample_tokens,
        )
        for s in samples:
            rlen = int(s.response_length or 0)
            s.response = (
                self.tokenizer.decode(s.tokens[-rlen:], skip_special_tokens=False) if rlen and s.tokens else ""
            )
            # attach per-turn top-k logprobs from the last sglang turn (if collected)
            if self._last_top_logprobs is not None:
                s.output_top_logprobs = self._last_top_logprobs
        self._last_top_logprobs = None
        return samples

    def _finish_messages_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
    ) -> list:
        """Message-level SFT fallback: linearize the per-sid tree into message
        ``Sample`` objects (one per routing leaf). Lazily imported to avoid a
        circular import (``message_dump`` imports ``types`` only, but keeping
        the import local documents the fallback boundary)."""
        from anyharness.message_dump import get_trajectory_messages

        # Surface the tools_schema the model saw this session onto the dumped
        # Sample. tools_schema is keyed by sid on the adapter; node.metadata
        # carries it too (per-turn), so the dump can fall back to the chain.
        tools_schema = self._sid_tools.get(sid)
        md = dict(extra_metadata or {})
        if tools_schema is not None and "tools" not in md:
            md["tools"] = tools_schema
        samples = get_trajectory_messages(
            self.manager,
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=md,
        )
        # consumed: drop the sid-keyed tools cache too
        self._sid_tools.pop(sid, None)
        return samples

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        self.store.pop(sid, None)
        self._sid_tools.pop(sid, None)
        self.manager.drop_session(sid)

    # -- shared request pipeline ---------------------------------------------

    def _check_turn_cap(self, sid: str) -> web.Response | None:
        """Enforce max_turns_per_sid, returning a 429 response once exceeded.

        Increments the per-sid counter as a side effect when under the cap.
        """
        cap = self.max_turns_per_sid
        if cap is None:
            return None
        prior = self._sid_turn_count.get(sid, 0)
        if prior >= cap:
            self.logger.warning("[%s] sid=%s exceeded max_turns_per_sid=%d; killing run", self.log_prefix, sid, cap)
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_error",
                        "message": (f"adapter: sid {sid!r} exceeded max_turns_per_sid={cap}; killing run"),
                    }
                },
                status=429,
            )
        self._sid_turn_count[sid] = prior + 1
        return None

    def _run_debug_callback(self, sid, translated, tools_schema, manager_message, turn) -> None:
        """Run the optional debug-only data dump callback; unset in production."""
        callback = self.debug_callback
        if callback is None:
            return
        try:
            callback(sid, translated, tools_schema, manager_message, turn)
        except Exception:
            self.logger.exception("debug_callback failed (sid=%s)", sid)

    async def _run_turn(self, request: web.Request, *, downstream: DownstreamFormat | None = None) -> web.StreamResponse:
        """One full agent turn: translate -> sglang -> parse -> append -> respond.

        The wire-specific steps are delegated to ``downstream`` (a
        :class:`DownstreamFormat` object carrying the format's translate +
        respond logic); the rest (sid resolution, closed/cap guards, inflight
        tracking, record_turn) is shared across protocols. The route handler
        passes the right downstream object in; the pipeline never branches on a
        format string.
        """
        if downstream is None:
            downstream = self.messages_downstream
        body = await request.json()
        self._preprocess_body(body)
        sid = self._session_id(request, body)
        if sid in self.closed:  # session drained; refuse stragglers
            self.logger.debug("[%s] sid=%s request after session closed", self.log_prefix, sid)
            return web.Response(status=503, text="session closed")
        capped = self._check_turn_cap(sid)
        if capped is not None:
            return capped

        tok = self.tokenizer
        s = self.store.setdefault(sid, Session())
        task = asyncio.current_task()
        self.inflight.setdefault(sid, set()).add(task)
        t0 = time.monotonic()
        try:
            # --- DownStreamRequest: wrap the inbound body + its format tag ----
            # The format tag is resolved once here (single isinstance dispatch
            # via make_downstream_request); the pipeline never branches on a
            # format string after this. translate() delegates to the downstream
            # object that already owns the wire-specific translation.
            ds_req = make_downstream_request(downstream, body)
            translated, tools_schema = ds_req.translate()
            prompt_ids = (
                _render_token_ids(translated, tok, tools=tools_schema, add_generation_prompt=True)
                if tok is not None else []
            )

            # Pass the inbound auth headers (Authorization / x-api-key) through to
            # the messages upstream so the upstream can authenticate the request.
            # In messages mode we forward the body verbatim, so the client's own
            # credentials are the right ones to present upstream.
            # Captured as a LOCAL (not self.) so concurrent requests don't clobber
            # each other's auth across the await in _call_upstream.
            inbound_auth = {
                k: v
                for k, v in request.headers.items()
                if k.lower() in ("authorization", "x-api-key", "x-goog-api-key", "anthropic-version")
            }
            # Capture and sanitize anthropic-beta: Claude Code sends flags the
            # upstream gateway rejects wholesale (one bad flag -> 400 for the
            # whole request). Forward only accepted flags; drop the denylist.
            beta = request.headers.get("anthropic-beta")
            if beta:
                kept = [f.strip() for f in beta.split(",")
                        if f.strip() and f.strip() not in _BETA_DENYLIST]
                if kept:
                    inbound_auth["anthropic-beta"] = ",".join(kept)
            # messages-mode forwards the body verbatim, which is only valid when the
            # downstream body is already Anthropic-shaped. The format tag on
            # ds_req records the inbound wire format so _call_messages_upstream can
            # translate when it is not.
            downstream_format = ds_req.format
            # --- MidStreamRequest: the single typed carrier for the upstream call -
            mid = MidStreamRequest(
                translated=translated,
                tools_schema=tools_schema,
                body=body,
                prompt_ids=prompt_ids,
                inbound_auth=inbound_auth,
                downstream_format=downstream_format,
            )
            result = await self._call_upstream(
                mid.prompt_ids, s, mid.body, sid,
                translated=mid.translated, tools_schema=mid.tools_schema,
                inbound_auth=mid.inbound_auth, downstream_format=mid.downstream_format,
                mid=mid,
            )
            # --- MidStreamResponse: the upstream outcome the pipeline consumes ----
            # Distinct from UpStreamResponse/SamplingResult: this is the pipeline
            # view (turn + content_blocks + usage + top_logprobs).
            mid_resp = MidStreamResponse.from_result(result)
            turn = mid_resp.turn

            raw_output = (
                tok.decode(turn.output_ids, skip_special_tokens=False)
                if tok is not None and turn.output_ids else ""
            )
            parsed = parse_model_output(
                raw_output,
                tools_schema=tools_schema,
                tool_parser_name=self.tool_parser,
                reasoning_parser_name=self.reasoning_parser,
            )
            # Block-level backends (messages/chat/responses) returned Anthropic-
            # structured content blocks, which parse_model_output CANNOT recover
            # from decoded text. Build the manager_message directly from those
            # blocks so tool_calls + reasoning_content survive into the trajectory
            # (and thus the SFT dump). Token-level backends (sglang/mint) have no
            # blocks and fall through to the parsed reply (unchanged). The branch is
            # on the result shape, not on the upstream_mode string.
            if mid_resp.content_blocks:
                reply = self._reply_from_content_blocks(mid_resp.content_blocks, turn.finish_reason, tools_schema)
            else:
                reply = self._build_reply(parsed, turn.finish_reason, translated, tools_schema)
            turn = dataclasses.replace(turn, ill_formed=parsed.ill_formed)

            # Truthful usage: message-level backends report the upstream's own token counts
            # (server-rendered). Token-level backends (sglang/mint) leave usage None
            # and fall back to the locally-rendered prompt_ids / output_ids length.
            if mid_resp.usage:
                in_tok = int(mid_resp.usage.get("input_tokens") or len(prompt_ids))
                out_tok = int(mid_resp.usage.get("output_tokens") or len(turn.output_ids))
            else:
                in_tok, out_tok = len(prompt_ids), len(turn.output_ids)
            stream = body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", "")

            # --- DownStreamResponse: wrap the reply + token counts + stream flag,
            # then render via the downstream's respond (single source of truth) ----
            ds_resp = self._build_downstream_response(
                downstream, reply, in_tok, out_tok, stream
            )
            # Flush the response before recording the trajectory: a client that
            # disconnected during generation makes _respond raise here, and we
            # must not record a turn the client never received.
            try:
                response = await ds_resp.render(request, body)
            except (ConnectionResetError, asyncio.CancelledError) as e:
                self.logger.warning(
                    "[%s] sid=%s client disconnected before response flush: %s after %.1fs",
                    self.log_prefix,
                    sid,
                    type(e).__name__,
                    time.monotonic() - t0,
                )
                if isinstance(e, asyncio.CancelledError):
                    raise
                return web.Response(status=499, text="client disconnected")

            self._run_debug_callback(
                sid,
                translated,
                tools_schema,
                reply.manager_message,
                turn,
            )

            self._capture_tools_schema(sid, tools_schema)
            self.manager.record_turn(
                sid,
                turn=turn,
                prompt_messages=translated,
                response_message=reply.manager_message,
                metadata={"sid": sid, "tools": tools_schema},
            )
            return response
        finally:
            self.inflight.get(sid, set()).discard(task)

    def _build_downstream_response(
        self,
        downstream: Any,
        reply: Reply,
        in_tok: int,
        out_tok: int,
        stream: bool,
    ) -> Any:
        """Build the typed ``DownStreamResponse`` for the inbound wire format.

        Single ``isinstance`` dispatch at the response boundary (mirrors
        :func:`make_downstream_request` at the request boundary); the returned
        object's ``render`` delegates to ``downstream.respond`` so rendering
        stays in the per-protocol module — byte-identical to the previous direct
        ``downstream.respond(...)`` call.
        """
        # Lazy import: the impl classes live in the per-protocol modules which
        # import common, so a top-level import here would cycle.
        from anyharness.adapters.messages import MessagesDownstream
        from anyharness.adapters.chat import ChatDownstream

        if isinstance(downstream, MessagesDownstream):
            return MessagesDownStreamResponse(downstream, reply, in_tok, out_tok, stream)
        if isinstance(downstream, ChatDownstream):
            return ChatDownStreamResponse(downstream, reply, in_tok, out_tok, stream)
        return ResponsesDownStreamResponse(downstream, reply, in_tok, out_tok, stream)

    def _capture_tools_schema(self, sid: str, tools_schema: list[dict] | None) -> None:
        """Remember the tools_schema the model saw this turn (first-wins).

        Tools don't change within a session, so the first turn's schema is the
        canonical one. Kept on the adapter so the message-level dump path can
        surface it onto the emitted Sample (the tree node also carries it in
        record_turn metadata as a second, adapter-independent source).
        """
        if sid not in self._sid_tools:
            self._sid_tools[sid] = tools_schema


def sid_from_bearer(request: web.Request) -> str | None:
    """sid from the Authorization: Bearer <sid> header, or None if absent."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


def sid_from_body(body: dict | None) -> str | None:
    """sid from the OpenAI-shape body (metadata.session_id / user), or None."""
    if not body:
        return None
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return str(metadata["session_id"])
    if body.get("user"):
        return str(body["user"])
    return None



async def call_sglang_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
) -> TurnRecord:
    """POST one turn to sglang /generate and pack the reply into a TurnRecord.

    Module-level (not a method) so tests can monkeypatch it.
    """
    logger = adapter.logger
    sp = SamplingParams.from_body(body, session, max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys)

    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix,
                session_id,
                len(prompt_ids),
                session.max_context_tokens,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")
        sp.max_tokens = min(int(sp.max_tokens), remaining_context)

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
) -> tuple[TurnRecord, list[dict[str, float]] | None]:
    """POST one turn to a vLLM (or sglang OpenAI-serve) ``/v1/completions`` and pack
    the reply into a TurnRecord. Token-in token-out: the prompt goes out as a raw
    token-id array and ``choice.token_ids`` + ``logprobs.token_logprobs`` come back
    paired from the same response (no separate re-issue like the chat path).

    Module-level (not a method) so tests can monkeypatch it, matching
    :func:`call_sglang_generate`. The optional top-k (``top_logprobs``) is returned
    raw for ``_completions_topk_to_typed`` to convert — it is a ``list[dict[str,
    float]]`` here, not the sglang list-of-pairs shape.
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

    sp = SamplingParams.from_body(body, session, max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys)

    # context budget enforcement mirrors sglang: a prompt already over budget does
    # not hit the network.
    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None
        sp.max_tokens = min(int(sp.max_tokens), remaining_context)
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
) -> TurnRecord:
    """POST one turn to a Mint/Mint ``/api/v1/asample`` and await its future.

    Natively token-in token-out: ``prompt`` carries raw token ids and the reply's
    ``sequences[0]`` returns ``tokens`` alongside an equal-length ``logprobs``, so
    ids never round-trip through text and the TITO invariant holds by construction
    (no ``return_token_ids``-style opt-in, no vocab lookups).

    Two-step by design — ``asample`` returns ``{"request_id": ...}`` and the result
    is collected from ``/api/v1/retrieve_future``. Module-level (not a method) so
    tests can monkeypatch it, matching :func:`call_sglang_generate`.
    """
    logger = adapter.logger
    cfg = adapter.config.mint
    base = (cfg.base_url or "").rstrip("/")
    api_key = cfg.api_key or ""
    sp = SamplingParams.from_body(body, session, max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys)
    _warn_if_tokenizer_mismatched(adapter, session_id)

    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None
        sp.max_tokens = min(int(sp.max_tokens), remaining_context)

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
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": list(prompt_ids)}]},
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
    sp = SamplingParams.from_body(body, session, max_token_keys=adapter.max_token_keys, stop_keys=adapter.stop_keys)
    _warn_if_tokenizer_mismatched(adapter, session_id)

    if session.max_context_tokens > 0:
        remaining_context = session.max_context_tokens - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")
        sp.max_tokens = min(int(sp.max_tokens), remaining_context)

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
            "prompt": {"chunks": [{"type": "encoded_text", "tokens": list(prompt_ids)}]},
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
