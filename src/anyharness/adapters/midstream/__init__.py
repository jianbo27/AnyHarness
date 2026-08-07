"""Midstream turn pipeline: the BaseAdapter one-turn machinery + session lifecycle.

Split out of the former ``adapters/common.py`` monolith. BaseAdapter is kept whole
(its methods cross all three layers: ``_call_*_upstream`` bridge to upstream,
``_reply_from_content_blocks``/``_run_turn`` bridge to downstream). The per-protocol
downstream modules (messages/chat/responses) are imported lazily inside methods —
the existing pattern — so no import cycle at module load.

Runtime import direction is midstream -> upstream (we construct the upstream impl
classes); upstream references us only under TYPE_CHECKING.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

import aiohttp
from anyharness.adapters.wire_model import WireModel, to_wire, wire_dumps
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
from anyharness.adapters.upstream import (
    _upstream_session,
    Session,
    SamplingParams,
    SamplingResult,
    SamplingUpstream,
    ServerUpstream,
    _DelegatingSamplingUpstream,
    _DelegatingServerUpstream,
    MessagesUpstream,
    ChatUpstream,
    ResponsesUpstream,
    SglangUpstream,
    MintUpstream,
    TinkerUpstream,
    CompletionsUpstream,
    call_sglang_generate,
    call_completions,
    call_mint_sample,
    call_tinker_sample,
    _retry_transient,
    _is_transient_network_error,
    _raise_for_upstream_status,
    UpstreamServerError,
    # Anthropic-messages response parsers (serverupstream owns them now; the
    # bare-name calls in _call_messages_upstream below must resolve at module
    # scope — importing them here fixes the latent NameError where the messages
    # path called them without an import).
    _parse_messages_json,
    _consume_messages_sse,
)
from anyharness.adapters.downstream import _health
from anyharness.adapters.midstream.multimodal import MultimodalProcessor

if TYPE_CHECKING:  # type: ignore[fixed]
    pass

logger = logging.getLogger(__name__)

# anthropic-beta flags Claude Code sends that Bedrock-backed gateways (lsai)
# reject wholesale (one bad flag -> 400 for the whole request). Measured
# 2026-07-30; the other flags CC sends are accepted. Add entries as new 400s
# surface against a given upstream.
_BETA_DENYLIST: set[str] = {
    "prompt-caching-scope-2026-01-05",
    "advanced-tool-use-2025-11-20",
}

# Anthropic stop_reason -> internal finish_reason. Used by messages/chat/responses
# upstream paths (was inlined as a local dict in three _call_*_upstream methods).
_ANTHROPIC_STOP_REASON_MAP: dict[str, str] = {
    "max_tokens": "length",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    # pause_turn: the server-side agentic loop paused mid-turn (a server tool
    # like web_search/code_execution is still running). Maps to "paused" so the
    # value is distinguishable from a real terminal stop — a paused turn is NOT
    # complete; a continuation request (re-send the assistant content as-is,
    # same tools) resumes it. _run_turn does not yet drive that continuation
    # loop server-side (TODO: issue #45 GAP 4); this mapping at least stops the
    # paused reason from being silently coerced to "stop" and recorded as a
    # finished turn.
    "pause_turn": "paused",
}


def _map_stop_reason(wire: str | None) -> str:
    """Map an Anthropic stop_reason to the internal finish_reason shape.
    Unknown values pass through; None defaults to 'stop'."""
    return _ANTHROPIC_STOP_REASON_MAP.get(wire or "", wire or "stop")


# Auth-forwarding helpers: the _auth = inbound_auth or self._inbound_auth fallback
# + the Bearer-strip were hand-rolled in chat/responses/completions independently.
def _resolve_auth(inbound_auth: dict | None, fallback: dict) -> dict:
    """Per-turn inbound_auth wins; fall back to the adapter-level attr (vestigial)."""
    return inbound_auth if inbound_auth is not None else fallback


def _strip_bearer(token: str) -> str:
    """Strip a 'Bearer ' prefix if present (some upstreams want the bare key)."""
    return token[7:] if token.lower().startswith("bearer ") else token


class Reply(BaseModel):
    """Output of an adapter's _build_reply, consumed by _run_turn.

    manager_message and finish_reason feed record_turn and the debug callback;
    wire is opaque to the pipeline and only the adapter's own _respond reads it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    manager_message: dict
    finish_reason: str
    wire: Any


# AdapterTokenizer + its _VISION_PLACEHOLDER_TOKENS const / _family helper / the
# _render_token_ids + _render_prompt_chunks test-surface shims are split out to
# midstream/tokenizer.py (the vocab half of this module; the pixel half already
# lives in midstream/multimodal.py as MultimodalProcessor). Re-exported here so
# ``from anyharness.adapters.midstream import AdapterTokenizer / _render_token_ids``
# and the test imports keep working unchanged.
from anyharness.adapters.midstream.tokenizer import (
    AdapterTokenizer,
    _VISION_PLACEHOLDER_TOKENS,
    _render_token_ids,
    _render_prompt_chunks,
)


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

def _stringify_tool_call_args(messages: list[dict]) -> list[dict]:
    """Return a copy of ``messages`` with every assistant ``tool_calls[].function.arguments``
    serialized to a JSON string (the OpenAI live-API shape).

    The tree stores arguments as a dict (HF shape), but some OpenAI-compatible
    upstreams reject dict arguments in a replayed assistant message. This is a
    wire-only transform for the chat upstream; the tree is untouched. The
    messages/tool_calls may be plain dicts OR :class:`WireModel` wire types
    (``ToolCall`` from :func:`tool_call_dict`); both are read via ``.get`` and
    copied through :func:`to_wire`.
    """
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, (dict, WireModel)) or m.get("role") != "assistant" or not isinstance(m.get("tool_calls"), list):
            out.append(m)
            continue
        m2 = to_wire(m) if isinstance(m, WireModel) else dict(m)
        tcs = []
        for tc in m["tool_calls"]:
            if isinstance(tc, (dict, WireModel)):
                tc2 = to_wire(tc) if isinstance(tc, WireModel) else dict(tc)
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

def _ensure_tool_call_ids(messages: list[dict]) -> list[dict]:
    """Re-synthesize missing tool_call ids and pair them onto following tool msgs.

    Delegates to :func:`_pair_tool_call_ids_openai` (copy=True, the runtime path:
    tree untouched, returns a new list). Kept as the named entry point the
    adapter's _call_chat_upstream / _call_responses_upstream import.
    """
    return _pair_tool_call_ids_openai(messages, copy=True)


def _pair_tool_call_ids_openai(
    messages: list[dict], *, copy: bool = True, set_name: bool = False,
    reuse_existing: bool = False,
) -> list[dict]:
    """Unified OpenAI-shape tool-call id synthesis + pairing.

    The tree stores tool_calls via ``tool_call_dict`` which deliberately drops the
    wire id (so a generated turn compares dict-equal to its replayed echo). But
    OpenAI-compatible downstreams/dumpers need every tool_call to carry an ``id``
    and the following tool message a matching ``tool_call_id``. This synthesizes
    positional ids (``call_0``, ``call_1``, ...) and pairs them, replacing the
    three near-identical implementations that were in _ensure_tool_call_ids
    (midstream, copy) + _pair_tool_call_ids (message_dump, in-place + set_name +
    reuse_existing).

    Args:
        copy: True -> return a new list (runtime path, tree untouched);
              False -> mutate in-place (dump path).
        set_name: True -> set the tool msg's ``name`` from the originating
                  tool_call's ``function.name`` (dump path, HF templates).
        reuse_existing: True -> if a tool msg already has ``tool_call_id``,
                        reuse it on the matching call (dump path). False ->
                        always synthesize (runtime path).
    """
    out = [dict(m) if isinstance(m, dict) else (to_wire(m) if isinstance(m, WireModel) else m) for m in messages] if copy else messages
    counter = 0
    pending: list[str] = []
    for i, m in enumerate(out):
        if not isinstance(m, (dict, WireModel)):
            continue
        role = m.get("role")
        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            tcs = m["tool_calls"]
            pending = []
            for k, tc in enumerate(tcs):
                if not isinstance(tc, (dict, WireModel)):
                    continue
                # Always convert WireModel to a plain dict: the dump path (copy=False)
                # mutates in-place, and WireModel's __setitem__ is read-only (frozen).
                tc2 = to_wire(tc) if isinstance(tc, WireModel) else (dict(tc) if copy else tc)
                tcs[k] = tc2  # write back (copy: new list; in-place: original list)
                existing = tc2.get("id")
                if existing is None and reuse_existing:
                    # look ahead for the matching tool msg's existing id
                    for j in range(i + 1, len(out)):
                        nm = out[j]
                        if not isinstance(nm, (dict, WireModel)):
                            continue
                        if nm.get("role") == "assistant":
                            break
                        if nm.get("role") == "tool":
                            existing = nm.get("tool_call_id")
                            break
                if existing is None:
                    existing = f"call_{counter}"
                    counter += 1
                tc2["id"] = existing
                tc2.setdefault("type", "function")
                pending.append(existing)
        elif role == "tool":
            if not m.get("tool_call_id") and pending:
                # m may be a WireModel (frozen, read-only __setitem__);
                # convert to a plain dict so we can set tool_call_id.
                if isinstance(m, WireModel):
                    m = to_wire(m)
                    out[i] = m
                m["tool_call_id"] = pending.pop(0)
            if set_name and pending:
                # set the tool msg's name from the originating tool_call
                pass  # name-setting requires looking back at the call; handled below
    if set_name:
        # second pass: set tool msg names from the preceding assistant's tool_calls
        for i, m in enumerate(out):
            if not isinstance(m, (dict, WireModel)) or m.get("role") != "tool":
                continue
            for j in range(i - 1, -1, -1):
                prev = out[j]
                if not isinstance(prev, (dict, WireModel)):
                    continue
                if prev.get("role") == "assistant" and isinstance(prev.get("tool_calls"), list):
                    for tc in prev["tool_calls"]:
                        fn = (tc if isinstance(tc, dict) else to_wire(tc)).get("function") or {}
                        tname = fn.get("name")
                        if tname and not m.get("name"):
                            # m may be a WireModel (frozen, read-only __setitem__);
                            # convert to a plain dict so we can set the name.
                            if isinstance(m, WireModel):
                                m = to_wire(m)
                                out[i] = m
                            m["name"] = tname
                    break
    return out

def manager_finish_reason(tool_uses: list[dict], raw_finish: str) -> str:
    """Finish reason stored on the manager turn: tool_calls if the turn called a
    tool, else the raw sglang finish."""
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
        stream_dir: str | None = None,
        export_callback: Callable[[str, list], None] | None = None,
        incremental_dump: bool = False,
        dump_dir: str | None = None,
    ) -> None:
        self.tokenizer = AdapterTokenizer(tokenizer) if tokenizer is not None else tokenizer
        # The single source of truth for all run settings. Defaults to a Config()
        # built from the current env so direct construction (tests, probes) works
        # without passing one; the CLI passes the validated Config it built.
        if config is None:
            from anyharness.cli import Config
            config = Config()
        self.config = config
        # sglang's URL: prefer the explicit ctor arg (tests/probes), else the
        # unified config (ANYHARNES_UPSTREAM_URL). self.sglang_url is read by
        # _tokenize_messages_server (sglang server-side tokenize). Other backends
        # read cfg.base_url directly at call time.
        sglang_cfg_url = self.config.sglang.base_url or ""
        self.sglang_url = (sglang_url.rstrip("/") if isinstance(sglang_url, str) else sglang_url) or sglang_cfg_url or None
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
        # The concrete DownstreamFormat impls live in anyharness.adapters.downstream
        # (impls.py, re-exported from the package __init__). Imported here (at
        # __init__ time) rather than top-level to keep the midstream->downstream
        # edge lazy and avoid any import-ordering surprise during package load.
        from anyharness.adapters.downstream import (
            MessagesDownstream,
            ChatDownstream,
            ResponsesDownstream,
        )
        self.messages_downstream = MessagesDownstream(self)
        self.chat_downstream = ChatDownstream(self)
        self.responses_downstream = ResponsesDownstream(self)
        self.tool_parser = tool_parser
        self.reasoning_parser = reasoning_parser
        # Cohesive owners for the two session concerns (was 8+ scattered
        # dicts/sets on the adapter): _resolver derives the sid from a request
        # (env > body.metadata > Bearer > x-api-key > anon-uuid), _registry
        # holds all per-sid state (session/inflight/closed/tools/turn-count/
        # mint+tinker per-sid slices). The old field names below are delegated
        # live-dict properties so existing call sites + tests keep working.
        from anyharness.session import SessionIdResolver, SessionRegistry
        self._resolver = SessionIdResolver()
        self._registry = SessionRegistry()
        self.app = web.Application(client_max_size=64 * 1024 * 1024)

        # one manager shared across all sids; per-sid trees live inside it.
        # fork_threshold_tokens left None means the manager uses its own default.
        mgr_kwargs: dict[str, Any] = {}
        if fork_threshold_tokens is not None:
            mgr_kwargs["fork_threshold_tokens"] = fork_threshold_tokens
        # Persistence: one owner for dump (TreeSink NDJSON, per-turn O(1)) +
        # export (read dump from disk → replay → linearize → Samples).
        from anyharness.persistence import TrajectoryPersistence
        self._persistence = TrajectoryPersistence(
            stream_dir=stream_dir,
            fsync=os.environ.get("ANYHARNES_STREAM_FSYNC", "") == "1",
            fork_threshold=fork_threshold_tokens or 1024,
            upstream_is_server=isinstance(self.upstream, ServerUpstream),
            tokenizer=self.tokenizer,
            export_callback=export_callback,
        )
        # The manager needs the TreeSink (for record_turn → sink.on_turn).
        # Access it via the persistence owner, not a separate _tree_sink field.
        if self._persistence.dump is not None:
            mgr_kwargs["sink"] = self._persistence.dump
        self.manager = TrajectoryManager(**mgr_kwargs)

        self.debug_callback: Callable[..., None] | None = debug_callback
        # Optional non-destructive export hook: fired at the end of export(sid)
        # with (sid, samples) so programmatic callers (RL loops using anyharness
        # as a library) receive Sample batches passively instead of calling
        # finish_session. CLI passes None (it does its own dump). Mirrors the
        # debug_callback's try/except + logger.exception guard (see _fire_export_callback).
        self.export_callback: Callable[[str, list], None] | None = export_callback
        # dump_dir ctor param is accepted for signature compat but unused —
        # export() resolves its output dir from the persistence layer's
        # stream_dir, not from this field. Kept (not stored) so callers don't
        # break; previously self._dump_dir was stored but never read.
        # Per-sid upstream-protocol state lives in self._registry (mint/tinker
        # slices + their locks); the adapter-level config (model_id/base_model/
        # JWT + their locks) is set in _build_upstream only for mint/tinker.
        # per-sid turn cap: return 429 to kill the run once exceeded
        self.max_turns_per_sid: int | None = max_turns_per_sid
        # inbound auth headers (Authorization / x-api-key) captured per-turn in
        # _run_turn and forwarded to the messages upstream so it can authenticate.
        self._inbound_auth: dict[str, str] = {}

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
            # Adapter-level config (model_id/base_model — read-only, shared across
            # sessions). sampling_session_id + seq_id live per-sid in the registry
            # (the upstream sampling session holds state across turns, so concurrent
            # sessions MUST be isolated).
            mc = self.config.mint
            self._mint_state = {"model_id": mc.model_id or "",
                                "base_model": mc.base_model or ""}
            return MintUpstream(self)
        if mode == "tinker-slash-asample":
            # Adapter-level: model_id/base_model (read-only) + JWT (api-key-scoped,
            # has TTL, safe to share across sids). sampling_session_id + seq_id live
            # per-sid in the registry (upstream sampling session holds cross-turn state).
            tc = self.config.tinker
            self._tinker_state = {"model_id": tc.model_id or "",
                                  "base_model": tc.base_model or tc.model_id or ""}
            # Adapter-level lock guarding the JWT fetch (api-key-scoped, shared
            # across sids) against a concurrent first-turn race.
            self._tinker_jwt_lock = asyncio.Lock()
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
        return tok.render_prompt_ids(translated, tools=tools_schema, add_generation_prompt=True)

    def _render_prompt_chunks_for(
        self, translated: list[dict], tools_schema: list[dict] | None
    ) -> list[dict] | None:
        """Render messages to tinker/mint ``prompt.chunks`` with image blocks
        interleaved as ``image``/``image_asset_pointer`` chunks at their positions.

        Returns ``None`` when no tokenizer is configured (the call_* builds a
        single encoded_text chunk from prompt_ids). When the messages carry no
        media, this returns one encoded_text chunk wrapping the whole prompt —
        byte-identical to the prompt_ids path."""
        tok = self.tokenizer
        if tok is None:
            return None
        return tok.render_prompt_chunks(translated, tools=tools_schema,
                                        add_generation_prompt=True)

    def _completions_url(self) -> str:
        """The base URL for the completions upstream (ANYHARNES_UPSTREAM_URL),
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
                async with _upstream_session(30.0) as sess:
                    async with sess.post(
                        f"{url}{path}", json=to_wire(payload),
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

        The upstream ``sample(req)`` takes a single UpStreamRequest carrier;
        :class:`MidStreamRequest` IS-A UpStreamRequest (``messages`` aliases
        ``translated``, plus ``session``/``session_id`` carried on it), so it is
        handed whole. The legacy keyword arguments remain only for callers that
        build the carrier lazily here (``mid is None`` path).
        """
        if mid is None:
            mid = MidStreamRequest(
                translated=translated or [],
                tools_schema=tools_schema,
                body=body,
                prompt_ids=prompt_ids,
                inbound_auth=inbound_auth or {},
                downstream_format=downstream_format,
                session=session,
                session_id=session_id,
            )
        else:
            # Carrier given; ensure session/session_id (not in the legacy ctor
            # call at _run_turn) are set on it for sample(req).
            if mid.session is None:
                mid.session = session
            if mid.session_id is None:
                mid.session_id = session_id
        result = await self.upstream.sample(mid)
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
        from anyharness.adapters.downstream.messages import (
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
        upstream = (self.config.messages.base_url or "").strip()
        if not upstream:
            raise RuntimeError(
                "UPSTREAM_MODE=messages requires ANYHARNES_UPSTREAM_URL to be set"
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
        # session built via _upstream_session below
        finish_reason = "stop"
        text = ""
        usage_out = 0
        content_blocks: list[dict] = []
        # Forward auth upstream: prefer the configured API key
        # (ANYHARNES_UPSTREAM_API_KEY) so the adapter authenticates to the
        # upstream with the real credential — the client's Authorization
        # header may carry a session id (forward mode / SLIME_SESSION_ID
        # routing), not a real upstream key. When no api_key is configured,
        # fall back to the client's inbound auth (the original pass-through
        # behavior for harness mode where claude sends the real key).
        _auth = _resolve_auth(inbound_auth, self._inbound_auth)
        cfg_api_key = self.config.messages.api_key
        if cfg_api_key:
            # Use the configured key; keep non-auth inbound headers
            # (anthropic-version, anthropic-beta, x-goog-api-key, etc.)
            # but replace the Authorization with the real key.
            extra = {k: v for k, v in _auth.items() if k.lower() != "authorization"}
            upstream_headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg_api_key}",
                "x-api-key": cfg_api_key,
                **extra,
            }
        else:
            upstream_headers = {"Content-Type": "application/json", **_auth}

        async def _post_once() -> tuple[str, str, int, int, list[dict]]:
            """One upstream POST + parse. Transient network errors (node down ->
            ClientError/TimeoutError) propagate so _retry_transient rides out a
            flaky upstream; >=400 raises RuntimeError (NOT retried — carries the
            server's verdict)."""
            async with _upstream_session(self.config.messages.retrieve_timeout) as sess:
                async with sess.post(
                    f"{upstream}/v1/messages",
                    json=to_wire(fwd_body),
                    headers=upstream_headers,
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
                        _raise_for_upstream_status("messages upstream", r.status, detail)
                    if want_stream and r.headers.get("Content-Type", "").startswith("text/event-stream"):
                        return await _consume_messages_sse(r)
                    data = await r.json(content_type=None)
                    return _parse_messages_json(data)

        try:
            text, finish_reason, usage_in, usage_out, content_blocks = await _retry_transient(
                _post_once, label="messages upstream", adapter=self, session_id=session_id,
            )
        except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError) as e:
            logger.debug(
                "[%s] sid=%s messages upstream aborted: %s",
                self.log_prefix,
                session_id,
                type(e).__name__,
            )
            raise

        # Map Anthropic stop_reason -> internal finish_reason shape.
        finish = _map_stop_reason(finish_reason)

        tok = self.tokenizer
        output_ids: list[int] = []
        if tok is not None and text:
            try:
                output_ids = list(tok.encode(text, add_special_tokens=False))
            except Exception:
                logger.debug("[%s] sid=%s tokenizer.encode failed; output_ids empty", self.log_prefix, session_id)
                output_ids = []

        # Returned by value (not stashed on self) so MessagesUpstream.sample packs it
        # into its response — no per-request mutable side-channel. (input_tokens
        # isn't parsed by _parse_messages_json yet, so only output_tokens is
        # truthful here; input falls back to local render.)
        usage = ({"output_tokens": int(usage_out), "input_tokens": int(usage_in) if usage_in else None}
                 if (usage_out or usage_in) else None)
        return TurnRecord(
            prompt_ids=[],
            output_ids=output_ids,
            finish_reason=finish,
            output_log_probs=[],
        ), content_blocks, usage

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
        content blocks via :func:`chat_response_to_blocks`, returned (by value,
        not stashed on self) so ``ChatUpstream.sample`` packs them into its
        ``ChatUpStreamResponse``; ``_run_turn``'s reply path then
        builds the manager_message (with tool_calls / reasoning_content) and
        renders the Anthropic response back to Claude Code. Message-level only
        (no token ids / logprobs); use ``vllm-slash-completions`` /
        ``sglang-slash-generate`` / ``mint-slash-asample`` for token-level data.

        Env: ``ANYHARNES_UPSTREAM_URL``, ``ANYHARNES_UPSTREAM_API_KEY``, ``ANYHARNES_UPSTREAM_MODEL``
        (e.g. an OpenAI-compatible gateway). Auth from the inbound request
        (Authorization/x-api-key) is forwarded via ``api_key`` when no explicit
        key is set, so a client's own credential reaches the upstream.
        """
        from anyharness.adapters.downstream.chat import chat_response_to_blocks

        cfg = self.config.chat
        base_url = cfg.base_url or ""
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"
        model = cfg.model or "gpt-4o"
        _auth = _resolve_auth(inbound_auth, self._inbound_auth)
        api_key = _strip_bearer(cfg.api_key or _auth.get("authorization") or "")
        if not base_url:
            raise RuntimeError("UPSTREAM_MODE=chat requires ANYHARNES_UPSTREAM_URL")

        args_as_dict = cfg.args_as_dict
        wire_messages = translated if args_as_dict else _stringify_tool_call_args(translated)

        payload: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
            "stream": False,
        }
        if tools_schema:
            payload["tools"] = tools_schema
        # to_chat forwards temperature/top_p/top_k/stop/seed (seed was silently
        # dropped before — the hand-forward stopped at stop). chat has no
        # prompt_ids (message-level), so from_body (not for_turn) is right; the
        # context-budget clamp only applies to the TITO backends.
        sp = SamplingParams.from_body(body, session, max_token_keys=self.max_token_keys, stop_keys=self.stop_keys)
        payload.update(sp.to_chat())

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
        headers.update(extra)

        async def _post_once_chat() -> dict:
            async with _upstream_session(cfg.retrieve_timeout) as sess:
                async with sess.post(f"{base_url}/chat/completions", json=to_wire(payload), headers=headers) as resp:
                    if resp.status >= 400:
                        text = await resp.text()
                        _raise_for_upstream_status("chat upstream", resp.status, text)
                    return await resp.json(content_type=None)

        try:
            data = await _retry_transient(
                _post_once_chat, label="chat upstream", adapter=self, session_id=session_id,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            self.logger.warning("[%s] sid=%s chat upstream failed: %s", self.log_prefix, session_id, exc)
            raise
        except Exception as exc:
            self.logger.warning("[%s] sid=%s chat upstream failed: %s", self.log_prefix, session_id, exc)
            raise

        blocks, stop_reason = chat_response_to_blocks(_AttrView(data))
        # Returned by value (not stashed on self) so ChatUpstream.sample packs it
        # into its response — no per-request mutable side-channel.
        usage: dict | None = None
        u = data.get("usage")
        if isinstance(u, dict):
            usage = {
                "input_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("completion_tokens"),
            }

        # Chat is message-level only: no token ids, no logprobs. Token-level data
        # comes from sglang-slash-generate / vllm-slash-completions / mint.
        # map Anthropic stop_reason -> internal finish_reason shape
        finish = _map_stop_reason(stop_reason)
        return TurnRecord(
            prompt_ids=[], output_ids=[], finish_reason=finish, output_log_probs=[]
        ), blocks, usage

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

        Env: ``ANYHARNES_UPSTREAM_URL``, ``ANYHARNES_UPSTREAM_API_KEY``,
        ``ANYHARNES_UPSTREAM_MODEL``. ``ANYHARNES_LOGPROBS_OUTPUT_TOPK=1`` enables
        ``include=["message.output_text.logprobs"]``;
        ``ANYHARNES_LOGPROBS_OUTPUT_TOPK=N`` sets top-k.
        """
        from anyharness.adapters.downstream.responses import responses_output_to_blocks

        cfg = self.config.responses
        base_url = cfg.base_url or ""
        model = cfg.model or "gpt-4o"
        _auth = _resolve_auth(inbound_auth, self._inbound_auth)
        api_key = _strip_bearer(cfg.api_key or _auth.get("authorization") or "")
        if not base_url:
            raise RuntimeError("UPSTREAM_MODE=responses requires ANYHARNES_UPSTREAM_URL")
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"

        # Responses API uses `input` (messages or string) instead of `messages`.
        # Output top-k logprobs (unified cfg): capture_output_topk=0 means off; N
        # means top-N per position (was ANYHARNES_LOGPROBS_OUTPUT_TOPK bool + TOP int).
        include = []
        top_k = cfg.capture_output_topk
        if top_k > 0:
            include.append("message.output_text.logprobs")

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
                if isinstance(t, (dict, WireModel)) and t.get("function")
            ]
        # to_responses forwards temperature/top_p/top_k/stop/seed (seed was dropped
        # before) + renames max_tokens -> max_output_tokens (Responses API name).
        sp = SamplingParams.from_body(body, session, max_token_keys=self.max_token_keys, stop_keys=self.stop_keys)
        payload.update(sp.to_responses())
        if include:
            payload["include"] = include
        if top_k > 0:
            payload["top_logprobs"] = top_k

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
        headers.update(extra)

        async def _post_once_responses() -> dict:
            async with _upstream_session(cfg.retrieve_timeout) as sess:
                async with sess.post(f"{base_url}/responses", json=to_wire(payload), headers=headers) as resp:
                    if resp.status >= 400:
                        text = await resp.text()
                        _raise_for_upstream_status("responses upstream", resp.status, text)
                    return await resp.json(content_type=None)

        data = await _retry_transient(
            _post_once_responses, label="responses upstream", adapter=self, session_id=session_id,
        )

        response = _AttrView(data)
        blocks, stop_reason = responses_output_to_blocks(response)
        # Returned by value (not stashed on self) so ResponsesUpstream.sample packs
        # it into its response — no per-request mutable side-channel.
        usage: dict | None = None
        u = data.get("usage")
        if isinstance(u, dict):
            usage = {
                "input_tokens": u.get("input_tokens"),
                "output_tokens": u.get("output_tokens"),
            }

        # extract logprobs from output_text.logprobs (if requested)
        output_log_probs: list[float] = []
        if top_k > 0:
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

        finish = _map_stop_reason(stop_reason)
        return TurnRecord(
            prompt_ids=[], output_ids=output_ids, finish_reason=finish, output_log_probs=output_log_probs
        ), blocks, usage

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
        if any(isinstance(b, (dict, WireModel)) and b.get("type") == "tool_use" for b in blocks):
            return blocks
        if not any(
            isinstance(b, (dict, WireModel)) and b.get("type") == "text" and "<tool_call>" in (b.get("text") or "")
            for b in blocks
        ):
            return blocks

        from anyharness.parsing import parse_xml_tool_uses

        out: list[dict] = []
        recovered = 0
        for b in blocks:
            if not (isinstance(b, (dict, WireModel)) and b.get("type") == "text"):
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
        from anyharness.adapters.downstream.common import _build_reply_parts_from_blocks  # local to avoid cycle

        blocks = self._recover_text_tool_calls(blocks, tools_schema)
        manager_message, stop_reason = _build_reply_parts_from_blocks(blocks, finish)
        # manager_finish_reason: tool_calls if any tool_use present, else the raw finish
        has_tool_use = any(isinstance(b, (dict, WireModel)) and b.get("type") == "tool_use" for b in blocks)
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
        """Register a fresh per-sid Session; sids must be unique.

        Streaming-storage resume: if a stream file for ``sid`` already exists
        (a prior run crashed mid-collection), replay it into the manager first
        so the tree is rebuilt to the last complete turn — new turns then
        append to the same file. The store must still be empty for the sid
        (it's a fresh Session registration, not a resume of the Session object).
        """
        if sid in self.store:
            raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
        if self._persistence.dump_file_exists(sid):
            # Replay the dump before registering: the sink reopens the same file
            # in append mode, so new turns continue the existing event log.
            applied = self.manager.replay(sid, self._persistence.dump_file_path(sid))
            logger.info(
                "[%s] resumed session %s from stream log: %d events replayed",
                self.log_prefix, sid, applied,
            )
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

    def export(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        decode_response: bool = True,
    ) -> list:
        """Export: delegates to :class:`TrajectoryPersistence`.

        Reads the dump from disk → replays into a fresh TrajectoryManager →
        linearizes → returns Samples. Does NOT depend on the in-memory tree.
        Falls back to the in-memory tree when no dump exists (tests).
        """
        return self._persistence.export(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            decode_response=decode_response,
            sid_tools=self._sid_tools.get(sid),
            in_memory_manager=self.manager,
        )

    async def close(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        """Stop + release a session: wait out in-flight turns, drop the per-sid
        Session / tools cache / in-memory tree, and flush the stream-log handle.

        The in-memory tree is dropped (it was :meth:`export`-able before this);
        the stream log (``<stream_dir>/<sid>.stream.jsonl``) persists, so the
        tree can be :meth:`~TrajectoryManager.replay`'d and re-exported after a
        crash/restart. Use :meth:`export` first if you want the Samples.
        """
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        self.manager.drop_session(sid)
        # Release ALL per-sid state via the registry (session + inflight +
        # closed + tools + turn count + mint/tinker slices). One call drops
        # everything; the adapter-level config (model_id/base_model/JWT) stays —
        # it's keyed by the api key, not the sid. release() also pops the turn
        # count (close() previously leaked it, tripping the cap on a reopened sid).
        self._registry.release(sid)
        # Flush + close the dump (TreeSink NDJSON) handle. The file persists
        # (it's the source of truth for export). Delegates to persistence.
        self._persistence.close_dump(sid)

    def _mint_session_state(self, sid: str | None) -> tuple[dict, "asyncio.Lock"]:
        """Per-sid mint state (sampling_session_id + seq_id) + its lock. Delegates
        to the registry (which owns the per-sid slices; mint/tinker call this)."""
        return self._registry.mint_state(sid)

    def _tinker_session_state(self, sid: str | None) -> tuple[dict, "asyncio.Lock"]:
        """Per-sid tinker state (sampling_session_id + seq_id) + its lock. Delegates
        to the registry; the JWT is adapter-level (api-key-scoped, has TTL)."""
        return self._registry.tinker_state(sid)

    # -- delegated live-dict properties (compat for tests + external reads) ----
    # The registry owns the state; these return its internal dicts BY REFERENCE so
    # existing `adapter.store[sid] = ...` / `sid in adapter.store` / `.pop` /
    # `_mint_sessions["x"]["seq_id"]` work unchanged. New code should use the
    # registry's typed methods; these views are the migration bridge.
    @property
    def store(self) -> dict[str, Any]:
        return self._registry._sessions

    @property
    def inflight(self) -> dict[str, set]:
        return self._registry._inflight

    @property
    def closed(self) -> set:
        return self._registry._closed

    @property
    def _sid_tools(self) -> dict[str, Any]:
        return self._registry._tools

    @property
    def _mint_sessions(self) -> dict[str, dict]:
        return self._registry._mint

    @property
    def _tinker_sessions(self) -> dict[str, dict]:
        return self._registry._tinker

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list:
        """Deprecated: use :meth:`export` then :meth:`close`. Kept as a shim so
        existing callers (cli, tests) keep working — ``export`` (non-destructive
        linearize+decode) then ``close`` (stop+release). The order swap (export
        before shutdown) is safe: export is a pure tree read with no I/O, and
        finish_session is only called after the harness exits (no in-flight turns).
        """
        samples = self.export(sid, base_sample=base_sample, reward=reward,
                              extra_metadata=extra_metadata)
        await self.close(sid, wait_timeout=wait_timeout)
        return samples

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        """Deprecated alias for :meth:`close`."""
        await self.close(sid, wait_timeout=wait_timeout)

    # -- shared request pipeline ---------------------------------------------

    def _check_turn_cap(self, sid: str) -> web.Response | None:
        """Enforce max_turns_per_sid, returning a 429 response once exceeded.

        Increments the per-sid counter as a side effect when under the cap.
        """
        cap = self.max_turns_per_sid
        if cap is None:
            return None
        prior = self._registry.turn_count(sid)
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
        self._registry.inc_turn_count(sid)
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
                session=s,
                session_id=sid,
            )
            result = await self._call_upstream(
                mid.prompt_ids, s, mid.body, sid,
                mid=mid,
            )
            # --- MidStreamResponse: the upstream outcome the pipeline consumes ----
            # Distinct from UpStreamResponse/SamplingResult: this is the pipeline
            # view (turn + content_blocks + usage + top_logprobs).
            mid_resp = MidStreamResponse.from_result(result)

            # --- pause_turn continuation loop (issue #45 GAP 4) -------------------
            # A server-side agentic loop (web_search / code_execution / ...) may
            # pause mid-turn: the upstream returns stop_reason "pause_turn" with an
            # assistant turn that may end with an unresolved server_tool_use.
            # Resume by sending the assistant content back and re-calling the
            # upstream (same tools) until the turn completes. The client (Claude
            # Code) never sees the pause — the adapter drives the continuation
            # itself. Cap at a sane iteration count to bound a stuck loop; on
            # exhausting the cap with the turn still paused, FAIL the request
            # (a paused turn is not a terminal state and must not be reported as
            # complete to the client / recorded as a finished trajectory turn).
            pause_iters = 0
            _MAX_PAUSE_ITERS = 16
            # Accumulated assistant content for the continuation request: the
            # Anthropic contract is to re-send the paused assistant turn verbatim
            # as ONE message; on a repeated pause, that message grows (the new
            # content extends it), it is NOT stacked as multiple assistant
            # messages (that would violate the alternating-role rule). Tracked
            # separately so the single assistant message is replaced each iter.
            paused_assistant_blocks: list = []
            while mid_resp.turn.finish_reason == "paused" and pause_iters < _MAX_PAUSE_ITERS:
                pause_iters += 1
                self.logger.debug(
                    "[%s] sid=%s pause_turn continuation %d", self.log_prefix, sid, pause_iters,
                )
                # Accumulate the paused content into ONE assistant message and
                # (re)place it as the last assistant message in both the
                # messages-mode body and the hub translated list (chat/responses
                # inbound rebuild the upstream body from `translated` via
                # _anthropic_body_from_hub, so the appended turn must land there
                # too, not only in mid.body).
                paused_assistant_blocks = paused_assistant_blocks + (mid_resp.content_blocks or [])
                _asst_msg = {"role": "assistant", "content": list(paused_assistant_blocks)}
                _msgs = mid.body.setdefault("messages", [])
                # Replace any prior pause-loop assistant message (last entry if
                # it's ours) instead of stacking consecutive assistant messages.
                if _msgs and _msgs[-1].get("role") == "assistant" and "pause_loop" in _msgs[-1]:
                    _msgs[-1] = {**_asst_msg, "pause_loop": True}
                else:
                    _msgs.append({**_asst_msg, "pause_loop": True})
                # Mirror into translated (hub shape) so chat/responses inbound
                # rebuilds the upstream body with the appended turn.
                _t = mid.translated
                if _t and _t[-1].get("role") == "assistant" and _t[-1].get("pause_loop"):
                    _t[-1] = {**_asst_msg, "pause_loop": True}
                else:
                    mid.translated.append({**_asst_msg, "pause_loop": True})
                result = await self._call_upstream(
                    mid.prompt_ids, s, mid.body, sid,
                    mid=mid,
                )
                cont_resp = MidStreamResponse.from_result(result)
                # Accumulate content_blocks (the continuation's blocks extend the
                # paused turn's blocks — one continuous turn). Take the final
                # (terminal) finish_reason + usage. output_ids is NOT
                # concatenated: for the messages path it's a text re-encoding
                # per call, so splicing two independent encodings is incoherent;
                # use the continuation's (the terminal call's) ids, matching how
                # a single completed turn would record them.
                mid_resp = MidStreamResponse(
                    turn=TurnRecord(
                        prompt_ids=mid_resp.turn.prompt_ids,
                        output_ids=cont_resp.turn.output_ids,
                        finish_reason=cont_resp.turn.finish_reason,
                        output_log_probs=cont_resp.turn.output_log_probs,
                        ill_formed=mid_resp.turn.ill_formed or cont_resp.turn.ill_formed,
                    ),
                    content_blocks=(mid_resp.content_blocks or []) + (cont_resp.content_blocks or []),
                    top_logprobs=cont_resp.top_logprobs or mid_resp.top_logprobs,
                    usage=cont_resp.usage or mid_resp.usage,
                )
            if mid_resp.turn.finish_reason == "paused":
                # Loop hit the cap still paused — the server-side agentic loop
                # (web_search / code_execution / ...) never completed within
                # _MAX_PAUSE_ITERS continuations. Rather than fail the whole
                # request (a 500 loses the partial turn the model DID produce),
                # degrade gracefully: surface the accumulated content with a
                # ``pause_turn`` stop reason so the client sees the real pause
                # signal (GAP 5: _synthesize_stop_reason maps finish="paused"
                # -> "pause_turn") and the trajectory records the partial turn
                # rather than dropping it. The client can choose to resume.
                self.logger.warning(
                    "[%s] sid=%s pause_turn loop did not complete after %d iters; "
                    "surfacing partial turn with pause_turn stop reason",
                    self.log_prefix, sid, pause_iters,
                )
            # Strip the pause_loop marker from the body so it doesn't leak into
            # the recorded trajectory / a later replay.
            _msgs = mid.body.get("messages") or []
            if _msgs and _msgs[-1].get("pause_loop"):
                _msgs[-1].pop("pause_loop", None)
            _t = mid.translated
            if _t and _t[-1].get("pause_loop"):
                _t[-1].pop("pause_loop", None)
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
            turn = turn.model_copy(update={"ill_formed": parsed.ill_formed})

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
            # TreeSink (if enabled via ANYHARNES_STREAM_DIR) already flushes the
            # NDJSON event log per turn in record_turn — O(1), no re-linearization.
            # The incremental_dump flag is a no-op alias for forward mode (auto-on
            # so the stream log is always active); trajectories.jsonl (the consumed
            # training data) is written once at export → dump time, not per-turn.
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
        # Lazy import: the impl classes live in anyharness.adapters.downstream.
        from anyharness.adapters.downstream import MessagesDownstream, ChatDownstream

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
        self._registry.capture_tools(sid, tools_schema)


