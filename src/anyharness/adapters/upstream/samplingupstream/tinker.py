"""Tinker (Thinking Machines) ``asample`` sampling upstream: native
``/api/v1/asample`` + retrieve_future — the 6-step PJWT protocol.

Token-in token-out (TITO): ``prompt.chunks[].tokens`` carries raw token ids (and
image chunks interleaved) and the reply's ``sequences[0]`` returns ``tokens`` +
an equal-length ``logprobs``. Distinct from mint: TM's gateway requires (1) a
tml-key → JWT exchange via /auth/token, (2) /create_sampling_session before
asample, and (3) the ``x-tinker-sampling-backpressure: 1`` header — without it
asample returns "Tinker SDK is outdated". JWT + sampling_session are cached
per-adapter (JWT TTL ~60min; refreshed on a 50min guard).

Known limit: TM's asample returns only the chosen token's logprob per position —
no top-k alternatives. prompt_logprobs + topk_prompt_logprobs capture prompt-side
logprobs only.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any

import aiohttp

from anyharness.trajectory import TurnRecord
from anyharness.adapters.upstream.chunks import EncodedTextChunk
from anyharness.adapters.wire_model import to_wire
from anyharness.adapters.upstream.samplingupstream.core import (
    SamplingParams,
    SamplingResult,
    _DelegatingSamplingUpstream,
    _TINKER_JWT_REFRESH_SECS,
    _TINKER_SDK_VERSION,
    _TINKER_STAINLESS_HEADERS,
    _warn_if_tokenizer_mismatched,
)

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, TinkerUpStreamResponse

logger = logging.getLogger(__name__)


class TinkerUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=tinker-slash-asample``: Thinking Machines native
    ``/api/v1/asample`` — the 6-step PJWT protocol (client/config -> auth/token
    -> create_session -> create_sampling_session -> asample -> retrieve_future).
    Token-in token-out (real output_ids + logprobs). JWT + sampling_session are
    cached per-adapter across turns. Distinct from mint-slash-asample: TM's
    gateway requires the PJWT exchange + ``x-tinker-sampling-backpressure`` header
    that mint's two-step Bearer flow does not."""


    async def sample(self, req: "UpStreamRequest") -> "TinkerUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id = req.session, req.session_id
        prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        chunks = self._a._render_prompt_chunks_for(messages, tools_schema)
        turn = await call_tinker_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            chunks=chunks,
        )
        from anyharness.adapters.types import TinkerUpStreamResponse
        return TinkerUpStreamResponse(turn=turn)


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
    adapter: "BaseAdapter",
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
        async with sess.post(f"{base}/asample", json=to_wire(payload), headers=hdr) as r:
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
    adapter: "BaseAdapter",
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


__all__ = ["TinkerUpstream", "call_tinker_sample", "_tinker_get_session", "_tinker_retrieve_future"]
