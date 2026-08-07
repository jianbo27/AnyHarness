"""Mint ``asample`` sampling upstream: native ``/api/v1/asample`` + retrieve_future.

Token-in token-out (TITO): ``prompt.chunks`` carries raw token ids (and image
chunks interleaved) and the reply's ``sequences[0]`` returns ``tokens`` + an
equal-length ``logprobs``. Two-step (asample returns ``request_id``, result
collected from retrieve_future); mint's tml-key authenticates every endpoint
directly (no PJWT exchange, unlike tinker).

Multimodal (VLM) — **UNSOLVED on mint**: ``chunks`` may carry ``image``/
``image_asset_pointer`` chunks (the gateway accepts them, HTTP 200) but the
served mint checkpoints silently drop the image and the model says "I cannot see
images". See GitHub issue MindLab-Research/mint#897. The ``chunks`` kwarg is
wired so a future mint vision checkpoint works without code change.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

import aiohttp

from anyharness.trajectory import TurnRecord
from anyharness.adapters.upstream.chunks import EncodedTextChunk
from anyharness.adapters.wire_model import to_wire
from anyharness.adapters.upstream.samplingupstream.core import (
    _upstream_session,
    SamplingParams,
    SamplingResult,
    _DelegatingSamplingUpstream,
    _TINKER_SDK_VERSION,
    _warn_if_tokenizer_mismatched,
    _decode_sequences,
    _build_asample_payload,
    _check_over_budget,
    _build_sampling_session_body,
    _INITIAL_RETRY_DELAY,
    _MAX_RETRY_DELAY,
    _RETRY_DELAY_RAMP,
    _retry_transient,
    _raise_for_upstream_status,
)

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, MintUpStreamResponse

logger = logging.getLogger(__name__)


class MintUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=mint``: native ``/api/v1/asample`` + retrieve_future.
    Token-in token-out (real output_ids + logprobs)."""


    async def sample(self, req: "UpStreamRequest") -> "MintUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id = req.session, req.session_id
        prompt_ids = self._a._render_prompt_for(messages, tools_schema)
        chunks = self._a._render_prompt_chunks_for(messages, tools_schema)
        turn, _ = await call_mint_sample(
            prompt_ids, session, body, adapter=self._a, session_id=session_id,
            chunks=chunks,
        )
        from anyharness.adapters.types import MintUpStreamResponse
        return MintUpStreamResponse(turn=turn)


async def _mint_get_session(
    sess: aiohttp.ClientSession,
    base: str,
    api_key: str,
    cfg_state: dict,
    sid_state: dict,
) -> str:
    """Return the per-sid cached sampling_session_id, building it on first call.

    Mint's gateway (tinker 0.22.x protocol, pjwt_auth_enabled=false) needs a
    service session + a sampling session before asample — without them asample
    fails with "invalid resource transition from failed/closed to accept_task"
    (the LoRA resource is never loaded). No auth/token exchange (unlike tinker):
    the tml-key authenticates every endpoint directly.

    sampling_session_id is cached PER SID (``sid_state``): the upstream sampling
    session holds state across turns, so concurrent sessions MUST NOT share one
    (they'd cross-contaminate sequences / collide seq_ids). ``cfg_state`` carries
    the adapter-level config (model_id/base_model — read-only, safe to share).
    """
    ssid = sid_state.get("sampling_session_id")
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
            _raise_for_upstream_status("mint create_session", r.status, await r.text())
        session_id = (await r.json(content_type=None))["session_id"]
    # 2. create_sampling_session -> sampling_session_id (base_model loads the LoRA)
    css_body = _build_sampling_session_body(session_id, cfg_state)
    async with sess.post(f"{base}/api/v1/create_sampling_session", json=css_body, headers=hdr) as r:
        if r.status >= 400:
            _raise_for_upstream_status("mint create_sampling_session", r.status, await r.text())
        ssid = (await r.json(content_type=None))["sampling_session_id"]
    sid_state["sampling_session_id"] = ssid
    return ssid


async def call_mint_sample(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: "BaseAdapter",
    session_id: str | None = None,
    chunks: list[dict] | None = None,
) -> TurnRecord:
    """POST one turn to a Mint ``/api/v1/asample`` and await its future.

    Natively token-in token-out: ``prompt`` carries raw token ids and the reply's
    ``sequences[0]`` returns ``tokens`` alongside an equal-length ``logprobs``, so
    ids never round-trip through text and the TITO invariant holds by construction
    (no ``return_token_ids``-style opt-in, no vocab lookups).

    Two-step by design — ``asample`` returns ``{"request_id": ...}`` and the result
    is collected from ``/api/v1/retrieve_future``. Module-level (not a method) so
    tests can monkeypatch it, matching :func:`call_sglang_generate`.

    Multimodal (VLM) — **UNSOLVED on mint**: ``chunks`` may carry ``image``/
    ``image_asset_pointer`` chunks (the gateway accepts them, HTTP 200), but the
    served mint checkpoints silently drop the image — the model says "I cannot
    see images". Verified across Qwen3.5-{4B,9B} + Qwen3.6-{27B,35B-A3B} with 4
    chunk shapes (PNG/JPEG × with/without expected_tokens); all fail while
    tinker-prod with the same chunks succeeds (model describes the image,
    color-sensitive on red/green controls). Likely mint deploys text-only
    checkpoints and/or flattens to a text-only prompt; see issue
    MindLab-Research/mint#897. The ``chunks`` kwarg is wired so a future mint
    vision checkpoint works without code change.
    """
    logger = adapter.logger
    cfg = adapter.config.mint
    base = (cfg.base_url or "").rstrip("/")
    api_key = cfg.api_key or ""
    sp = _check_over_budget(prompt_ids, session, SamplingParams(), body, adapter, session_id)
    _warn_if_tokenizer_mismatched(adapter, session_id)
    if sp is None:
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None

    # Per-sid protocol state (sampling_session_id + seq counter).
    sid_state, lock = adapter._mint_session_state(session_id)
    async with lock:
        seq_id = sid_state.get("seq_id", 0)
        sid_state["seq_id"] = seq_id + 1

    headers = {"accept": "application/json", "content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key

    async def _attempt() -> dict:
        """One full mint attempt: session setup + asample submit + retrieve_future.

        seq_id is claimed ONCE before this (see the lock block above), so a
        retry reuses the same seq_id — no gap in the tinker protocol's sequence
        contract. Transient network errors (node 000 -> ClientError, hung read
        -> TimeoutError) propagate to _retry_transient, which rides out a flaky
        node; >=400 raises RuntimeError (NOT retried — carries the gateway's
        verdict). Sampling is read-only, so re-running is safe."""
        async with _upstream_session(cfg.retrieve_timeout) as sess:
            ssid = await _mint_get_session(sess, base, api_key, adapter._mint_state, sid_state)
            asample_hdr = {**headers, "x-tinker-sampling-backpressure": "1"}
            payload = _build_asample_payload(prompt_ids, sp, ssid, seq_id, cfg, chunks=chunks)
            async with sess.post(f"{base}/api/v1/asample", json=to_wire(payload), headers=asample_hdr) as r:
                if r.status >= 400:
                    text = await r.text()
                    logger.warning(
                        "[%s] sid=%s mint asample %d: %.200s", adapter.log_prefix, session_id, r.status, text
                    )
                    _raise_for_upstream_status("mint asample", r.status, text)
                submit = await r.json(content_type=None)
            request_id = submit.get("request_id")
            if not request_id:
                raise RuntimeError(f"mint asample returned no request_id: {str(submit)[:200]}")
            return await _mint_retrieve_future(
                sess, base, headers, request_id, adapter=adapter, session_id=session_id
            )

    data = await _retry_transient(
        _attempt, label="mint asample", adapter=adapter, session_id=session_id,
    )

    output_ids, output_log_probs, finish = _decode_sequences(data, adapter, session_id, "mint")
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
    adapter: "BaseAdapter",
    session_id: str | None,
) -> dict:
    """Poll ``/api/v1/retrieve_future`` until the sample result materialises.

    Two not-ready signals: (a) a 200 reply without ``sequences`` (tinker-style),
    or (b) a 408 ``{"type":"try_again","retry_after_s":N}`` (Mint-style — the
    gateway signals pending with 408, not 200). Both mean back off and retry.
    Any other >=400 status is a real error.

    Uses the shared retry constants (_INITIAL_RETRY_DELAY/_MAX_RETRY_DELAY/
    _RETRY_DELAY_RAMP) from core.py — was copy-pasted with tinker's identical loop.
    The Mint-specific 408/try_again signal with retry_after_s honoring is kept
    inline (tinker doesn't have that signal).
    """
    from anyharness.adapters.upstream.samplingupstream.core import (
        _INITIAL_RETRY_DELAY, _MAX_RETRY_DELAY, _RETRY_DELAY_RAMP,
    )
    poll_timeout = adapter.config.mint.retrieve_timeout
    delay, waited = _INITIAL_RETRY_DELAY, 0.0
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
                sleep_for = min(retry_after, _MAX_RETRY_DELAY)
                await asyncio.sleep(sleep_for)
                waited += sleep_for
                continue
            if r.status >= 400:
                text = await r.text()
                _raise_for_upstream_status("mint retrieve_future", r.status, text)
        if data.get("sequences"):
            return data
        if waited >= poll_timeout:
            raise RuntimeError(f"mint future {request_id} not ready after {poll_timeout}s")
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * _RETRY_DELAY_RAMP, _MAX_RETRY_DELAY)


__all__ = ["MintUpstream", "call_mint_sample", "_mint_get_session", "_mint_retrieve_future"]
