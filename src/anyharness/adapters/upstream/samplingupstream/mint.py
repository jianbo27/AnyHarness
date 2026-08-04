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
    SamplingParams,
    SamplingResult,
    _DelegatingSamplingUpstream,
    _TINKER_SDK_VERSION,
    _warn_if_tokenizer_mismatched,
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
            raise RuntimeError(f"mint create_session {r.status}: {(await r.text())[:300]}")
        session_id = (await r.json(content_type=None))["session_id"]
    # 2. create_sampling_session -> sampling_session_id (base_model loads the LoRA)
    css_body: dict[str, Any] = {
        "session_id": session_id, "sampling_session_seq_id": 0,
        "type": "create_sampling_session",
    }
    if cfg_state.get("model_id"):
        css_body["model_id"] = cfg_state["model_id"]
    else:
        css_body["base_model"] = cfg_state.get("base_model") or ""
    async with sess.post(f"{base}/api/v1/create_sampling_session", json=css_body, headers=hdr) as r:
        if r.status >= 400:
            raise RuntimeError(f"mint create_sampling_session {r.status}: {(await r.text())[:300]}")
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
    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    _warn_if_tokenizer_mismatched(adapter, session_id)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None

    # Per-sid protocol state (sampling_session_id + seq counter). The upstream
    # sampling session holds state across turns, so concurrent sessions MUST have
    # their own (sharing would cross-contaminate sequences / collide seq_ids).
    # cfg (model_id/base_model) stays adapter-level (read-only, shared).
    # _mint_sessions + _mint_lock are created lazily by the adapter's
    # _mint_session_state(sid) helper (test-monkeypatchable, no import cycle).
    sid_state, lock = adapter._mint_session_state(session_id)
    async with lock:
        seq_id = sid_state.get("seq_id", 0)
        sid_state["seq_id"] = seq_id + 1

    headers = {"accept": "application/json", "content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = api_key
    timeout = aiohttp.ClientTimeout(total=None, sock_read=cfg.retrieve_timeout)

    async with aiohttp.ClientSession(timeout=timeout) as sess:
        # create_session + create_sampling_session run only on first turn; cached
        # per sid afterwards (the upstream sampling session is per-sid).
        ssid = await _mint_get_session(sess, base, api_key, adapter._mint_state, sid_state)
        asample_hdr = {**headers, "x-tinker-sampling-backpressure": "1"}
        # logprobs capture (unified cfg): capture_logprobs gates the per-position
        # chosen-token prompt_logprobs; capture_prompt_topk is the prompt-side
        # top-k (0 = just chosen). Was the inverted-default bool + topk_prompt_logprobs.
        payload: dict[str, Any] = {
            "num_samples": 1,
            "prompt": {"chunks": chunks or [EncodedTextChunk.from_tokens(prompt_ids)]},
            "sampling_params": sp.to_mint(),
            "sampling_session_id": ssid,
            "seq_id": seq_id,
            "prompt_logprobs": cfg.capture_logprobs,
            "topk_prompt_logprobs": cfg.capture_prompt_topk if cfg.capture_logprobs else 0,
            "type": "sample",
        }
        async with sess.post(f"{base}/api/v1/asample", json=to_wire(payload), headers=asample_hdr) as r:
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
                raise RuntimeError(f"mint retrieve_future {r.status}: {text[:400]}")
        if data.get("sequences"):
            return data
        if waited >= poll_timeout:
            raise RuntimeError(f"mint future {request_id} not ready after {poll_timeout}s")
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * _RETRY_DELAY_RAMP, _MAX_RETRY_DELAY)


__all__ = ["MintUpstream", "call_mint_sample", "_mint_get_session", "_mint_retrieve_future"]
