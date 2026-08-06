"""sglang sampling upstream: native ``/generate`` with return_logprob.

Token-in token-out (TITO): ``input_ids`` (placeholder tokens KEPT for vision) →
``meta_info.output_token_logprobs`` (per-position ``(logprob, token_id, *text)``) +
``output_top_logprobs`` (top-k alternatives). Multimodal via the ``image_data``
field (data-URI strings paired to the ``<|image_pad|>`` run in ``input_ids``).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any

import aiohttp

from anyharness.trajectory import MASK_LOGPROB, TopkLogprobs, TurnRecord
from anyharness.adapters.upstream.samplingupstream.core import (
    _upstream_session,
    SamplingParams,
    SamplingResult,
    _DelegatingSamplingUpstream,
)

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, SglangUpStreamResponse

logger = logging.getLogger(__name__)


def _sglang_topk_to_typed(
    raw: list | None, k: int
) -> TopkLogprobs | None:
    """Convert sglang ``output_top_logprobs`` to a sentinel-padded TopkLogprobs.

    sglang returns ``list[list[(logprob, token_id, *text)]]`` per position — up
    to k alternatives (fewer when the position had fewer candidates). Older
    sglang omitted the trailing ``text`` (a 2-tuple); newer includes it (a
    3-tuple). We read only the first two elements by index so both shapes work,
    split into paired dense arrays, and pad short positions with
    ``(0, MASK_LOGPROB)`` so the pair is rectangular ``(num_tokens, k)`` — the
    Mint SDK TopkPromptLogprobs convention. None when the upstream returned no
    top-k.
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
        # sglang's per-position entry is a (logprob, token_id) pair on older
        # versions and a (logprob, token_id, text) triple on newer ones. Index
        # the first two by position so both shapes unpack the same way.
        ids = [int(p[1]) for p in position]
        lps = [float(p[0]) for p in position]
        if len(ids) < k:
            pad = k - len(ids)
            ids += [0] * pad
            lps += [MASK_LOGPROB] * pad
        token_ids.append(ids)
        logprobs.append(lps)
    return TopkLogprobs(token_ids=token_ids, logprobs=logprobs)


class SglangUpstream(_DelegatingSamplingUpstream):
    """``UPSTREAM_MODE=sglang``: native ``/generate`` with return_logprob.
    Token-level (real output_ids + logprobs); carries per-turn top-k."""


    async def sample(self, req: "UpStreamRequest") -> SglangUpStreamResponse:
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id = req.session, req.session_id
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
        k = self._a.config.sglang.capture_output_topk or None
        from anyharness.adapters.types import SglangUpStreamResponse
        return SglangUpStreamResponse(turn=turn, top_logprobs=_sglang_topk_to_typed(top_k, k or 0))


async def call_sglang_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: "BaseAdapter",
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

    cfg = adapter.config.sglang
    sglang_url = (cfg.base_url or "").rstrip("/")
    rid = uuid.uuid4().hex
    # session_id is always a real sid now (anon-<uuid> fallback, never "default"),
    # so the routing key always routes — drop the old "!= default" special-case.
    headers = {"X-SMG-Routing-Key": session_id} if session_id else None
    # session built via _upstream_session
    # output top-k logprobs: ANYHARNES_LOGPROBS_OUTPUT_TOPK=N requests the top-N
    # alternative tokens per output position from sglang (output_top_logprobs in
    # meta_info). Read from the unified config (was SLIME_TOP_LOGPROBS).
    top_logprobs_num = cfg.capture_output_topk
    try:
        async with _upstream_session(cfg.retrieve_timeout) as sess, sess.post(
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
        # top-k alternative logprobs per position: list of [(logprob, token_id, *text), ...]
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


__all__ = ["SglangUpstream", "call_sglang_generate", "_sglang_topk_to_typed"]
