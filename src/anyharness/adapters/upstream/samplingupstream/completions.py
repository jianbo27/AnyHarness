"""vLLM completions sampling upstream: ``/v1/completions`` with ``return_token_ids``.

Token-in token-out (TITO): prompt as a raw token-id array (placeholder tokens KEPT
for vision) → ``choice.token_ids`` + ``logprobs.token_logprobs`` paired from one
response. Multimodal via ``multi_modal_data.image`` (raw base64, NOT data-URIs —
vLLM decodes the base64 payload directly).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import aiohttp

from anyharness.trajectory import MASK_LOGPROB, TopkLogprobs, TurnRecord
from anyharness.adapters.upstream.samplingupstream.core import (
    _upstream_session,
    SamplingParams,
    SamplingResult,
    _DelegatingSamplingUpstream,
    _retry_transient,
    _raise_for_upstream_status,
)

if TYPE_CHECKING:
    from anyharness.adapters.midstream import BaseAdapter
    from anyharness.adapters.types import UpStreamRequest, CompletionsUpStreamResponse

logger = logging.getLogger(__name__)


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


    async def sample(self, req: "UpStreamRequest") -> "CompletionsUpStreamResponse":
        messages, tools_schema, body = req.messages, req.tools_schema, req.body
        session, session_id, inbound_auth = req.session, req.session_id, req.inbound_auth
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
        k = self._a.config.completions.capture_output_topk or None
        from anyharness.adapters.types import CompletionsUpStreamResponse
        return CompletionsUpStreamResponse(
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


async def call_completions(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: "BaseAdapter",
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
        raise RuntimeError("UPSTREAM_MODE=vllm-slash-completions requires ANYHARNES_UPSTREAM_URL")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    from anyharness.adapters.midstream import _resolve_auth, _strip_bearer
    _auth = _resolve_auth(inbound_auth, adapter._inbound_auth)
    api_key = _strip_bearer(cfg.api_key or _auth.get("authorization") or "")
    model = cfg.model or "qwen3-9b"

    sp, over_budget = SamplingParams.for_turn(prompt_ids, body, session, adapter)
    if over_budget:
        logger.warning(
            "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
            adapter.log_prefix, session_id, len(prompt_ids), session.max_context_tokens,
        )
        return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length"), None
    completions_sp = sp.to_completions()

    # Output top-k logprobs (unified cfg): capture_output_topk=0 means off; N
    # means top-N per position (vLLM's `logprobs` field IS the top-k count, so the
    # old bool+int pair collapses to one int). Was SLIME_COMPLETIONS_LOGPROBS + TOP.
    top_k = cfg.capture_output_topk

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
    if top_k > 0:
        payload["logprobs"] = max(1, top_k)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    extra = {k: v for k, v in _auth.items() if k.lower() not in ("authorization",)}
    headers.update(extra)

    async def _post_once_completions() -> dict:
        async with _upstream_session(cfg.retrieve_timeout) as sess:
            async with sess.post(f"{base_url}/completions", json=payload, headers=headers) as r:
                if r.status >= 400:
                    text = await r.text()
                    logger.warning(
                        "[%s] sid=%s completions upstream %d: %.200s",
                        adapter.log_prefix, session_id, r.status, text,
                    )
                    _raise_for_upstream_status("completions upstream", r.status, text)
                return await r.json(content_type=None)

    data = await _retry_transient(
        _post_once_completions, label="completions upstream", adapter=adapter, session_id=session_id,
    )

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
    if top_k > 0:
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
    top_raw = (choice.get("logprobs") or {}).get("top_logprobs") if top_k > 0 else None
    finish = choice.get("finish_reason") or "stop"
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=output_ids,
        finish_reason=finish,
        output_log_probs=output_log_probs,
    ), top_raw


__all__ = ["CompletionsUpstream", "call_completions", "_completions_topk_to_typed"]
