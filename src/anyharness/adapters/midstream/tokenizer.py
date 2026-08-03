"""AdapterTokenizer: centralized tokenizer + chat-template render + multimodal
chunk build + tokenize/detokenize for a token-level upstream
(sglang/mint/tinker/completions).

Splits the *vocab* half of the former ``midstream/__init__`` monolith out — the
*pixel* half already lives in :mod:`anyharness.adapters.midstream.multimodal`
(``MultimodalProcessor``, which ``AdapterTokenizer`` delegates to). This module
owns: the raw-HF-tokenizer wrapper + ``__getattr__`` pass-through, the
vision-placeholder token resolution, the prompt render (``render_prompt_ids``)
and multimodal chunk splitting (``render_prompt_chunks``), encode/decode, and the
tokenizer-mismatch warning. No coupling to :class:`BaseAdapter` instance state —
it owns only ``_tok``/``_vision_ids``/``_mm``.

The two module-level shims ``_render_token_ids``/``_render_prompt_chunks`` stay
here for the test surface (they pre-wrap a bare tokenizer in AdapterTokenizer and
delegate); the production call sites in :class:`BaseAdapter` reach the methods
directly via ``self.tokenizer.<name>``.
"""

from __future__ import annotations

import itertools
import json

from anyharness.adapters.wire_model import WireModel

# Vision-placeholder token names the chat template emits for an image block.
# Qwen3-VL: <|vision_start|><|image_pad|>...<|vision_end|>; other VL models use
# <image> / <|IMAGE|> / <image_pad>. Add as new templates surface. Each is a
# contiguous [start_token, pad_token*, end_token?] run.
_VISION_PLACEHOLDER_TOKENS = (
    ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"),   # Qwen3-VL
    ("<|vision_start|>", "<|image_pad|>", None),
    ("<image>", "<image>", None),                               # Llama-style single
)


class AdapterTokenizer:
    """Centralized tokenizer + chat-template render + multimodal-chunks build +
    tokenize/detokenize for a token-level upstream (sglang/mint/tinker/completions).

    Wraps the raw HF tokenizer and caches the vision-placeholder token ids this
    template uses, so prompt rendering (``render_prompt_ids``), multimodal chunk
    splitting (``render_prompt_chunks``), encode/decode, and tokenizer-mismatch
    warnings all live in one place instead of scattered ``tok.apply_chat_template``
    / ``tok.encode`` / ``convert_tokens_to_ids`` calls across midstream + upstream.

    ``__getattr__`` forwards unknown attributes to the raw tokenizer so existing
    ``adapter.tokenizer.unk_token_id`` / ``convert_tokens_to_ids`` callers keep
    working unchanged.
    """

    def __init__(self, tokenizer) -> None:
        self._tok = tokenizer
        # cache the placeholder-token family this template actually has (lazy)
        self._vision_ids: tuple[int | None, int | None, int | None] | None = None
        # pixel work (image sizing + JPEG re-encode + per-backend image fields)
        # split out of here; see midstream.multimodal.MultimodalProcessor.
        from anyharness.adapters.midstream.multimodal import MultimodalProcessor
        self._mm = MultimodalProcessor(self)

    # -- pass-through for raw tokenizer attrs (unk_token_id, name_or_path, ...) --

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    @property
    def raw(self):
        """The underlying HF tokenizer (for callers that need it directly)."""
        return self._tok

    @property
    def name_or_path(self) -> str:
        return str(getattr(self._tok, "name_or_path", "") or "")

    # -- vision-placeholder resolution (cached) --

    def _tid(self, name: str) -> int | None:
        try:
            t = self._tok.convert_tokens_to_ids(name)
        except Exception:
            return None
        # convert_tokens_to_ids returns the unk id for unknown names; treat that
        # as "not found" so we don't splice on the unk token.
        if t is None or t == getattr(self._tok, "unk_token_id", None):
            return None
        return t

    @property
    def vision_placeholder_ids(self) -> tuple[int | None, int | None, int | None]:
        """(start_id, pad_id, end_id) for this tokenizer's image-placeholder run,
        or (None, None, None) when the template has no vision placeholders."""
        if self._vision_ids is not None:
            return self._vision_ids
        start_id = end_id = pad_id = None
        for vs, pad, ve in _VISION_PLACEHOLDER_TOKENS:
            s, p = self._tid(vs), self._tid(pad)
            e = self._tid(ve) if ve else None
            if s is not None and p is not None:
                start_id, pad_id, end_id = s, p, e
                break
        self._vision_ids = (start_id, pad_id, end_id)
        return self._vision_ids

    @property
    def is_vision_capable(self) -> bool:
        """True when the tokenizer's chat template emits vision-placeholder tokens
        for an image block (i.e. the served model is a VL architecture)."""
        start_id, pad_id, _ = self.vision_placeholder_ids
        return start_id is not None and pad_id is not None

    # -- render: messages -> token ids / chunks --

    def render_prompt_ids(
        self, messages: list[dict], *, tools: list[dict] | None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Render hub-format messages to token ids via the served chat template."""
        renderable = self._normalize_tool_call_args(messages)
        enc = self._tok.apply_chat_template(
            renderable, tools=tools, tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
        ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
        return list(ids)

    def render_prompt_chunks(
        self, messages: list[dict], *, tools: list[dict] | None,
        add_generation_prompt: bool = True,
    ) -> list[dict]:
        """Render messages to tinker/mint ``prompt.chunks`` with image blocks
        interleaved as ``image``/``image_asset_pointer`` chunks at their positions.

        See :func:`_render_prompt_chunks` for the splitting algorithm; this method
        owns the cached vision-placeholder ids."""
        from anyharness.adapters.downstream.common import block_from_dict
        media: list = []
        for m in messages:
            if not isinstance(m, (dict, WireModel)):
                continue
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, (dict, WireModel)) and b.get("type") in (
                        "image", "image_url", "input_image", "video_url", "input_audio",
                        "audio", "document", "input_file"):
                        media.append(block_from_dict(b))
        ids = self.render_prompt_ids(messages, tools=tools,
                                     add_generation_prompt=add_generation_prompt)
        from anyharness.adapters.upstream import EncodedTextChunk
        if not media:
            return [EncodedTextChunk.from_tokens(ids)]
        start_id, pad_id, end_id = self.vision_placeholder_ids
        if start_id is None or pad_id is None:
            # tokenizer has no vision placeholders: can't place images; fall back
            # to a single encoded_text chunk (image bytes dropped — the served
            # model isn't vision-capable for this template).
            return [EncodedTextChunk.from_tokens(ids)]

        chunks: list[dict] = []
        i, n = 0, len(ids)
        media_idx = 0
        text_run: list[int] = []
        while i < n:
            if ids[i] == start_id:
                if text_run:
                    chunks.append(EncodedTextChunk.from_tokens(text_run))
                    text_run = []
                j = i + 1
                while j < n and ids[j] == pad_id:
                    j += 1
                if end_id is not None and j < n and ids[j] == end_id:
                    j += 1
                if media_idx < len(media):
                    self._append_media_chunk(chunks, media[media_idx])
                    media_idx += 1
                i = j
            else:
                text_run.append(ids[i])
                i += 1
        if text_run:
            chunks.append(EncodedTextChunk.from_tokens(text_run))
        return chunks

    # -- tokenize / detokenize --

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    # -- mismatch warning (mint renders the chat template locally) --

    def warn_if_mismatched(self, served_model: str, log_prefix: str, session_id,
                           logger, _warned: set) -> None:
        local = self.name_or_path
        if not served_model or not local:
            return
        key = f"{local}->{served_model}"
        if key in _warned:
            return
        if _family(local) != _family(served_model):
            _warned.add(key)
            logger.warning(
                "[%s] sid=%s local tokenizer %r may not match served model %r; mint "
                "mode renders the chat template locally, so a mismatch yields prompts "
                "the server misreads (often echoing the prompt back). Point MODEL_PATH "
                "at the served model's tokenizer.",
                log_prefix, session_id, local, served_model,
            )

    # -- multimodal image chunk construction (JPEG + expected_tokens) --
    # All pixel work (image-processor loading, expected_tokens sizing, the PNG->JPEG
    # re-encode, and the per-backend image extraction shapes) lives on the
    # MultimodalProcessor split out into midstream/multimodal.py. These are thin
    # delegates so the existing ``adapter.tokenizer.image_data_uris(...)`` callers
    # and the test surface are unchanged; the JPEG re-encode is now written once.

    @property
    def image_processor(self):
        """The HF AutoImageProcessor (lazy; None when not VL or no torchvision)."""
        return self._mm.image_processor

    @property
    def image_config(self) -> tuple | None:
        """(patch_size, merge_size, min_pixels, max_pixels) read from the model's
        preprocessor_config.json. See :class:`MultimodalProcessor`."""
        return self._mm.image_config

    def _expected_image_tokens(self, data: bytes) -> int | None:
        """Image token count the served vision encoder expects. See
        :meth:`MultimodalProcessor.expected_tokens`."""
        return self._mm.expected_tokens(data)

    def _append_media_chunk(self, chunks: list[dict], mb) -> None:
        """Append the image chunk for a MediaBlock (JPEG + expected_tokens)."""
        self._mm.append_media_chunk(chunks, mb)

    def image_items(self, messages: list[dict], *, data_uri: bool) -> list[str] | None:
        """Extract images in content order for a backend's multimodal field."""
        return self._mm.image_items(messages, data_uri=data_uri)

    def image_data_uris(self, messages: list[dict]) -> list[str] | None:
        """sglang's image_data: JPEG data-URIs (``data:<mime>;base64,...``)."""
        return self._mm.image_items(messages, data_uri=True)

    def image_base64_list(self, messages: list[dict]) -> list[str] | None:
        """vLLM's multi_modal_data.image: raw base64 JPEG strings (no data: prefix)."""
        return self._mm.image_items(messages, data_uri=False)

    @staticmethod
    def _normalize_tool_call_args(messages: list[dict]) -> list[dict]:
        """Chat templates call .items() on tool_call arguments, so a JSON *string*
        (the OpenAI wire shape some harnesses replay) breaks rendering. Normalize
        string arguments to dicts for the template; the tree is untouched."""
        if not any(isinstance(m, (dict, WireModel)) and m.get("tool_calls") for m in messages):
            return messages
        renderable: list[dict] = []
        for m in messages:
            if not (isinstance(m, (dict, WireModel)) and isinstance(m.get("tool_calls"), list)):
                renderable.append(m)
                continue
            m2 = m._as_dict() if isinstance(m, WireModel) else dict(m)
            m2["tool_calls"] = []
            for tc in m["tool_calls"]:
                if isinstance(tc, WireModel):
                    tc2 = tc._as_dict()
                elif isinstance(tc, dict):
                    tc2 = dict(tc)  # copy
                else:
                    tc2 = tc
                if isinstance(tc2, dict):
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
        return renderable


def _family(name: str) -> str:
    """Leading alphabetic run of the model name: Qwen3.6-35B-A3B -> "qwen"."""
    leaf = name.rstrip("/").split("/")[-1].lower()
    return "".join(itertools.takewhile(str.isalpha, leaf))


def _render_token_ids(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Render a chat-message list to token ids with the served chat template.
    Delegates to :meth:`AdapterTokenizer.render_prompt_ids`."""
    return AdapterTokenizer(tokenizer).render_prompt_ids(
        messages, tools=tools, add_generation_prompt=add_generation_prompt)


def _render_prompt_chunks(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None,
    add_generation_prompt: bool = True,
) -> list[dict]:
    """Render messages to tinker/mint ``prompt.chunks`` with image blocks
    interleaved as image chunks at their positions. Delegates to
    :meth:`AdapterTokenizer.render_prompt_chunks`."""
    return AdapterTokenizer(tokenizer).render_prompt_chunks(
        messages, tools=tools, add_generation_prompt=add_generation_prompt)


__all__ = [
    "AdapterTokenizer",
    "_VISION_PLACEHOLDER_TOKENS",
    "_family",
    "_render_token_ids",
    "_render_prompt_chunks",
]
