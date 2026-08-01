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
import dataclasses
import itertools
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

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
from anyharness.adapters.upstream import (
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
)
from anyharness.adapters.downstream import _health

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
@dataclasses.dataclass
class Reply:
    """Output of an adapter's _build_reply, consumed by _run_turn.

    manager_message and finish_reason feed record_turn and the debug callback;
    wire is opaque to the pipeline and only the adapter's own _respond reads it.
    """

    manager_message: dict
    finish_reason: str
    wire: Any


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
        from anyharness.adapters._common import block_from_dict
        media: list = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and b.get("type") in (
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

    _image_cfg: tuple | None = None  # cached (patch_size, merge_size, min_px, max_px)
    _image_processor = None  # lazily loaded AutoImageProcessor (needs torchvision)

    @property
    def image_processor(self):
        """The HF AutoImageProcessor for this VL model (lazy; None when no
        vision_config or torchvision unavailable). Preferred path for
        expected_tokens (handles non-Qwen-VL models whose smart_resize differs);
        falls back to the pure-Python formula when torchvision is absent."""
        if self._image_processor is not None or not self.is_vision_capable:
            return self._image_processor
        name = self.name_or_path.split(":", 1)[0]
        try:
            from transformers.models.auto.image_processing_auto import AutoImageProcessor
            self._image_processor = AutoImageProcessor.from_pretrained(name)
        except Exception:
            self._image_processor = None
        return self._image_processor

    @property
    def image_config(self) -> tuple | None:
        """(patch_size, merge_size, min_pixels, max_pixels) for the served VL model,
        lazily read from the model's ``preprocessor_config.json`` (the same file HF's
        AutoImageProcessor reads). Cached. None when the model isn't a VL model.

        Used to compute ``expected_tokens`` via the smart_resize formula without
        needing torchvision/AutoImageProcessor (which AnyHarness sandboxes often
        lack). The formula is Qwen3-VL's (inherited from Qwen2-VL's
        ``get_number_of_image_patches`` -> ``smart_resize``):

            factor = patch_size * merge_size
            resized_h, resized_w = smart_resize(h, w, factor, min_px, max_px)
            patches = (resized_h // patch_size) * (resized_w // patch_size)
            expected_tokens = patches // merge_size**2
        """
        if self._image_cfg is not None or not self.is_vision_capable:
            return self._image_cfg
        name = self.name_or_path.split(":", 1)[0]
        try:
            import json
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(name, "preprocessor_config.json")
            cfg = json.load(open(p))
            size = cfg.get("size") or {}
            min_px = size.get("shortest_edge", 65536)
            max_px = size.get("longest_edge", 16777216)
            patch = cfg.get("patch_size", 16)
            merge = cfg.get("merge_size", 2)
            self._image_cfg = (patch, merge, min_px, max_px)
        except Exception:
            self._image_cfg = None
        return self._image_cfg

    def _expected_image_tokens(self, data: bytes) -> int | None:
        """Compute the image's expected_tokens. Prefers the HF AutoImageProcessor
        (handles any VL model's smart_resize variant) when torchvision is available;
        falls back to the pure-Python smart_resize formula (Qwen-VL family, no
        torchvision dependency) otherwise. Returns None when neither is available."""
        # preferred: official image processor (torchvision path)
        proc = self.image_processor
        if proc is not None and hasattr(proc, "get_number_of_image_patches"):
            try:
                from PIL import Image
                import io
                pil = Image.open(io.BytesIO(data))
                if pil.mode in ("RGBA", "LA", "P"):
                    pil = pil.convert("RGB")
                w, h = pil.size
                merge = getattr(proc, "merge_size", 2) or 2
                patches = proc.get_number_of_image_patches(h, w, images_kwargs={})
                return patches // (merge ** 2)
            except Exception:
                pass  # fall through to the formula
        cfg = self.image_config
        if cfg is None:
            return None
        patch, merge, min_px, max_px = cfg
        try:
            from PIL import Image
            import io, math
            pil = Image.open(io.BytesIO(data))
            w, h = pil.size
            factor = patch * merge
            # smart_resize: align dims to factor, clamp pixel count to [min,max]
            h_bar = round(h / factor) * factor
            w_bar = round(w / factor) * factor
            if h_bar * w_bar > max_px:
                beta = math.sqrt((h * w) / max_px)
                h_bar = max(factor, math.floor(h / beta / factor) * factor)
                w_bar = max(factor, math.floor(w / beta / factor) * factor)
            elif h_bar * w_bar < min_px:
                beta = math.sqrt(min_px / (h * w))
                h_bar = math.ceil(h * beta / factor) * factor
                w_bar = math.ceil(w * beta / factor) * factor
            grid_h = h_bar // patch
            grid_w = w_bar // patch
            patches = grid_h * grid_w
            return patches // (merge ** 2)
        except Exception:
            return None

    def _append_media_chunk(self, chunks: list[dict], mb) -> None:
        """Append the image chunk for a MediaBlock, cookbook-aligned:

        base64/data-uri source -> JPEG-encoded bytes (PNG/RGBA/LA/P converted to
        RGB JPEG, the format Qwen3-VL et al. expect) + expected_tokens from the
        image processor. url source -> image_asset_pointer (backend fetches).
        Non-image media falls back to an image chunk carrying its bytes."""
        import io as _io
        st = getattr(mb, "source_type", "")
        mt = getattr(mb, "media_type", "") or ""
        fmt = "jpeg" if ("jpeg" in mt or "jpg" in mt or not mt) else "png"
        if st in ("base64", "data_uri") and getattr(mb, "data", ""):
            import base64
            # mb.data is the base64 payload (a str); decode to raw image bytes.
            try:
                raw = base64.b64decode(mb.data)
            except Exception:
                raw = mb.data if isinstance(mb.data, bytes) else mb.data.encode("latin-1", "replace")
            # re-encode as JPEG (cookbook: JPEG, RGB-converted) so the backend's
            # vision encoder gets a consistent format + we can size the PIL image.
            try:
                from PIL import Image
                pil = Image.open(_io.BytesIO(raw))
                if pil.mode in ("RGBA", "LA", "P"):
                    pil = pil.convert("RGB")
                buf = _io.BytesIO()
                pil.save(buf, format="JPEG")
                jpeg = buf.getvalue()
                fmt = "jpeg"
            except Exception:
                jpeg = raw if isinstance(raw, bytes) else b""
            data_b64 = base64.b64encode(jpeg).decode()
            et = self._expected_image_tokens(jpeg) if jpeg else None
            from anyharness.adapters.upstream import ImageChunk
            chunks.append(ImageChunk.from_bytes(data_b64, fmt=fmt, expected_tokens=et))
        elif st == "url" and getattr(mb, "url", ""):
            from anyharness.adapters.upstream import ImageAssetPointerChunk
            chunks.append(ImageAssetPointerChunk.from_url(mb.url, fmt=fmt))
        else:
            pass

    def image_items(self, messages: list[dict], *, data_uri: bool) -> list[str] | None:
        """Extract images in content order for a backend's multimodal field.

        ``data_uri=True`` (sglang) -> each base64 image is re-encoded as JPEG and
        wrapped as a ``data:<mime>;base64,...`` URI (sglang misreads raw base64 as a
        file path); URL images pass through unchanged.
        ``data_uri=False`` (vLLM) -> each base64 image is re-encoded as JPEG and
        emitted as raw base64 (vLLM decodes the base64 payload directly); URL images
        pass through unchanged.

        Returns None when there are no image blocks (caller omits the field).
        """
        from anyharness.adapters._common import block_from_dict
        out: list[str] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for b in c:
                if not (isinstance(b, dict) and b.get("type") in (
                        "image", "image_url", "input_image")):
                    continue
                mb = block_from_dict(b)
                st = getattr(mb, "source_type", "")
                if st in ("base64", "data_uri"):
                    import io as _io, base64 as _b64
                    try:
                        from PIL import Image
                        raw = _b64.b64decode(mb.data) if isinstance(mb.data, str) else mb.data
                        pil = Image.open(_io.BytesIO(raw))
                        if pil.mode in ("RGBA", "LA", "P"):
                            pil = pil.convert("RGB")
                        buf = _io.BytesIO(); pil.save(buf, format="JPEG")
                        b64 = _b64.b64encode(buf.getvalue()).decode()
                        out.append(f"data:{mb.media_type or 'image/jpeg'};base64,{b64}" if data_uri else b64)
                    except Exception:
                        if mb.data:
                            out.append(f"data:{mb.media_type or 'image/jpeg'};base64,{mb.data}" if data_uri else mb.data)
                elif st == "url":
                    out.append(mb.url)
        return out or None

    def image_data_uris(self, messages: list[dict]) -> list[str] | None:
        """sglang's image_data: JPEG data-URIs (``data:<mime>;base64,...``)."""
        return self.image_items(messages, data_uri=True)

    def image_base64_list(self, messages: list[dict]) -> list[str] | None:
        """vLLM's multi_modal_data.image: raw base64 JPEG strings (no data: prefix)."""
        return self.image_items(messages, data_uri=False)

    @staticmethod
    def _normalize_tool_call_args(messages: list[dict]) -> list[dict]:
        """Chat templates call .items() on tool_call arguments, so a JSON *string*
        (the OpenAI wire shape some harnesses replay) breaks rendering. Normalize
        string arguments to dicts for the template; the tree is untouched."""
        if not any(isinstance(m, dict) and m.get("tool_calls") for m in messages):
            return messages
        renderable: list[dict] = []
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
        self.tokenizer = AdapterTokenizer(tokenizer) if tokenizer is not None else tokenizer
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
        if sid not in self._sid_tools:
            self._sid_tools[sid] = tools_schema


