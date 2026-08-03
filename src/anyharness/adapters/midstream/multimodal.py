"""Multimodal image processing for token-level upstreams.

Splits the image half of :class:`AdapterTokenizer` out of ``midstream/__init__``:
the HF image-processor / ``expected_tokens`` sizing, the PNG->JPEG re-encode, and
the two per-backend image extraction shapes. The tokenizer keeps what is vocab
work (chat-template render, encode/decode, vision-placeholder token ids); this
owns what is *pixel* work.

The JPEG re-encode used to be written twice (once for the tinker/mint image chunk,
once for the sglang/vLLM image field); it is one helper here.

Per-backend image wire shapes this feeds:
  tinker/mint  prompt.chunks  ImageChunk{data: b64 jpeg, expected_tokens}  (placeholder tokens REPLACED)
  sglang       image_data     "data:image/jpeg;base64,..."                 (placeholder tokens KEPT)
  vLLM         multi_modal_data.image  raw b64 jpeg (no data: prefix)      (placeholder tokens KEPT)
"""

from __future__ import annotations

import base64
import io
import json
import math

from anyharness.adapters.wire_model import WireModel

_IMAGE_BLOCK_TYPES = ("image", "image_url", "input_image")


def _to_jpeg(raw: bytes) -> bytes | None:
    """Re-encode image bytes as RGB JPEG (the format the VL vision encoders
    expect; RGBA/LA/P are flattened to RGB). None when the bytes aren't a
    decodable image, so each caller keeps its own fallback."""
    try:
        from PIL import Image
        pil = Image.open(io.BytesIO(raw))
        if pil.mode in ("RGBA", "LA", "P"):
            pil = pil.convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="JPEG")
        return buf.getvalue()
    except Exception:
        return None


def _raw_bytes(data) -> bytes:
    """A MediaBlock's ``data`` (base64 str, or already bytes) as raw bytes."""
    if isinstance(data, bytes):
        return data
    try:
        return base64.b64decode(data)
    except Exception:
        return data.encode("latin-1", "replace") if isinstance(data, str) else b""


def iter_image_blocks(messages: list[dict]):
    """Yield the image MediaBlocks of ``messages`` in content order."""
    from anyharness.adapters.downstream.common import block_from_dict
    for m in messages:
        if not isinstance(m, (dict, WireModel)):
            continue
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if isinstance(b, (dict, WireModel)) and b.get("type") in _IMAGE_BLOCK_TYPES:
                yield block_from_dict(b)


class MultimodalProcessor:
    """Image sizing + encoding for one served VL model.

    Constructed with the :class:`AdapterTokenizer` it belongs to (it reads
    ``name_or_path`` to locate the model's preprocessor config, and
    ``is_vision_capable`` to skip all of this for a text-only model). Caches the
    HF image processor and the resize config, both lazily.
    """

    def __init__(self, tokenizer) -> None:
        self._tok = tokenizer
        self._image_cfg: tuple | None = None
        self._image_processor = None

    @property
    def _model_name(self) -> str:
        return self._tok.name_or_path.split(":", 1)[0]

    # -- sizing: expected_tokens --

    @property
    def image_processor(self):
        """The HF AutoImageProcessor for this VL model (lazy; None when no
        vision_config or torchvision unavailable). Preferred path for
        expected_tokens (handles non-Qwen-VL models whose smart_resize differs);
        falls back to the pure-Python formula when torchvision is absent."""
        if self._image_processor is not None or not self._tok.is_vision_capable:
            return self._image_processor
        try:
            from transformers.models.auto.image_processing_auto import AutoImageProcessor
            self._image_processor = AutoImageProcessor.from_pretrained(self._model_name)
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
        if self._image_cfg is not None or not self._tok.is_vision_capable:
            return self._image_cfg
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self._model_name, "preprocessor_config.json")
            cfg = json.load(open(p))
            size = cfg.get("size") or {}
            self._image_cfg = (cfg.get("patch_size", 16), cfg.get("merge_size", 2),
                               size.get("shortest_edge", 65536),
                               size.get("longest_edge", 16777216))
        except Exception:
            self._image_cfg = None
        return self._image_cfg

    def expected_tokens(self, data: bytes) -> int | None:
        """Compute the image's expected_tokens. Prefers the HF AutoImageProcessor
        (handles any VL model's smart_resize variant) when torchvision is available;
        falls back to the pure-Python smart_resize formula (Qwen-VL family, no
        torchvision dependency) otherwise. Returns None when neither is available.

        The backend rejects a wrong count ("Expected N tokens, got M from image"),
        so this must match the served vision encoder exactly."""
        proc = self.image_processor
        if proc is not None and hasattr(proc, "get_number_of_image_patches"):
            try:
                from PIL import Image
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
            patches = (h_bar // patch) * (w_bar // patch)
            return patches // (merge ** 2)
        except Exception:
            return None

    # -- tinker/mint: prompt.chunks image chunk --

    def append_media_chunk(self, chunks: list[dict], mb) -> None:
        """Append the image chunk for a MediaBlock, cookbook-aligned:

        base64/data-uri source -> JPEG-encoded bytes (PNG/RGBA/LA/P converted to
        RGB JPEG, the format Qwen3-VL et al. expect) + expected_tokens from the
        image processor. url source -> image_asset_pointer (backend fetches).
        Media that is neither is skipped (no chunk, rather than a malformed one)."""
        from anyharness.adapters.upstream import ImageChunk, ImageAssetPointerChunk
        st = getattr(mb, "source_type", "")
        mt = getattr(mb, "media_type", "") or ""
        fmt = "jpeg" if ("jpeg" in mt or "jpg" in mt or not mt) else "png"
        if st in ("base64", "data_uri") and getattr(mb, "data", ""):
            raw = _raw_bytes(mb.data)
            jpeg = _to_jpeg(raw)
            if jpeg is not None:
                fmt = "jpeg"  # re-encoded, whatever the declared media_type was
            else:
                jpeg = raw
            data_b64 = base64.b64encode(jpeg).decode()
            et = self.expected_tokens(jpeg) if jpeg else None
            chunks.append(ImageChunk.from_bytes(data_b64, fmt=fmt, expected_tokens=et))
        elif st == "url" and getattr(mb, "url", ""):
            chunks.append(ImageAssetPointerChunk.from_url(mb.url, fmt=fmt))

    # -- sglang / vLLM: flat image list alongside the token ids --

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
        out: list[str] = []
        for mb in iter_image_blocks(messages):
            st = getattr(mb, "source_type", "")
            if st in ("base64", "data_uri"):
                jpeg = _to_jpeg(_raw_bytes(mb.data)) if mb.data else None
                # undecodable -> pass the original payload through rather than drop
                b64 = base64.b64encode(jpeg).decode() if jpeg is not None else mb.data
                if not b64:
                    continue
                out.append(f"data:{mb.media_type or 'image/jpeg'};base64,{b64}"
                           if data_uri else b64)
            elif st == "url":
                out.append(mb.url)
        return out or None


__all__ = ["MultimodalProcessor", "iter_image_blocks"]
