"""Typed dict-subclasses for the tinker/mint ``prompt.chunks`` wire objects.

Centralizes the chunk *definitions* (the union the asample backend accepts:
EncodedTextChunk | ImageChunk | ImageAssetPointerChunk | DmelChunk) that were
previously bare ``{"type": "encoded_text", ...}`` dicts scattered across
midstream's render_prompt_chunks / _append_media_chunk and upstream's call_*
payloads. Mirrors the ContentBlock / ToolCall dict-subclass pattern: wire
boundary stays JSON, ``==`` stays plain dict equality, ``json.dumps`` unchanged,
with typed read properties + factory builders.

The raw HF / tinker SDK chunk shapes (from ``tinker.types``):
  EncodedTextChunk        {type:"encoded_text", tokens:[int]}
  ImageChunk              {type:"image", data:<base64>, format:"png"|"jpeg", expected_tokens?:int}
  ImageAssetPointerChunk  {type:"image_asset_pointer", location:<url>, format:"png"|"jpeg", expected_tokens?:int}
  DmelChunk               {type:"dmel", dmel:<base64 TensorContainer>}  (not yet built here)
"""

from __future__ import annotations

from typing import Any


class PromptChunk(dict):
    """Base for a tinker/mint prompt chunk. ``dict`` subclass with ``__slots__ = ()``
    so it serializes through ``json.dumps`` unchanged (the asample wire boundary is
    JSON) and ``==`` stays plain dict equality. The wire ``type`` discriminator is
    readable via :attr:`kind` (stable across subclasses)."""

    __slots__ = ()

    @property
    def kind(self) -> str:
        """The chunk's wire ``type`` (``"encoded_text"`` / ``"image"`` / ...)."""
        return self.get("type", "")


class EncodedTextChunk(PromptChunk):
    """``{"type": "encoded_text", "tokens": [int, ...]}`` — a run of token ids."""

    __slots__ = ()

    @classmethod
    def from_tokens(cls, tokens: list[int]) -> "EncodedTextChunk":
        return cls({"type": "encoded_text", "tokens": list(tokens)})

    @property
    def tokens(self) -> list[int]:
        toks = self.get("tokens")
        return list(toks) if isinstance(toks, list) else []

    @property
    def length(self) -> int:
        """Number of tokens this chunk contributes to the context length."""
        return len(self.tokens)


class ImageChunk(PromptChunk):
    """``{"type": "image", "data": <base64>, "format": "png"|"jpeg",
    "expected_tokens"?: int}`` — inline image bytes (JPEG for Qwen3-VL et al.)."""

    __slots__ = ()

    @classmethod
    def from_bytes(cls, data_b64: str, *, fmt: str = "jpeg",
                   expected_tokens: int | None = None) -> "ImageChunk":
        d = cls({"type": "image", "data": data_b64, "format": fmt})
        if expected_tokens is not None:
            d["expected_tokens"] = expected_tokens
        return d

    @property
    def data(self) -> str:
        return self.get("data") or ""

    @property
    def format(self) -> str:
        return self.get("format") or "jpeg"

    @property
    def expected_tokens(self) -> int | None:
        et = self.get("expected_tokens")
        return int(et) if isinstance(et, (int, float)) else None

    @property
    def length(self) -> int:
        """Context length this image contributes (the vision encoder's token
        count for the image — ``expected_tokens``)."""
        et = self.expected_tokens
        return et if et is not None else 0


class ImageAssetPointerChunk(PromptChunk):
    """``{"type": "image_asset_pointer", "location": <url>, "format": "png"|"jpeg",
    "expected_tokens"?: int}`` — a URL image the backend fetches."""

    __slots__ = ()

    @classmethod
    def from_url(cls, location: str, *, fmt: str = "jpeg",
                 expected_tokens: int | None = None) -> "ImageAssetPointerChunk":
        d = cls({"type": "image_asset_pointer", "location": location, "format": fmt})
        if expected_tokens is not None:
            d["expected_tokens"] = expected_tokens
        return d

    @property
    def location(self) -> str:
        return self.get("location") or ""

    @property
    def format(self) -> str:
        return self.get("format") or "jpeg"

    @property
    def expected_tokens(self) -> int | None:
        et = self.get("expected_tokens")
        return int(et) if isinstance(et, (int, float)) else None

    @property
    def length(self) -> int:
        et = self.expected_tokens
        return et if et is not None else 0


_CHUNK_TYPES: dict[str, type[PromptChunk]] = {
    "encoded_text": EncodedTextChunk,
    "image": ImageChunk,
    "image_asset_pointer": ImageAssetPointerChunk,
}


def chunk_from_dict(d: dict) -> PromptChunk | dict:
    """Upgrade a plain dict (from ``json.loads`` or a literal) to its typed
    :class:`PromptChunk` subclass when its ``type`` is known. Unknown chunk types
    (e.g. ``dmel``, future ones) stay a plain dict so no information is lost at the
    type boundary. Idempotent: an already-typed chunk returns unchanged."""
    if not isinstance(d, dict):
        return d
    cls = _CHUNK_TYPES.get(d.get("type"))
    if cls is None or type(d) is cls:
        return d
    return cls(d)


__all__ = [
    "PromptChunk",
    "EncodedTextChunk",
    "ImageChunk",
    "ImageAssetPointerChunk",
    "chunk_from_dict",
]
