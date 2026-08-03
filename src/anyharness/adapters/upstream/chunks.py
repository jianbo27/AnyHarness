"""Typed models for the tinker/mint ``prompt.chunks`` wire objects.

Centralizes the chunk *definitions* (the union the asample backend accepts:
EncodedTextChunk | ImageChunk | ImageAssetPointerChunk | DmelChunk) that were
previously bare ``{"type": "encoded_text", ...}`` dicts scattered across
midstream's render_prompt_chunks / _append_media_chunk and upstream's call_*
payloads. Mirrors the ContentBlock / ToolCall pattern: the wire boundary stays
JSON, ``==`` stays structural dict equality (via :class:`WireModel`), and the
factories stay identity-idempotent — but the carriers are now pydantic v2
models rather than ``dict`` subclasses, so ``json.dumps(chunk)`` goes through
:func:`~anyharness.adapters.wire_model.wire_dumps` and the
``isinstance(b, dict)`` dispatch idiom is widened to ``(dict, WireModel)``.

The raw HF / tinker SDK chunk shapes (from ``tinker.types``):
  EncodedTextChunk        {type:"encoded_text", tokens:[int]}
  ImageChunk              {type:"image", data:<base64>, format:"png"|"jpeg", expected_tokens?:int}
  ImageAssetPointerChunk  {type:"image_asset_pointer", location:<url>, format:"png"|"jpeg", expected_tokens?:int}
  DmelChunk               {type:"dmel", dmel:<base64 TensorContainer>}  (not yet built here)
"""

from __future__ import annotations

from typing import Any, Literal

from anyharness.adapters.wire_model import WireModel


class PromptChunk(WireModel):
    """Base for a tinker/mint prompt chunk. A :class:`WireModel` so it serializes
    through :func:`~anyharness.adapters.wire_model.wire_dumps` as its wire dict
    and ``==`` stays structural dict equality. The wire ``type`` discriminator is
    readable via :attr:`kind` (stable across subclasses)."""

    @property
    def kind(self) -> str:
        """The chunk's wire ``type`` (``"encoded_text"`` / ``"image"`` / ...)."""
        return self.get("type", "")


class EncodedTextChunk(PromptChunk):
    """``{"type": "encoded_text", "tokens": [int, ...]}`` — a run of token ids."""

    type: Literal["encoded_text"] = "encoded_text"
    tokens: list[int] = []

    @classmethod
    def from_tokens(cls, tokens: list[int]) -> "EncodedTextChunk":
        return cls(type="encoded_text", tokens=list(tokens))

    @property
    def tokens(self) -> list[int]:  # type: ignore[assignment]
        # Overrides the field's attribute access to always return a fresh list
        # (parity with the old dict-subclass .get, which copied).
        toks = self.get("tokens")
        return list(toks) if isinstance(toks, list) else []

    @property
    def length(self) -> int:
        """Number of tokens this chunk contributes to the context length."""
        return len(self.tokens)


class ImageChunk(PromptChunk):
    """``{"type": "image", "data": <base64>, "format": "png"|"jpeg",
    "expected_tokens"?: int}`` — inline image bytes (JPEG for Qwen3-VL et al.)."""

    type: Literal["image"] = "image"
    data: str = ""
    format: str = "jpeg"
    expected_tokens: int | None = None

    @classmethod
    def from_bytes(cls, data_b64: str, *, fmt: str = "jpeg",
                   expected_tokens: int | None = None) -> "ImageChunk":
        return cls(type="image", data=data_b64, format=fmt, expected_tokens=expected_tokens)

    @property
    def data(self) -> str:  # type: ignore[assignment]
        return self.get("data") or ""

    @property
    def format(self) -> str:  # type: ignore[assignment]
        return self.get("format") or "jpeg"

    @property
    def expected_tokens(self) -> int | None:  # type: ignore[assignment]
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

    type: Literal["image_asset_pointer"] = "image_asset_pointer"
    location: str = ""
    format: str = "jpeg"
    expected_tokens: int | None = None

    @classmethod
    def from_url(cls, location: str, *, fmt: str = "jpeg",
                 expected_tokens: int | None = None) -> "ImageAssetPointerChunk":
        return cls(type="image_asset_pointer", location=location, format=fmt,
                   expected_tokens=expected_tokens)

    @property
    def location(self) -> str:  # type: ignore[assignment]
        return self.get("location") or ""

    @property
    def format(self) -> str:  # type: ignore[assignment]
        return self.get("format") or "jpeg"

    @property
    def expected_tokens(self) -> int | None:  # type: ignore[assignment]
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


def chunk_from_dict(d: Any) -> Any:
    """Upgrade a plain dict (from ``json.loads`` or a literal) to its typed
    :class:`PromptChunk` subclass when its ``type`` is known. Unknown chunk types
    (e.g. ``dmel``, future ones) stay a plain dict so no information is lost at the
    type boundary. Idempotent: an already-typed chunk returns unchanged (by
    identity — ``model_validate`` copies, so the ``isinstance`` early-return is
    what preserves ``f(f(x)) is f(x)``)."""
    if not isinstance(d, (dict, WireModel)):
        return d
    cls = _CHUNK_TYPES.get(d.get("type"))
    if cls is None:
        return d  # unknown type -> pass through unchanged (L5 identity)
    if isinstance(d, cls):
        return d  # already typed -> identity (L2 idempotency)
    return cls.model_validate(d)


__all__ = [
    "PromptChunk",
    "EncodedTextChunk",
    "ImageChunk",
    "ImageAssetPointerChunk",
    "chunk_from_dict",
]
