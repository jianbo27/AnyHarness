"""Pydantic-v2 base for the JSON-wire dict-subclass types (ContentBlock /
ToolDef / PromptChunk families).

These types cross a JSON wire boundary where the contract — pinned by the
``tests/test_content_block.py`` L1–L7 suite — is:

* ``json.dumps(block)`` round-trips to the *exact* original dict (no custom
  ``default=`` at the call site, byte-identical keys/values/order).
* ``block == plain_dict`` holds structurally (the trajectory tree matches
  history by ``child.message == msg``).
* ``block.get("type")`` / ``block["k"]`` subscript access (the canonical
  ``isinstance(b, (dict, WireModel)) and b.get("type") == X`` dispatch idiom).
* the ``*_from_dict`` factories are identity-idempotent (``f(f(x)) is f(x)``)
  and pass unknown types through *by identity* (``f(x) is x``).

Pydantic v2 ``BaseModel`` is not a ``dict`` (``isinstance(x, dict)`` is False,
``json.dumps(model)`` raises ``TypeError``), so a plain model breaks all of
the above. :class:`WireModel` restores the dict-shaped contract *on top* of a
BaseModel:

* ``__eq__`` compares ``model_dump()`` dicts (so ``block == {..}`` works and
  the tree matches by structural equality).
* ``__getitem__`` / ``get`` / ``keys`` / ``items`` / ``values`` /
  ``__contains__`` / ``__iter__`` delegate to the dump view so the
  ``b.get("type")`` dispatch idiom works unchanged.
* :func:`wire_dumps` / :func:`wire_default` give the 12 bare ``json.dumps``
  call sites (incl. aiohttp ``json=`` payloads) a drop-in that serializes a
  ``WireModel`` as its wire dict — pass ``default=wire_default`` to
  ``json.dumps``, or pre-dump with :func:`to_wire`.

``extra="allow"`` is set so unknown/future wire fields survive a round-trip
(the L1 "no information lost" contract — a ``server_tool_use`` block keeps
every key). The ``isinstance(b, dict)`` guard at the 40+ dispatch sites is
widened to ``isinstance(b, (dict, WireModel))``; ``block_from_dict`` etc. keep
their ``isinstance(d, SubClass)`` early-return so the factory stays
identity-idempotent (pydantic's ``model_validate`` copies — the early-return is
what preserves ``f(f(x)) is f(x)`` and the unknown-type ``f(x) is x``).
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict


class WireModel(BaseModel):
    """Base for a JSON-wire type: a pydantic model that also behaves like its
    dump dict for ``==`` / subscript / iteration, and serializes through
    :func:`wire_dumps` as that dict."""

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
        populate_by_name=True,
    )

    def __init__(self, data: Any = None, /, **kwargs: Any) -> None:  # type: ignore[no-untyped-def]
        # Accept the dict-subclass construction shape the wire types used:
        # ``TextBlock({"type": "text", "text": "hi"})`` (single positional dict)
        # in addition to the pydantic kwarg shape ``TextBlock(type="text",
        # text="hi")``. A positional dict is routed through model_validate so the
        # extra="allow" fields survive; both shapes produce the same instance.
        if data is not None and isinstance(data, dict) and not kwargs:
            super().__init__(**data)
        elif data is not None and not kwargs and not isinstance(data, dict):
            # A single non-dict positional arg is not a wire shape; let pydantic
            # surface its usual error rather than silently misbehaving.
            super().__init__(data)  # type: ignore[misc]
        else:
            super().__init__(*(() if data is None else (data,)), **kwargs)

    def _as_dict(self) -> dict[str, Any]:
        # model_dump() recurses nested WireModels -> dicts and includes the
        # extra="allow" attributes. mode="python" keeps values as-is (no str
        # coercion) so == against a plain dict is structural.
        return self.model_dump()

    # --- dict-shaped read surface (the `b.get("type")` dispatch idiom) --------

    def __getitem__(self, key: str) -> Any:
        return self._as_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._as_dict().get(key, default)

    def keys(self):
        return self._as_dict().keys()

    def items(self):
        return self._as_dict().items()

    def values(self):
        return self._as_dict().values()

    def __contains__(self, key: object) -> bool:
        return key in self._as_dict()

    def __iter__(self):
        return iter(self._as_dict())

    # --- structural == against a plain dict or another WireModel --------------

    def __eq__(self, other: object) -> bool:
        if isinstance(other, WireModel):
            other = other._as_dict()
        if not isinstance(other, dict):
            return NotImplemented
        return self._as_dict() == other

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    # Match a plain dict: unhashable (the wire types were never hashable —
    # ToolMessage/ToolResult set __hash__ = None explicitly).
    __hash__ = None  # type: ignore[assignment]


def to_wire(obj: Any) -> Any:
    """Recursively unwrap ``WireModel`` instances to their wire dicts.

    Walks lists/tuples/dicts so a nested block (e.g. a ``source`` sub-dict
    that a future WireModel migth inhabit) is unwrapped too. Plain values pass
    through unchanged. Use this to pre-convert a payload before handing it to
    a serializer that doesn't know about WireModel (e.g. aiohttp ``json=``,
    which uses its own ``json.dumps``)."""
    if isinstance(obj, WireModel):
        return obj._as_dict()
    if isinstance(obj, dict):
        return {k: to_wire(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        unwrapped = [to_wire(v) for v in obj]
        return type(obj)(unwrapped) if isinstance(obj, tuple) else unwrapped
    return obj


def wire_default(obj: Any) -> Any:
    """``json.dumps`` ``default=`` hook: unwrap a WireModel to its wire dict."""
    if isinstance(obj, WireModel):
        return obj._as_dict()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def wire_dumps(obj: Any, **kwargs: Any) -> str:
    """``json.dumps`` that serializes WireModel instances as their wire dicts.

    Drop-in for bare ``json.dumps(block)`` at the ~12 sites that embed a block
    into a JSON string (e.g. ``_build_reply_parts_from_blocks`` embedding a
    ``redacted_thinking`` block verbatim into the assistant content)."""
    return json.dumps(obj, default=wire_default, **kwargs)


__all__ = ["WireModel", "to_wire", "wire_default", "wire_dumps"]
