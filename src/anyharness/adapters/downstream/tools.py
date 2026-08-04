"""Typed models for the tool-call wire objects, centralized here.

The wire boundary is JSON, so these are :class:`~anyharness.adapters.wire_model.WireModel`
subclasses (pydantic v2 models + a dict-shaped shim) mirroring
:class:`~anyharness.adapters.downstream.common.ContentBlock` / :class:`ToolMessage`:
they round-trip through :func:`~anyharness.adapters.wire_model.wire_dumps` as
their wire dict, ``==`` stays structural dict equality (the trajectory tree's
history-matching contract), and they add typed read properties + factory
functions so tool def/call/arg/param/result are accessed uniformly instead of
via ad-hoc ``b.get("function", {}).get("name")`` chains. The
``isinstance(b, dict)`` dispatch idiom at the call sites is widened to
``(dict, WireModel)``.

Five objects, one per tool-call concept:

* :class:`ToolDef`       — a tool *definition* (schema): ``{type, function:{name, description, parameters}}``.
* :class:`ToolCall`      — an assistant tool *call*: ``{type, id?, function:{name, arguments}}``.
* :class:`ToolArg`       — the call's *arguments* (dict in the tree, JSON-string on the OpenAI live wire).
* :class:`ToolCallParam` — a tool message's ``tool_call_id`` *pairing* (which call this result answers).
* :class:`ToolResult`    — a ``role:tool`` message; alias of :class:`~anyharness.adapters.downstream.common.ToolMessage`
  (content is excluded from ``==`` so a blanked/reclaimed tool result still matches history).

Construction is via :func:`tool_def_from_dict` / :func:`tool_call_from_dict`, which
upgrade a plain dict (from ``json.loads``) to the matching subclass, leaving an
unknown shape a plain dict so no information is lost at the type boundary.
"""

from __future__ import annotations

import json
from typing import Any

from anyharness.adapters.wire_model import WireModel


def _function(d: Any) -> dict:
    """The nested ``function`` sub-dict, {} when absent (OpenAI function-tool shape)."""
    fn = d.get("function")
    return fn if isinstance(fn, dict) else {}


class ToolDef(WireModel):
    """A tool definition (schema): ``{"type": "function", "function": {...}}``.

    The nested ``function`` carries ``name`` / ``description`` / ``parameters``.
    Both flat (Responses-API ``{type, name, parameters}``) and nested
    (chat-completions) shapes are readable; :func:`_nest_tools` canonicalizes flat
    -> nested before the chat upstream sees them.
    """

    @property
    def name(self) -> str:
        return _function(self).get("name") or self.get("name") or "tool"

    @property
    def description(self) -> str:
        return _function(self).get("description") or self.get("description") or ""

    @property
    def parameters(self) -> dict:
        fn = _function(self)
        return fn.get("parameters") or self.get("parameters") or self.get("input_schema") or {"type": "object", "properties": {}}


class ToolArg(WireModel):
    """A tool call's ``arguments``: a dict in the tree (HF shape) or a JSON string
    on the OpenAI live wire. Stored as-is; :meth:`as_json_string` serializes the
    dict form for wire-only replay (mirrors :func:`_stringify_tool_call_args` at
    the argument level)."""

    @classmethod
    def wrapping(cls, arguments: Any) -> "ToolArg":
        """Build a ToolArg wrapping an ``arguments`` value under the ``arguments``
        key (so a JSON-string value is held as ``{"arguments": "<json>"}``, not a
        bare string)."""
        return cls.model_validate({"arguments": arguments})

    def _arg_value(self) -> Any:
        # When wrapped, the value lives under the "arguments" key; when a ToolArg
        # is the raw arguments dict itself, fall back to the whole dict.
        d = self._as_dict()
        return d.get("arguments") if ("arguments" in d) else d

    def as_dict(self) -> dict:
        """Return arguments as a dict, parsing a JSON string if needed (best-effort:
        a parse failure yields ``{"_raw": <str>}``, matching the chat-template render fallback)."""
        a = self._arg_value()
        if isinstance(a, dict):
            return a
        if isinstance(a, str):
            try:
                return json.loads(a or "{}")
            except (ValueError, TypeError):
                return {"_raw": a}
        return a or {}

    def as_json_string(self) -> str:
        """Serialize the dict arguments to a JSON string (the OpenAI live-API shape).
        No-op when already a string."""
        a = self._arg_value()
        if isinstance(a, str):
            return a
        if isinstance(a, dict):
            return json.dumps(a, ensure_ascii=False)
        return json.dumps(a or {}, ensure_ascii=False)


def parse_tool_args(args: Any) -> dict:
    """Parse a tool-call arguments value (dict or JSON string) to a dict.

    Free-function sibling of :meth:`ToolArg.as_dict` — call sites that work on
    raw values (not ToolArg instances) use this. Replaces 6 inline
    ``json.loads(args) -> dict + fallback`` blocks that had drifted in parse
    syntax, exception handling, and fallback key name. Now all use this one.

    * dict -> returned as-is
    * JSON string -> parsed (``json.loads(args or "{}")``)
    * parse failure -> ``{"_raw": <str>}``
    * other (None/int/etc.) -> ``{}``
    """
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            return json.loads(args or "{}")
        except (ValueError, TypeError):
            return {"_raw": args}
    return {}


class ToolCall(WireModel):
    """An assistant tool call: ``{"type": "function", "id"?, "function": {"name", "arguments"}}``.

    The wire-only ``id`` is *dropped* on the tree path (via :func:`tool_call_dict`)
    so a generated turn compares dict-equal to its replayed echo; :func:`_ensure_tool_call_ids`
    re-synthesizes it (``call_0``/``call_1``/...) for vLLM 0.26 which requires it.
    Both shapes are readable here.
    """

    @property
    def name(self) -> str:
        return _function(self).get("name") or "tool"

    @property
    def arguments(self) -> ToolArg:
        """The call's arguments as a :class:`ToolArg` (dict or JSON string view).

        Wraps the value under an ``arguments`` key so a JSON-string value is held
        as ``{"arguments": "<json>"}`` (a ToolArg), not as a bare string (which
        cannot be a dict). :meth:`ToolArg.as_dict` / :meth:`ToolArg.as_json_string`
        read it back via the ``arguments`` key.
        """
        return ToolArg.wrapping(_function(self).get("arguments"))

    @property
    def id(self) -> str:
        return self.get("id") or ""


class ToolCallParam(WireModel):
    """A tool message's ``tool_call_id`` — the pairing that says *which* call this
    result answers. ``_ensure_tool_call_ids`` re-synthesizes these (positional
    ``call_N`` ids) when the tree dropped them; this class is the typed view over
    that field on a ``role:tool`` message."""

    @property
    def tool_call_id(self) -> str:
        return self.get("tool_call_id") or ""


class ToolResult(WireModel):
    """A ``role:tool`` message (a tool call's result) whose ``content`` is excluded
    from ``==``.

    Behaviourally identical to :class:`~anyharness.adapters.downstream.common.ToolMessage`:
    Claude Code reclaims tokens by blanking a large tool result to ``""`` on a
    later turn and restoring it later still, and the trajectory tree matches
    history by full dict equality — so a blank replay would NOT equal the stored
    real-content node (a spurious fork). This subclass compares equal regardless
    of ``content`` (role + tool_call_id + name must still match), while ``content``
    is still read by subscript and serialized by
    :func:`~anyharness.adapters.wire_model.wire_dumps` so the SFT dump keeps the
    real result. Defined standalone (not an alias of ToolMessage) to avoid an
    _common <-> downstream import cycle at module load.
    """

    def __eq__(self, other: object) -> bool:
        if isinstance(other, WireModel):
            other = other._as_dict()
        if not isinstance(other, dict):
            return NotImplemented
        return {k: v for k, v in self._as_dict().items() if k != "content"} == {
            k: v for k, v in other.items() if k != "content"
        }

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    __hash__ = None  # type: ignore[assignment]


def tool_def_from_dict(d: Any) -> Any:
    """Upgrade a plain dict to :class:`ToolDef` when it looks like a tool def
    (nested function shape or flat ``{type:function, name, parameters}``).
    Unknown shapes stay a plain dict (no information lost)."""
    if not isinstance(d, (dict, WireModel)):
        return d
    if isinstance(d, ToolDef):
        return d
    if isinstance(d.get("function"), dict) or (d.get("type") == "function" and d.get("name")):
        return ToolDef.model_validate(d)
    return d


def tool_call_from_dict(d: Any) -> Any:
    """Upgrade a plain dict to :class:`ToolCall` when it looks like a tool call
    (nested function shape with a name). Unknown shapes stay a plain dict."""
    if not isinstance(d, (dict, WireModel)):
        return d
    if isinstance(d, ToolCall):
        return d
    fn = d.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return ToolCall.model_validate(d)
    return d


__all__ = [
    "ToolDef",
    "ToolCall",
    "ToolArg",
    "ToolCallParam",
    "tool_def_from_dict",
    "tool_call_from_dict",
    "parse_tool_args",
]
