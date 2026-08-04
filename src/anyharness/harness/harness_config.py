"""Unified harness configuration — one owner for every harness's env params.

Before this, each harness (claude_code/pi/codex/opencode) re-read its own env
vars in ``__init__`` (``CLAUDE_MODEL`` / ``PI_MODEL`` / ``PI_API`` /
``CODEX_MODEL`` / ``OPENCODE_MODEL`` + ``*_BIN``), AND the ``Config`` class in
``cli.py`` read the same vars into flat attrs to pass to the harness ctor — so
every model env var was read TWICE. Defaults were duplicated between Config and
the harness. Adding a new harness meant edits in 3 places (Config, build_harness,
subclass).

This module owns the unified model: a ``HarnessConfig`` per harness, read once
from env. ``Config`` stops reading per-harness model vars; ``build_harness``
reads the one ``HarnessConfig``. Mirrors what ``UpstreamConfig`` did for the
upstream side.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, ConfigDict


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default) or default


class HarnessConfig(BaseModel):
    """Base for every harness's config.

    Subclasses carry harness-specific fields (pi has ``api``). All read from env
    once at construction. The harness base ``Harness`` holds one; the harness
    ctor accepts an optional ``model`` override for tests.
    """

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    model: str = ""
    bin_env: str = ""        # the env var name for the CLI binary (e.g. CLAUDE_BIN)
    bin_default: str = ""    # the default binary name (e.g. "claude")

    def bin_path(self) -> str:
        """The CLI binary path: env var (bin_env) if set, else bin_default."""
        return _env(self.bin_env, self.bin_default)


class ClaudeConfig(HarnessConfig):
    """``HARNESS=claude``: Claude Code CLI."""

    model: str = "slime-actor"
    bin_env: str = "CLAUDE_BIN"
    bin_default: str = "claude"


class PiConfig(HarnessConfig):
    """``HARNESS=pi``: pi CLI (anthropic-messages provider)."""

    model: str = "qwen3-9b"
    bin_env: str = "PI_BIN"
    bin_default: str = "pi"
    # pi-specific: provider api shape (anthropic-messages default)
    api: str = "anthropic-messages"


class CodexConfig(HarnessConfig):
    """``HARNESS=codex``: Codex CLI (Responses API)."""

    model: str = "gpt-5.6-sol"
    bin_env: str = "CODEX_BIN"
    bin_default: str = "codex"


class OpencodeConfig(HarnessConfig):
    """``HARNESS=opencode``: opencode CLI (OpenAI chat-completions)."""

    model: str = "qwen3-9b"
    bin_env: str = "OPENCODE_BIN"
    bin_default: str = "opencode"


_HARNESS_CONFIGS = {
    "claude": ClaudeConfig,
    "pi": PiConfig,
    "codex": CodexConfig,
    "opencode": OpencodeConfig,
}


def harness_config_for(harness: str) -> HarnessConfig:
    """Build the per-harness config from env. Raises for an unknown harness."""
    cls = _HARNESS_CONFIGS.get(harness)
    if cls is None:
        raise ValueError(
            f"unknown HARNESS={harness!r}; expected one of {sorted(_HARNESS_CONFIGS)}"
        )
    # All fields read from env at construction (model/bin_env/bin_default are
    # class-level defaults; the env read for the bin path is deferred to bin_path()
    # so a runtime env change is honored — matching the old build_command behavior).
    # model: allow env override of the default
    model_env = {
        "claude": "CLAUDE_MODEL",
        "pi": "PI_MODEL",
        "codex": "CODEX_MODEL",
        "opencode": "OPENCODE_MODEL",
    }[harness]
    model = _env(model_env, cls.model_fields["model"].default)
    kwargs: dict[str, Any] = {"model": model}
    if cls is PiConfig:
        kwargs["api"] = _env("PI_API", "anthropic-messages")
    return cls(**kwargs)


__all__ = [
    "HarnessConfig",
    "ClaudeConfig",
    "PiConfig",
    "CodexConfig",
    "OpencodeConfig",
    "harness_config_for",
]
