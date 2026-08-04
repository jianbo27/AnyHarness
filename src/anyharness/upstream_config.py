"""Unified upstream configuration — one owner for every mode's params.

Before this, upstream-mode params were scattered across 7 ``SimpleNamespace``
blocks in ``cli.py`` with three env-var prefixes (``SLIME_SGLANG_*`` /
``SLIME_*_BASE_URL`` / ``MINT_*`` / ``TINKER_*``), drifting field names
(``sglang_url`` vs ``upstream_url`` vs ``base_url``), and the logprobs concept
encoded four ways (one int / bool+int / inverted-default bool+int / absent —
plus ``top_logprobs`` and ``topk_prompt_logprobs`` naming two DIFFERENT
concepts: output-side vs prompt-side top-k).

This module owns the unified model: an ``UpstreamConfig`` base + thin per-mode
subclasses, all read from one ``ANYHARNES_*`` env set. Logprobs capture is two
clear concepts — ``capture_output_topk`` (output-side per-position top-k) and
``capture_prompt_topk`` (prompt-side top-k, mint/tinker only); ``0`` = off, no
separate bool gate. ``retrieve_timeout`` unifies the per-mode future-timeout +
the hardcoded ``sock_read=900``.

**Breaking**: the old env names (``SLIME_*`` / ``MINT_*`` / ``TINKER_*``) are
NOT recognized — the migration is one ``ANYHARNES_*`` set. See README for the
old→new table.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel, ConfigDict


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default) or default


def _env_int(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float = 900.0) -> float:
    try:
        return float(os.environ.get(name, str(default)) or default)
    except (TypeError, ValueError):
        return default


class UpstreamConfig(BaseModel):
    """Base for every upstream mode's config.

    Subclasses add mode-specific fields (mint/tinker carry ``model_id`` +
    ``base_model``; the rest are the base alone). All read from the unified
    ``ANYHARNES_*`` env set once at construction.
    """

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    # connection + auth (one concept, one name everywhere — was sglang_url /
    # upstream_url / base_url / *_BASE_URL / SLIME_SGLANG_URL etc.)
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    # retrieve_future + aiohttp sock_read timeout (was MINT_FUTURE_TIMEOUT /
    # TINKER_FUTURE_TIMEOUT + hardcoded 900 elsewhere)
    retrieve_timeout: float = 900.0
    # logprobs capture — two clear concepts, not a bool+int pair:
    #   capture_output_topk: output-side per-position top-k alternatives
    #     (was SLIME_TOP_LOGPROBS / SLIME_*_TOP_LOGPROBS + the bool gate)
    #   capture_prompt_topk: prompt-side top-k (mint/tinker asample only;
    #     was MINT_TOPK_PROMPT_LOGPROBS / TINKER_TOPK_PROMPT_LOGPROBS + bool)
    # 0 = off (no separate on/off bool — the topk IS the gate).
    capture_output_topk: int = 0
    capture_prompt_topk: int = 0

    @property
    def capture_logprobs(self) -> bool:
        """True if EITHER topk is set — gates the per-position chosen-token
        logprob capture on mint/tinker (was the inverted-default bool gate)."""
        return self.capture_output_topk > 0 or self.capture_prompt_topk > 0


class SglangConfig(UpstreamConfig):
    """``UPSTREAM_MODE=sglang-slash-generate``: native /generate + return_logprob."""


class CompletionsConfig(UpstreamConfig):
    """``UPSTREAM_MODE=vllm-slash-completions``: /v1/completions token-in token-out."""


class ChatConfig(UpstreamConfig):
    """``UPSTREAM_MODE=chat``: OpenAI /v1/chat/completions (message-level, no
    token capture — capture_*_topk are read but chat ignores them)."""

    # chat-only: keep tool_calls arguments as a dict (HF shape) instead of
    # stringifying for the OpenAI live wire. Was SLIME_CHAT_ARGS_AS_DICT.
    args_as_dict: bool = False


class ResponsesConfig(UpstreamConfig):
    """``UPSTREAM_MODE=responses``: OpenAI /v1/responses (message-level)."""


class MessagesConfig(UpstreamConfig):
    """``UPSTREAM_MODE=messages``: forward /v1/messages verbatim (message-level,
    no token capture). base_url is the upstream messages URL."""


class _SamplingSessionConfig(UpstreamConfig):
    """Shared by mint + tinker: a served model selected by EITHER a training
    step (``model_id``) OR a base model (``base_model``). model_id wins when set
    (mint's create_sampling_session branches on it; tinker now does too, fixing
    the old path that only ever sent base_model)."""

    model_id: str = ""
    base_model: str = ""


class MintConfig(_SamplingSessionConfig):
    """``UPSTREAM_MODE=mint-slash-asample``: native /api/v1/asample (TITO)."""


class TinkerConfig(_SamplingSessionConfig):
    """``UPSTREAM_MODE=tinker-slash-asample``: Thinking Machines native asample."""


# Map UPSTREAM_MODE -> config class. Used by Config.from_env().
_MODE_CONFIG_cls = {
    "sglang-slash-generate": SglangConfig,
    "vllm-slash-completions": CompletionsConfig,
    "mint-slash-asample": MintConfig,
    "tinker-slash-asample": TinkerConfig,
    "chat": ChatConfig,
    "responses": ResponsesConfig,
    "messages": MessagesConfig,
}


def upstream_config_for(mode: str) -> UpstreamConfig:
    """Build the per-mode UpstreamConfig subclass from the unified ``ANYHARNES_*``
    env set. Raises ValueError for an unknown mode."""
    cls = _MODE_CONFIG_cls.get(mode)
    if cls is None:
        raise ValueError(
            f"unknown UPSTREAM_MODE={mode!r}; expected one of {sorted(_MODE_CONFIG_cls)}"
        )
    kwargs: dict[str, Any] = dict(
        base_url=_env("ANYHARNES_UPSTREAM_URL"),
        api_key=_env("ANYHARNES_UPSTREAM_API_KEY"),
        model=_env("ANYHARNES_UPSTREAM_MODEL"),
        retrieve_timeout=_env_float("ANYHARNES_UPSTREAM_TIMEOUT", 900.0),
        capture_output_topk=_env_int("ANYHARNES_LOGPROBS_OUTPUT_TOPK", 0),
        capture_prompt_topk=_env_int("ANYHARNES_LOGPROBS_PROMPT_TOPK", 0),
    )
    if issubclass(cls, _SamplingSessionConfig):
        kwargs["model_id"] = _env("ANYHARNES_UPSTREAM_MODEL_ID")
        kwargs["base_model"] = _env("ANYHARNES_UPSTREAM_BASE_MODEL")
    if cls is ChatConfig:
        kwargs["args_as_dict"] = os.environ.get("ANYHARNES_CHAT_ARGS_AS_DICT", "") == "1"
    return cls(**kwargs)


__all__ = [
    "UpstreamConfig",
    "SglangConfig",
    "CompletionsConfig",
    "ChatConfig",
    "ResponsesConfig",
    "MessagesConfig",
    "MintConfig",
    "TinkerConfig",
    "upstream_config_for",
]
