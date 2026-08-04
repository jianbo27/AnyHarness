"""Codex harness — launches the Codex CLI against the adapter's /v1/responses.

Codex (codex-cli 0.146) speaks only the OpenAI Responses API, so the harness
points it at the adapter's ``/v1/responses`` route. Config: a
``[model_providers.ah]`` table in ``~/.codex/config.toml`` with ``base_url`` =
adapter URL and ``experimental_bearer_token`` = session id (codex sends it as
``Authorization: Bearer``; the adapter routes by session id). ``requires_openai_auth
= false`` skips the ChatGPT login screen.

AnyHarness runs in a one-shot RL sandbox, so writing ``config.toml`` directly is
fine — there is no user codex config to protect across runs.
"""

from __future__ import annotations

import logging
import os
import shlex
from pathlib import Path

from .base import Harness

logger = logging.getLogger(__name__)


class CodexHarness(Harness):
    """Launch the Codex CLI against the trajectory-capturing adapter."""

    name = "codex"

    def __init__(self, *, model: str | None = None) -> None:
        from .harness_config import harness_config_for
        self.config = harness_config_for("codex")
        self.model = model or self.config.model

    async def write_config(self, workdir: str, adapter_url: str, session_id: str) -> None:
        """Write ~/.codex/config.toml with an `ah` provider pointing at the adapter.

        The provider's base_url is the adapter and experimental_bearer_token is the
        session id (so the adapter routes the request to the right tree).
        requires_openai_auth=false skips ChatGPT login; wire_api defaults to
        Responses (codex's only option in 0.146), matching the adapter route.
        """
        toml = (
            f'model = "{self.model}"\n'
            f'model_provider = "ah"\n'
            f"\n"
            f"[model_providers.ah]\n"
            f'name = "AnyHarness"\n'
            f'base_url = "{adapter_url}"\n'
            f'experimental_bearer_token = "{session_id}"\n'
            f"requires_openai_auth = false\n"
        )
        home = os.environ.get("HOME", "/root")
        try:
            codex_dir = Path(home) / ".codex"
            codex_dir.mkdir(parents=True, exist_ok=True)
            (codex_dir / "config.toml").write_text(toml, encoding="utf-8")
        except Exception:
            logger.warning("codex write_config failed (continuing)")

    def build_command(self, prompt: str, harness_args: tuple[str, ...] = ()) -> str:
        codex_bin = self.config.bin_path()
        cmd = f"{shlex.quote(codex_bin)} exec -m {shlex.quote(self.model)} {shlex.quote(prompt)}"
        if harness_args:
            cmd += " " + " ".join(shlex.quote(a) for a in harness_args)
        return cmd

    def build_env(self, adapter_url: str, session_id: str) -> dict[str, str]:
        # SLIME_SESSION_ID lets the adapter resolve the session even if the bearer
        # (session id) is what codex sends; belt-and-suspenders with the provider
        # bearer config above.
        return {"SLIME_SESSION_ID": session_id}


__all__ = ["CodexHarness"]
