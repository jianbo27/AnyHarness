"""opencode harness — launches the opencode CLI against the adapter.

opencode (sst/opencode) loads a `provider.<id>` entry from `opencode.json` in the
project dir. We write an `ah` provider whose `baseURL` is the adapter URL and
`apiKey` is `{env:OPENCODE_API_KEY}` (opencode reads the env var at runtime); the
Bearer header also carries the session id. Then `opencode run --model ah/<id>
<prompt>` runs against the adapter's `/v1/chat/completions` route (opencode uses
`@ai-sdk/openai-compatible`, which node installs on first build). AnyHarness runs
in a one-shot RL sandbox, so writing the config directly is fine.

opencode's built-in providers are model-whitelisted (they reject unknown model
ids before sending), so a custom provider that declares our model is required.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from pathlib import Path

from .base import Harness

logger = logging.getLogger(__name__)


class OpencodeHarness(Harness):
    """Launch the opencode CLI against the trajectory-capturing adapter."""

    name = "opencode"

    def __init__(self, *, model: str | None = None) -> None:
        from .harness_config import harness_config_for
        self.config = harness_config_for("opencode")
        self.model = model or self.config.model

    async def write_config(self, workdir: str, adapter_url: str, session_id: str) -> None:
        """Write workdir/opencode.json with an `ah` provider pointing at the adapter.

        opencode's built-in providers reject unknown model ids (whitelist), so a
        custom provider declaring our model is required. apiKey is
        `{env:OPENCODE_API_KEY}` (read at runtime); build_env sets it to the
        session id. The Bearer header also carries the session id.
        """
        config = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "ah": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "AnyHarness",
                    "options": {
                        "baseURL": f"{adapter_url}/v1",
                        "apiKey": "{env:OPENCODE_API_KEY}",
                        "headers": {"Authorization": f"Bearer {session_id}"},
                    },
                    "models": {
                        self.model: {
                            "name": self.model,
                            "limit": {"context": 131072, "output": 8192},
                        }
                    },
                }
            },
        }
        try:
            Path(workdir, "opencode.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        except Exception:
            logger.warning("opencode write_config failed (continuing)")

    def build_command(self, prompt: str, harness_args: tuple[str, ...] = ()) -> str:
        opencode_bin = self.config.bin_path()
        cmd = (
            f"{shlex.quote(opencode_bin)} run --model ah/{shlex.quote(self.model)} "
            f"{shlex.quote(prompt)}"
        )
        if harness_args:
            cmd += " " + " ".join(shlex.quote(a) for a in harness_args)
        return cmd

    def build_env(self, adapter_url: str, session_id: str) -> dict[str, str]:
        return {
            "OPENCODE_API_KEY": session_id,
            "SLIME_SESSION_ID": session_id,
        }


__all__ = ["OpencodeHarness"]
