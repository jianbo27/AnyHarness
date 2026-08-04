"""pi harness — launches the pi CLI against the trajectory-capturing adapter.

pi (0.79) resolves providers from ``~/.pi/agent/models.json``. We write an
``ah-messages`` provider there whose ``baseUrl`` is the adapter URL and
``apiKey`` the session id (pi sends it as the Authorization header; the adapter
routes by session id). Then ``pi -p --provider ah-messages --model <id>
--no-session --tools read,bash <prompt>`` runs against the adapter.

AnyHarness runs in a one-shot RL sandbox, so writing the config file directly
is fine — there is no user config to protect.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from pathlib import Path

from .base import Harness

logger = logging.getLogger(__name__)


class PiHarness(Harness):
    """Launch the pi CLI against the trajectory-capturing adapter."""

    name = "pi"

    def __init__(self, *, model: str | None = None, api: str | None = None) -> None:
        from .harness_config import harness_config_for
        self.config = harness_config_for("pi")
        self.model = model or self.config.model
        self.api = api or self.config.api

    async def write_config(self, workdir: str, adapter_url: str, session_id: str) -> None:
        """Write ~/.pi/agent/models.json with an ah-messages provider.

        The provider's baseUrl points at the adapter and apiKey carries the
        session id (so the adapter routes the request to the right tree).
        """
        config = {
            "providers": {
                "ah-messages": {
                    "name": "AnyHarness (anthropic-messages)",
                    "baseUrl": adapter_url,
                    "api": self.api,
                    "apiKey": session_id,
                    "compat": {"supportsEagerToolInputStreaming": False, "allowEmptySignature": True},
                    "models": [{
                        "id": self.model,
                        "name": "ah-anthropic-messages",
                        "reasoning": True,
                        "input": ["text"],
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "contextWindow": 131072,
                        "maxTokens": 8192,
                    }],
                }
            }
        }
        home = os.environ.get("HOME", "/root")
        try:
            pi_dir = Path(home) / ".pi" / "agent"
            pi_dir.mkdir(parents=True, exist_ok=True)
            (pi_dir / "models.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        except Exception:
            logger.warning("pi write_config failed (continuing)")

    def build_command(self, prompt: str, harness_args: tuple[str, ...] = ()) -> str:
        pi_bin = self.config.bin_path()
        cmd = (
            f"{shlex.quote(pi_bin)} -p --offline --provider ah-messages "
            f"--model {shlex.quote(self.model)} --no-session "
            f"--tools read,bash {shlex.quote(prompt)}"
        )
        if harness_args:
            cmd += " " + " ".join(shlex.quote(a) for a in harness_args)
        return cmd

    def build_env(self, adapter_url: str, session_id: str) -> dict[str, str]:
        # SLIME_SESSION_ID lets the adapter resolve the session even if pi sends
        # the provider apiKey (the session id) as the bearer; setting it is
        # belt-and-suspenders so the adapter's _request_session_id prefers it.
        return {"SLIME_SESSION_ID": session_id}


__all__ = ["PiHarness"]
