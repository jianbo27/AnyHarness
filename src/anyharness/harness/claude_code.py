"""Claude Code harness — launches the Claude Code CLI against the adapter.

The harness runs claude directly via asyncio subprocess (no sandbox
abstraction): it pre-acks bypass-permissions, launches
``claude -p <prompt> --output-format stream-json`` against the local
MetaAdapter (``ANTHROPIC_BASE_URL``), and waits within the time budget.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
from pathlib import Path

from .base import Harness

logger = logging.getLogger(__name__)


class ClaudeCodeHarness(Harness):
    """Launch the Claude Code CLI against the trajectory-capturing adapter.

    Run via :meth:`run` (inherited), passing the adapter URL + session id. The
    harness env-injects ``ANTHROPIC_BASE_URL`` / ``ANTHROPIC_MODEL`` /
    ``SLIME_SESSION_ID`` and carries the upstream credential through.
    """

    name = "claude_code"

    # Flags mirror Slime's launch_flags, minus --include-hook-events (not
    # needed for trajectory capture) to keep the stream lean.
    launch_flags = (
        "--permission-mode bypassPermissions "
        "--output-format stream-json --include-partial-messages --verbose"
    )

    static_env = {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }

    # Assumption: the `claude` CLI is installed and on PATH before run() is
    # called. Override the binary with CLAUDE_BIN (default "claude") if it
    # lives elsewhere. The config reads env once; model override is for tests.

    def __init__(self, *, model: str | None = None) -> None:
        from .harness_config import harness_config_for
        self.config = harness_config_for("claude")
        self.model = model or self.config.model

    async def write_config(self, workdir: str, adapter_url: str, session_id: str) -> None:
        """Pre-ack bypass-permissions so claude starts headless.

        Installs the claude CLI if it isn't on PATH (idempotent), then writes
        ``~/.claude.json`` + ``~/.claude/settings.json`` with
        ``hasCompletedOnboarding`` + ``bypassPermissionsModeAccepted``.
        ``adapter_url``/``session_id`` are unused (claude reads them from env,
        set in :meth:`build_env`) but kept for the Harness interface.
        """
        # Install the CLI if it isn't on PATH yet (idempotent: skip if present).
        try:
            proc = await asyncio.create_subprocess_exec(
                "bash", "-c",
                "command -v claude >/dev/null 2>&1 || "
                "sudo npm install -g @anthropic-ai/claude-code >/tmp/cc_install.log 2>&1; "
                "echo INSTALL_RC=$?",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                await asyncio.wait_for(proc.communicate(), timeout=180)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        except Exception:
            logger.warning("claude-code install step failed (continuing)")

        settings = json.dumps({"hasCompletedOnboarding": True, "bypassPermissionsModeAccepted": True})
        home = os.environ.get("HOME", "/root")
        try:
            claude_dir = Path(home) / ".claude"
            claude_dir.mkdir(parents=True, exist_ok=True)
            (Path(home) / ".claude.json").write_text(settings, encoding="utf-8")
            (claude_dir / "settings.json").write_text(settings, encoding="utf-8")
        except Exception:
            logger.warning("write_config failed (continuing); bypass-permissions may prompt")

    def build_command(self, prompt: str, harness_args: tuple[str, ...] = ()) -> str:
        claude_bin = self.config.bin_path()
        cmd = f"{shlex.quote(claude_bin)} -p {shlex.quote(prompt)} {self.launch_flags}"
        if harness_args:
            cmd += " " + " ".join(shlex.quote(a) for a in harness_args)
        return cmd

    def build_env(self, adapter_url: str, session_id: str) -> dict[str, str]:
        # Carry the real upstream credential through to claude-code (it sends it
        # as the Authorization header, which the adapter forwards to the upstream).
        upstream_token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
        env = {
            "ANTHROPIC_BASE_URL": adapter_url,
            "ANTHROPIC_MODEL": self.model,
            "SLIME_SESSION_ID": session_id,
            **self.static_env,
        }
        if upstream_token:
            # Set BOTH: claude >=2.1 reads its key from ANTHROPIC_API_KEY (its
            # apiKeySource reports "ANTHROPIC_API_KEY" and ignores _AUTH_TOKEN,
            # so with only the latter it treats apiKeySource="none" and skips the
            # adapter entirely). ANTHROPIC_AUTH_TOKEN is kept so the harness's
            # documented "claude sends it as the Authorization: Bearer header"
            # path still works on older CLIs. The adapter forwards upstream
            # using ANYHARNES_UPSTREAM_API_KEY regardless.
            env["ANTHROPIC_API_KEY"] = upstream_token
            env["ANTHROPIC_AUTH_TOKEN"] = upstream_token
        return env


__all__ = ["ClaudeCodeHarness"]
