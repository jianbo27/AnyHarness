"""Claude Code harness — launches the Claude Code CLI against the adapter.

The harness runs claude directly via asyncio subprocess (no sandbox
abstraction): it pre-acks bypass-permissions, launches
``claude -p <prompt> --output-format stream-json`` against the local
MetaAdapter (``ANTHROPIC_BASE_URL``), and waits within the time budget.

The adapter the CLI talks to is served out-of-process by ``cli.py`` (an
aiohttp app exposing ``/v1/messages``); the harness only needs its URL.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
from pathlib import Path

logger = logging.getLogger(__name__)


class ClaudeCodeHarness:
    """Launch the Claude Code CLI against the trajectory-capturing adapter.

    Run via :meth:`run`, passing the adapter URL + session id. The harness
    runs claude directly on the local host (asyncio subprocess).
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
    # lives elsewhere.
    claude_bin_env = "CLAUDE_BIN"

    def __init__(self, *, model: str | None = None) -> None:
        self.model = model or os.environ.get("CLAUDE_MODEL", "slime-actor")

    async def write_config(self, workdir: str) -> None:
        """Pre-ack bypass-permissions so claude starts headless.

        Installs the claude CLI if it isn't on PATH (idempotent), then writes
        ``~/.claude.json`` + ``~/.claude/settings.json`` with
        ``hasCompletedOnboarding`` + ``bypassPermissionsModeAccepted``.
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

    async def run(
        self,
        *,
        workdir: str,
        session_id: str,
        adapter_url: str,
        prompt: str,
        time_budget_sec: int,
    ) -> int:
        """Run claude-code to completion and return its exit code.

        Steps: (optional) write_config -> launch ``claude -p <prompt>`` with the
        adapter as ANTHROPIC_BASE_URL -> wait within ``time_budget_sec``.

        The adapter routes requests to their trajectory tree by session id, but
        the id is NOT the upstream API key (forwarding it upstream would 401).
        We pass the session id via SLIME_SESSION_ID (read by the adapter), and let
        claude-code carry the real upstream credential from ANTHROPIC_AUTH_TOKEN /
        ANTHROPIC_API_KEY so the adapter can forward it verbatim to the upstream.
        """
        await self.write_config(workdir)

        claude_bin = os.environ.get(self.claude_bin_env, "claude")
        cmd = f"{shlex.quote(claude_bin)} -p {shlex.quote(prompt)} {self.launch_flags}"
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
            # claude-code sends ANTHROPIC_AUTH_TOKEN as the Authorization: Bearer
            # header; the adapter forwards it verbatim to the messages upstream.
            env["ANTHROPIC_AUTH_TOKEN"] = upstream_token

        full_env = {**os.environ, **env}
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", cmd,
            cwd=workdir,
            env=full_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=time_budget_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            logger.warning("claude_code run timed out after %ds", time_budget_sec)
            return -1
        text = out.decode(errors="replace") if out else ""
        exit_code = proc.returncode if proc.returncode is not None else -1
        if exit_code != 0:
            logger.warning("claude_code run exited %d; tail:\n%s", exit_code, text[-1500:])
        return exit_code


__all__ = ["ClaudeCodeHarness"]
