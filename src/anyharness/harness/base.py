"""Harness base — launch a coding-agent CLI against the trajectory-capturing adapter.

A harness wraps one agent CLI (Claude Code, pi, ...): it writes the agent's
config so the CLI talks to the local adapter, then runs the CLI under a time
budget and returns its exit code. The shared subprocess-with-timeout logic
lives here; subclasses supply the command, the env, and the config write.

AnyHarness runs inside a one-shot RL sandbox, so harnesses write agent config
files directly (``~/.claude.json``, ``~/.pi/agent/models.json``) — there is no
user config to protect across runs.
"""

from __future__ import annotations

import abc
import asyncio
import logging
import shlex

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)


class RunConfig(BaseModel):
    """Startup parameters for one harness run, bundled into one object.

    Built by ``cli.run_once`` from the config + adapter URL + session id;
    ``build_harness`` supplies the model matching the harness type. Replaces the
    five kwargs threaded into ``Harness.run``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    workdir: str
    session_id: str
    adapter_url: str
    prompt: str
    time_budget_sec: int
    model: str
    harness_args: list[str] = []



class Harness(abc.ABC):
    """Base for a coding-agent CLI harness driving the adapter.

    Subclasses implement :meth:`write_config`, :meth:`build_command`, and
    :meth:`build_env`; :meth:`run` is concrete and does the subprocess spawn +
    timed wait.

    ``config`` (:class:`~anyharness.harness.harness_config.HarnessConfig`) holds
    the harness's model + binary path, read once from env. Subclass ctors accept
    optional ``model``/``api`` overrides (for tests); the config is the fallback.
    """

    name: str = "harness"
    # The HarnessConfig for this harness; set by the subclass ctor (or build_harness).
    config: "HarnessConfig | None" = None

    @abc.abstractmethod
    async def write_config(self, workdir: str, adapter_url: str, session_id: str) -> None:
        """Write the agent's config so its CLI reaches the adapter (env / config file)."""

    @abc.abstractmethod
    def build_command(self, prompt: str, harness_args: tuple[str, ...] = ()) -> str:
        """The CLI command string (already shell-quoted).

        ``harness_args`` are user pass-through args (from ``anyharness -- ...``
        / ``HARNESS_ARGS``) appended verbatim after the harness's own flags.
        """

    @abc.abstractmethod
    def build_env(self, adapter_url: str, session_id: str) -> dict[str, str]:
        """Extra env for the CLI subprocess (merged over the current environment)."""

    async def _run_subprocess(
        self, cmd: str, *, env: dict[str, str], workdir: str, timeout: float,
    ) -> tuple[int, str]:
        """Spawn the agent CLI with env+workdir, await within timeout.

        On POSIX this is ``bash -c <cmd>`` (a real shell, so ``build_command``'s
        shell-quoting is honored and shell features work). On Windows we skip the
        shell: ``bash`` on a Windows host with WSL installed resolves to WSL's
        ``bash.exe`` (a Linux process with its own env namespace + loopback), so
        the harness's ``ANTHROPIC_*`` env never reaches claude and requests bypass
        the adapter. Instead we ``shlex.split`` the already-quoted command string
        into an argv and ``create_subprocess_exec`` the CLI directly — the
        harnesses' ``build_command`` output is plain ``bin + flags + quoted args``
        (no pipes/redirects), so the split is lossless and the Windows-native CLI
        inherits the env and shares the host loopback with the adapter.

        Returns (exit_code, stdout_text). On timeout the process is killed and
        exit_code is -1. Mirrors the former LocalSandbox.exec shape.
        """
        import os
        import shlex
        full_env = {**os.environ, **env}
        if os.name == "nt":
            argv = shlex.split(cmd, posix=True)
            if not argv:
                return -1, ""
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=workdir,
                env=full_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                "bash", "-c", cmd,
                cwd=workdir,
                env=full_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            logger.warning("[%s] run timed out after %.0fs", self.name, timeout)
            return -1, ""
        text = out.decode(errors="replace") if out else ""
        return (proc.returncode if proc.returncode is not None else -1), text

    async def run(self, rc: "RunConfig") -> int:
        """Run the agent CLI to completion and return its exit code."""
        await self.write_config(rc.workdir, rc.adapter_url, rc.session_id)
        cmd = self.build_command(rc.prompt, tuple(rc.harness_args))
        env = self.build_env(rc.adapter_url, rc.session_id)
        exit_code, out = await self._run_subprocess(
            cmd, env=env, workdir=rc.workdir, timeout=rc.time_budget_sec,
        )
        if exit_code != 0:
            logger.warning("[%s] run exited %d; tail:\n%s", self.name, exit_code, out[-1500:])
        return exit_code


def quote(arg: str) -> str:
    """shlex.quote, re-exported so subclasses build commands uniformly."""
    return shlex.quote(arg)
