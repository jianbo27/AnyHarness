"""Tests for the Harness abstraction: shared subprocess + selection.

_run_subprocess returns exit codes and times out -> -1; build_harness picks
ClaudeCodeHarness vs PiHarness from HARNESS. The subprocess is mocked so no
real CLI runs.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.harness import ClaudeCodeHarness, Harness, PiHarness  # noqa: E402


# --------------------------------------------------------------------------- #
# _run_subprocess (mocked)
# --------------------------------------------------------------------------- #


class _FakeProc:
    def __init__(self, returncode, output=b"ok"):
        self.returncode = returncode
        self._out = output
        self.killed = False

    def __await__(self):  # create_subprocess_exec returns an awaitable
        async def _self():
            return self
        return _self().__await__()

    async def communicate(self):
        return self._out, b""

    def kill(self):
        self.killed = True

    async def wait(self):
        return self.returncode


def test_run_subprocess_returns_exit_code(monkeypatch):
    h = ClaudeCodeHarness(model="m")
    monkeypatch.setattr(asyncio, "create_subprocess_exec",
                        lambda *a, **k: _FakeProc(0, b"done"))
    code, out = asyncio.run(h._run_subprocess("echo hi", env={}, workdir="/tmp", timeout=5))
    assert code == 0 and "done" in out


def test_run_subprocess_nonzero_exit(monkeypatch):
    h = ClaudeCodeHarness(model="m")
    monkeypatch.setattr(asyncio, "create_subprocess_exec",
                        lambda *a, **k: _FakeProc(3, b"err"))
    code, _ = asyncio.run(h._run_subprocess("false", env={}, workdir="/tmp", timeout=5))
    assert code == 3


def test_run_subprocess_timeout_returns_minus_one(monkeypatch):
    h = ClaudeCodeHarness(model="m")
    proc = _FakeProc(0, b"")

    async def _never():
        await asyncio.sleep(100)  # exceeds the tiny timeout below
    proc.communicate = _never
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **k: proc)
    code, _ = asyncio.run(h._run_subprocess("sleep 99", env={}, workdir="/tmp", timeout=0.01))
    assert code == -1
    assert proc.killed


# --------------------------------------------------------------------------- #
# build_harness selection
# --------------------------------------------------------------------------- #


def test_build_harness_default_is_claude(monkeypatch):
    monkeypatch.delenv("HARNESS", raising=False)
    from anyharness.cli import Config, build_harness
    h = build_harness(Config())
    assert isinstance(h, ClaudeCodeHarness)


def test_build_harness_pi(monkeypatch):
    monkeypatch.setenv("HARNESS", "pi")
    monkeypatch.setenv("PI_MODEL", "qwen3-9b")
    from anyharness.cli import Config, build_harness
    h = build_harness(Config())
    assert isinstance(h, PiHarness)
    assert h.model == "qwen3-9b"


def test_build_harness_invalid_raises(monkeypatch):
    monkeypatch.setenv("HARNESS", "bogus")
    from anyharness.cli import Config, build_harness
    with pytest.raises(ValueError, match="HARNESS"):
        build_harness(Config())


def test_build_harness_codex(monkeypatch):
    monkeypatch.setenv("HARNESS", "codex")
    monkeypatch.setenv("CODEX_MODEL", "m1")
    from anyharness.cli import Config, build_harness
    from anyharness.harness import CodexHarness
    h = build_harness(Config())
    assert isinstance(h, CodexHarness)


# --------------------------------------------------------------------------- #
# run() delegates to the hooks (mocked subprocess)
# --------------------------------------------------------------------------- #


def test_run_calls_write_config_and_subprocess(monkeypatch):
    h = ClaudeCodeHarness(model="m")
    calls = {"write_config": False, "cmd": None}
    await_write = h.write_config

    async def fake_write(workdir, adapter_url, session_id):
        calls["write_config"] = True
    monkeypatch.setattr(h, "write_config", fake_write)
    monkeypatch.setattr(asyncio, "create_subprocess_exec",
                        lambda *a, **k: _FakeProc(0, b"ran"))
    from anyharness.harness.base import RunConfig
    rc = RunConfig(workdir="/tmp", session_id="s", adapter_url="http://x",
                   prompt="hi", time_budget_sec=5, model="m")
    code = asyncio.run(h.run(rc))
    assert code == 0
    assert calls["write_config"] is True
