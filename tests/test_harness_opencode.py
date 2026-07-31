"""Tests for OpencodeHarness: config write + command/env (no real opencode run)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.harness import OpencodeHarness  # noqa: E402


def test_write_config_points_provider_at_adapter(tmp_path):
    h = OpencodeHarness(model="qwen3-9b")
    asyncio.run(h.write_config(str(tmp_path), "http://127.0.0.1:18080", "sess-1"))
    cfg = json.loads((tmp_path / "opencode.json").read_text())
    prov = cfg["provider"]["ah"]
    assert prov["npm"] == "@ai-sdk/openai-compatible"
    assert prov["options"]["baseURL"] == "http://127.0.0.1:18080/v1"
    assert prov["options"]["apiKey"] == "{env:OPENCODE_API_KEY}"
    assert prov["options"]["headers"]["Authorization"] == "Bearer sess-1"
    assert "qwen3-9b" in prov["models"]


def test_build_command_has_run_and_model():
    h = OpencodeHarness(model="qwen3-9b")
    cmd = h.build_command("Fix the bug")
    assert cmd.startswith("opencode run")
    assert "--model ah/qwen3-9b" in cmd
    assert "Fix the bug" in cmd


def test_build_command_passthrough():
    h = OpencodeHarness(model="m")
    cmd = h.build_command("hi", ("--auto",))
    assert cmd.endswith("--auto")


def test_build_env_carries_session_id():
    h = OpencodeHarness(model="m")
    env = h.build_env("http://x", "sid-7")
    assert env["OPENCODE_API_KEY"] == "sid-7"
    assert env["SLIME_SESSION_ID"] == "sid-7"


def test_opencode_model_from_env(monkeypatch):
    monkeypatch.setenv("OPENCODE_MODEL", "env-model")
    assert OpencodeHarness().model == "env-model"


def test_build_command_custom_bin(monkeypatch):
    monkeypatch.setenv("OPENCODE_BIN", "/usr/local/bin/opencode")
    h = OpencodeHarness(model="m")
    assert h.build_command("hi").startswith("/usr/local/bin/opencode run")


def test_build_harness_selects_opencode(monkeypatch):
    monkeypatch.setenv("HARNESS", "opencode")
    monkeypatch.setenv("OPENCODE_MODEL", "m1")
    from anyharness.cli import Config, build_harness
    h = build_harness(Config())
    assert isinstance(h, OpencodeHarness)
    assert h.model == "m1"
