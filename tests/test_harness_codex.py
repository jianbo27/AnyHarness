"""Tests for CodexHarness: config write + command/env shape (no real codex run)."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.harness import CodexHarness  # noqa: E402


def _read_config(tmp_path: Path) -> str:
    return (tmp_path / ".codex" / "config.toml").read_text()


def test_write_config_points_provider_at_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    h = CodexHarness(model="m1")
    asyncio.run(h.write_config("/tmp", "http://127.0.0.1:18080", "sess-1"))
    toml = _read_config(tmp_path)
    assert 'model = "m1"' in toml
    assert 'model_provider = "ah"' in toml
    assert 'base_url = "http://127.0.0.1:18080"' in toml
    assert 'experimental_bearer_token = "sess-1"' in toml
    assert "requires_openai_auth = false" in toml


def test_write_config_is_valid_toml(tmp_path, monkeypatch):
    import tomllib
    monkeypatch.setenv("HOME", str(tmp_path))
    h = CodexHarness(model="m1")
    asyncio.run(h.write_config("/tmp", "http://x:18080", "s"))
    cfg = tomllib.loads(_read_config(tmp_path))
    prov = cfg["model_providers"]["ah"]
    assert prov["base_url"] == "http://x:18080"
    assert prov["experimental_bearer_token"] == "s"
    assert prov["requires_openai_auth"] is False
    assert cfg["model_provider"] == "ah"
    assert cfg["model"] == "m1"


def test_build_command_has_exec_and_model():
    h = CodexHarness(model="gpt-5")
    cmd = h.build_command("Fix the bug")
    assert cmd.startswith("codex exec")
    assert "-m gpt-5" in cmd
    assert "Fix the bug" in cmd


def test_build_env_carries_session_id():
    h = CodexHarness(model="m")
    assert h.build_env("http://x", "sid-7")["SLIME_SESSION_ID"] == "sid-7"


def test_codex_model_from_env(monkeypatch):
    monkeypatch.setenv("CODEX_MODEL", "env-model")
    assert CodexHarness().model == "env-model"


def test_build_command_custom_bin(monkeypatch):
    monkeypatch.setenv("CODEX_BIN", "/usr/local/bin/codex")
    h = CodexHarness(model="m")
    assert h.build_command("hi").startswith("/usr/local/bin/codex exec")


def test_build_harness_selects_codex(monkeypatch):
    monkeypatch.setenv("HARNESS", "codex")
    monkeypatch.setenv("CODEX_MODEL", "m1")
    from anyharness.cli import Config, build_harness
    h = build_harness(Config())
    assert isinstance(h, CodexHarness)
    assert h.model == "m1"
