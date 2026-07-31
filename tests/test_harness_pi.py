"""Tests for PiHarness: config write + command/env shape (no real pi run)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.harness import PiHarness  # noqa: E402


def test_write_config_points_provider_at_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    h = PiHarness(model="qwen3-9b")
    asyncio.run(h.write_config("/tmp", "http://127.0.0.1:18080", "sess-1"))
    cfg = json.loads((tmp_path / ".pi" / "agent" / "models.json").read_text())
    prov = cfg["providers"]["ah-messages"]
    assert prov["baseUrl"] == "http://127.0.0.1:18080"
    assert prov["apiKey"] == "sess-1"  # session id routed as the bearer
    assert prov["api"] == "anthropic-messages"
    assert prov["models"][0]["id"] == "qwen3-9b"


def test_build_command_has_flags():
    h = PiHarness(model="qwen3-9b")
    cmd = h.build_command("Read settings.py")
    assert "--provider ah-messages" in cmd
    assert "--model qwen3-9b" in cmd
    assert "--no-session" in cmd
    assert "--tools read,bash" in cmd
    assert "Read settings.py" in cmd
    assert cmd.startswith("pi -p")


def test_build_env_carries_session_id():
    h = PiHarness(model="m")
    env = h.build_env("http://x", "sid-42")
    assert env["SLIME_SESSION_ID"] == "sid-42"


def test_build_command_custom_bin(monkeypatch):
    monkeypatch.setenv("PI_BIN", "/usr/local/bin/pi")
    h = PiHarness(model="m")
    assert h.build_command("hi").startswith("/usr/local/bin/pi -p")


def test_pi_model_from_env(monkeypatch):
    monkeypatch.setenv("PI_MODEL", "custom-model")
    h = PiHarness()
    assert h.model == "custom-model"


def test_pi_api_from_env(monkeypatch):
    monkeypatch.setenv("PI_API", "openai-responses")
    h = PiHarness()
    assert h.api == "openai-responses"


def test_write_config_creates_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    h = PiHarness(model="m")
    asyncio.run(h.write_config("/tmp", "http://x", "s"))
    assert (tmp_path / ".pi" / "agent" / "models.json").exists()
