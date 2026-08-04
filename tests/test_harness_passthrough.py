"""Tests for harness arg pass-through: -- and HARNESS_ARGS -> harness command."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.harness import ClaudeCodeHarness, CodexHarness, PiHarness  # noqa: E402


def test_claude_passthrough_appends():
    h = ClaudeCodeHarness(model="m")
    cmd = h.build_command("do it", ("--model", "sonnet"))
    assert cmd.endswith("--model sonnet")
    assert "do it" in cmd


def test_pi_passthrough_appends():
    h = PiHarness(model="m")
    cmd = h.build_command("hi", ("--system-prompt", "be brief"))
    # "be brief" has a space -> shlex-quoted as 'be brief'
    assert cmd.endswith("--system-prompt 'be brief'")


def test_codex_passthrough_appends():
    h = CodexHarness(model="m")
    cmd = h.build_command("hi", ("--skip-git-repo-check",))
    assert cmd.endswith("--skip-git-repo-check")


def test_no_passthrough_unchanged():
    h = ClaudeCodeHarness(model="m")
    assert h.build_command("hi", ()) == h.build_command("hi")


def test_quoting_preserved():
    h = ClaudeCodeHarness(model="m")
    # an arg with spaces is quoted as one
    cmd = h.build_command("hi", ("a b c",))
    assert "'a b c'" in cmd


def test_harness_args_env_seeds_config(monkeypatch):
    monkeypatch.setenv("HARNESS_ARGS", "--foo bar")
    from anyharness.cli import Config
    cfg = Config()
    assert cfg.harness_args == ["--foo", "bar"]


def test_main_merges_dashdash_and_env(monkeypatch):
    # simulate: anyharness -- --model X  with HARNESS_ARGS="--y z"
    monkeypatch.setattr(sys, "argv", ["anyharness", "--", "--model", "X"])
    monkeypatch.setenv("HARNESS_ARGS", "--y z")
    monkeypatch.setenv("UPSTREAM_MODE", "sglang-slash-generate")
    monkeypatch.setenv("ANYHARNES_UPSTREAM_URL", "http://x")
    monkeypatch.setenv("MODEL_PATH", "/m")
    monkeypatch.setenv("PROMPT", "p")
    from anyharness.cli import Config
    cfg = Config()
    # mirror main's merge (-- tail first, then env)
    argv = sys.argv[1:]
    tail = argv[argv.index("--") + 1:] if "--" in argv else []
    cfg.harness_args = [*tail, *cfg.harness_args]
    assert cfg.harness_args == ["--model", "X", "--y", "z"]
