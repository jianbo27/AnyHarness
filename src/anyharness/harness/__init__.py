"""Harnesses for launching coding-agent CLIs against the adapter.

:class:`Harness` is the base; :class:`ClaudeCodeHarness` and :class:`PiHarness`
drive the Claude Code and pi CLIs respectively. Selected at runtime via the
``HARNESS`` env var (see :func:`anyharness.cli.build_harness`).
"""

from __future__ import annotations

from .base import Harness
from .claude_code import ClaudeCodeHarness
from .codex import CodexHarness
from .opencode import OpencodeHarness
from .pi import PiHarness

__all__ = ["Harness", "ClaudeCodeHarness", "CodexHarness", "OpencodeHarness", "PiHarness"]
