"""Harness for launching coding-agent CLIs.

Exports :class:`ClaudeCodeHarness`, which drives the Claude Code CLI against
the trajectory-capturing adapter (running claude directly via subprocess).
"""

from __future__ import annotations

from .claude_code import ClaudeCodeHarness

__all__ = ["ClaudeCodeHarness"]
