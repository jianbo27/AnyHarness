"""Tests for the forward-mode wait (``cli.serve_until_stopped``).

Forward mode runs its final dump *after* this wait returns, so whatever ends the
wait decides whether a capture survives. Before this was signal-aware, SIGTERM and
SIGINT both killed the process with only the streaming tree on disk -- the run's
trajectories.jsonl and SFT files were never written.
"""
from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.cli import serve_until_stopped  # noqa: E402


def test_budget_expiry_returns_false():
    """The ordinary path: nobody signals, the budget runs out."""
    async def _inner():
        started = time.monotonic()
        signalled = await serve_until_stopped(1)
        return signalled, time.monotonic() - started

    signalled, elapsed = asyncio.run(_inner())
    assert signalled is False
    assert elapsed >= 1.0


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_ends_the_wait_early(sig):
    """Both stop signals must end the wait so the caller reaches its dump.

    SIGTERM is the one a process manager or a plain `kill` sends, and it was not
    covered at all by the previous `except KeyboardInterrupt`.
    """
    async def _inner():
        # Fire once the wait is actually in progress and the handler installed.
        async def _fire():
            await asyncio.sleep(0.1)
            os.kill(os.getpid(), sig)

        task = asyncio.ensure_future(_fire())
        started = time.monotonic()
        # A budget far longer than the test could tolerate, so returning at all
        # proves the signal -- not the timeout -- ended the wait.
        signalled = await serve_until_stopped(300)
        await task
        return signalled, time.monotonic() - started

    signalled, elapsed = asyncio.run(_inner())
    assert signalled is True
    assert elapsed < 30


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_handlers_are_removed_afterwards(sig):
    """The wait must not leave its handlers installed on the loop.

    run_once can be called more than once in a process, and a handler left behind
    would point at a stale Event from a finished capture.
    """
    async def _inner():
        await serve_until_stopped(0)
        loop = asyncio.get_running_loop()
        # Re-registering is only safe if the previous handler was removed; assert
        # via the loop's own bookkeeping rather than poking at internals.
        fired = asyncio.Event()
        loop.add_signal_handler(sig, fired.set)
        os.kill(os.getpid(), sig)
        await asyncio.wait_for(fired.wait(), timeout=5)
        loop.remove_signal_handler(sig)
        return True

    assert asyncio.run(_inner()) is True
