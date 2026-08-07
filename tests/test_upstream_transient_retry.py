"""Tests for upstream transient-network-error retry (_retry_transient).

A flaky/shared upstream node (e.g. an AReaL-MinT test backend) goes 000 for
tens of seconds then recovers; without retry, that 500s the whole agent turn
(claude code sees the 500 and exits). _retry_transient rides out the outage:
transient errors (aiohttp.ClientError / asyncio.TimeoutError / OSError) are
retried with backoff; non-transient (RuntimeError on >=400) propagate so the
caller sees the server's real verdict, not a masked retry-exhausted error.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import aiohttp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("UPSTREAM_MODE", "sglang-slash-generate")

from anyharness.adapters.upstream.samplingupstream.core import (  # noqa: E402
    _retry_transient,
    _is_transient_network_error,
    _INITIAL_RETRY_DELAY,
    _MAX_RETRY_DELAY,
    _UPSTREAM_TRANSIENT_MAX_ATTEMPTS,
)
from _fakes import ScriptedSession, FakeResp  # noqa: E402


# ---------------------------------------------------------------------------
# _is_transient_network_error — classification
# ---------------------------------------------------------------------------

def test_clienterror_is_transient():
    assert _is_transient_network_error(aiohttp.ClientError("x"))
    assert _is_transient_network_error(aiohttp.ClientConnectorError("req", OSError("x")))


def test_timeout_and_oserror_are_transient():
    assert _is_transient_network_error(asyncio.TimeoutError())
    assert _is_transient_network_error(ConnectionResetError("reset"))
    assert _is_transient_network_error(OSError("[WinError 64] name no longer available"))


def test_runtimeerror_is_not_transient():
    """A >=400 status raises RuntimeError — NOT retried (server's verdict)."""
    assert not _is_transient_network_error(RuntimeError("upstream 400: bad request"))


def test_valueerror_is_not_transient():
    """A non-network programming error propagates immediately, no retry."""
    assert not _is_transient_network_error(ValueError("parse fail"))


# ---------------------------------------------------------------------------
# _retry_transient — retry behavior (fast: monkeypatch the backoff sleep)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    """Make _retry_transient's backoff instant so the tests don't actually wait."""
    # The helper sleeps via asyncio.sleep(delay) between attempts. Patch the
    # async sleep at the module where it's referenced (asyncio.sleep is looked up
    # on the asyncio module each call, so patch asyncio.sleep).
    async def _instant(_):
        return None
    monkeypatch.setattr(asyncio, "sleep", _instant)


def test_retries_then_succeeds():
    """A fn that fails transiently twice then succeeds returns the success value."""
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise aiohttp.ClientError("node down")
        return "ok"

    class _A:
        log_prefix = "test"
        class _L:
            def warning(self, *a, **k): pass
        logger = _L()

    out = asyncio.run(_retry_transient(fn, label="t", adapter=_A(), session_id="s"))
    assert out == "ok"
    assert calls["n"] == 3


def test_non_transient_propagates_immediately():
    """A RuntimeError (>=400) is NOT retried — propagates on the first attempt."""
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise RuntimeError("upstream 400: bad request")

    with pytest.raises(RuntimeError, match="400"):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s"))
    assert calls["n"] == 1, "non-transient error must not retry"


def test_cancelled_propagates_not_retried():
    """CancelledError must not be caught/swallowed by the retry loop."""
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s"))
    assert calls["n"] == 1


def test_exhausts_attempts_then_raises_last():
    """A persistently-transient error retries up to max_attempts then re-raises."""
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise aiohttp.ClientError("still down")

    with pytest.raises(aiohttp.ClientError, match="still down"):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s",
                                       max_attempts=4))
    assert calls["n"] == 4


def test_backoff_ramps_and_caps():
    """The sleep delay ramps by _RETRY_DELAY_RAMP and caps at _MAX_RETRY_DELAY."""
    slept = []

    async def _track_sleep(d):
        slept.append(d)

    async def fn():
        raise aiohttp.ClientError("down")

    import anyharness.adapters.upstream.samplingupstream.core as core
    # Patch the sleep the helper actually calls (asyncio.sleep in core's namespace).
    real_sleep = asyncio.sleep
    async def _capture(d):
        slept.append(d)
        return await real_sleep(0)  # don't actually wait

    # The helper calls asyncio.sleep — patch it on the asyncio module.
    import asyncio as _aio
    orig = _aio.sleep
    _aio.sleep = _capture
    try:
        with pytest.raises(aiohttp.ClientError):
            asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s",
                                           max_attempts=5))
    finally:
        _aio.sleep = orig

    # 4 sleeps between 5 attempts (last attempt raises without sleeping after).
    assert len(slept) == 4
    assert slept[0] == _INITIAL_RETRY_DELAY
    # each subsequent <= prev * ramp, capped at _MAX_RETRY_DELAY
    for prev, cur in zip(slept, slept[1:]):
        assert cur <= min(prev * 1.5, _MAX_RETRY_DELAY) + 1e-9
    assert max(slept) <= _MAX_RETRY_DELAY


def test_default_max_attempts_matches_const():
    """The default max_attempts == _UPSTREAM_TRANSIENT_MAX_ATTEMPTS."""
    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise aiohttp.ClientError("down")

    with pytest.raises(aiohttp.ClientError):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s"))
    assert calls["n"] == _UPSTREAM_TRANSIENT_MAX_ATTEMPTS


def test_rejects_zero_or_negative_max_attempts():
    """max_attempts < 1 raises ValueError up front (not an opaque assert)."""
    async def fn():
        return "ok"  # never reached

    with pytest.raises(ValueError, match="max_attempts"):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s", max_attempts=0))
    with pytest.raises(ValueError, match="max_attempts"):
        asyncio.run(_retry_transient(fn, label="t", adapter=None, session_id="s", max_attempts=-3))
