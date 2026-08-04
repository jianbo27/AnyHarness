"""Tests for per-sid upstream-protocol isolation (mint/tinker sampling_session).

The upstream sampling_session holds cross-turn state, so concurrent sessions
MUST NOT share one (they'd cross-contaminate sequences / collide seq_ids).
This verifies the per-sid state dicts are isolated: two sids on the same
adapter each get their own sampling_session_id + seq_id (from 0), and close()
drops the per-sid state.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from _fakes import ScriptedSession  # noqa: E402
from anyharness.adapters import MetaAdapter, upstream as C  # noqa: E402
from anyharness.adapters.upstream import Session  # noqa: E402

LIVE_TOKENS = [10, 11]
LIVE_LOGPROBS = [-0.1, -0.2]


def _install_env(**extra):
    saved = {k: os.environ.get(k) for k in (
        "UPSTREAM_MODE", "ANYHARNES_UPSTREAM_URL", "ANYHARNES_UPSTREAM_API_KEY", "ANYHARNES_UPSTREAM_BASE_MODEL",
        "ANYHARNES_UPSTREAM_URL", "ANYHARNES_UPSTREAM_BASE_MODEL",
    )}
    os.environ.update(UPSTREAM_MODE="mint-slash-asample",
                      ANYHARNES_UPSTREAM_URL="http://mint.test", ANYHARNES_UPSTREAM_API_KEY="tmlkey",
                      ANYHARNES_UPSTREAM_BASE_MODEL="qwen", **extra)
    return saved


def _restore_env(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _script_for_sid(sid_label):
    """A mint script whose create_sampling_session returns a per-call ssid.

    Uses the callable-script form: the script value IS a callable taking the
    per-suffix call count and returning ``(status, payload)`` — so the Nth
    create_sampling_session returns ssid ``f"{sid_label}:sample:{N}"``."""
    return {
        "/api/v1/create_session": (200, {"session_id": f"svc-{sid_label}"}),
        "/api/v1/create_sampling_session": lambda n: (
            200, {"sampling_session_id": f"{sid_label}:sample:{n}"}),
        "/api/v1/asample": (200, {"request_id": "rid"}),
        "/api/v1/retrieve_future": (200, {
            "sequences": [{"tokens": LIVE_TOKENS, "logprobs": LIVE_LOGPROBS,
                           "routed_experts": None, "stop_reason": "stop"}],
            "prompt_logprobs": None, "type": "sample",
        }),
    }


def _run_one_sid(monkeypatch, sid, adapter):
    """Run one mint turn for ``sid`` on ``adapter`` with a sid-scripted fake."""
    fake = ScriptedSession(_script_for_sid(sid), strict=True)
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: fake)
    turn, _ = asyncio.run(C.call_mint_sample(
        [1], Session(), {"max_tokens": 16}, adapter=adapter, session_id=sid,
    ))
    return turn, fake


def test_mint_two_sids_have_isolated_sampling_sessions(monkeypatch):
    """Two sids on the same adapter each get their OWN sampling_session_id
    (not a shared one) and their OWN seq_id starting at 0."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_one_sid(monkeypatch, "sid-A", adapter)
        _run_one_sid(monkeypatch, "sid-B", adapter)
    finally:
        _restore_env(saved)

    # per-sid state dicts are distinct entries
    assert "sid-A" in adapter._mint_sessions and "sid-B" in adapter._mint_sessions
    a, b = adapter._mint_sessions["sid-A"], adapter._mint_sessions["sid-B"]
    # each sid bootstrapped its own sampling_session_id (not shared)
    assert a["sampling_session_id"] == "sid-A:sample:0"
    assert b["sampling_session_id"] == "sid-B:sample:0"
    assert a["sampling_session_id"] != b["sampling_session_id"]
    # each sid's seq_id starts at 0 -> after 1 turn it's 1 (NOT cumulative across sids)
    assert a["seq_id"] == 1 and b["seq_id"] == 1


def test_mint_close_drops_per_sid_state(monkeypatch):
    """close(sid) drops that sid's per-sid upstream state, so a reopened sid
    bootstraps a fresh sampling_session (not a stale one)."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_one_sid(monkeypatch, "sid-A", adapter)
        assert "sid-A" in adapter._mint_sessions
        asyncio.run(adapter.close("sid-A"))
        assert "sid-A" not in adapter._mint_sessions
        # adapter-level config survives (model_id/base_model are not sid-scoped)
        assert adapter._mint_state.get("base_model") == "qwen"
    finally:
        _restore_env(saved)


def test_mint_same_sid_reuses_cached_sampling_session(monkeypatch):
    """A second turn on the SAME sid reuses the cached per-sid sampling_session
    (setup skipped) and increments that sid's seq_id — isolation doesn't break
    caching within a sid."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_one_sid(monkeypatch, "sid-A", adapter)
        _, fake2 = _run_one_sid(monkeypatch, "sid-A", adapter)
    finally:
        _restore_env(saved)
    # turn 2 reuses cached sampling_session -> setup endpoints not called again
    endpoints = [url.split("/api/v1/", 1)[-1] for url, _, _ in fake2.calls]
    assert "create_session" not in endpoints and "create_sampling_session" not in endpoints
    assert adapter._mint_sessions["sid-A"]["seq_id"] == 2  # incremented within the sid


def test_default_sid_falls_back_to_unique_uuid_not_collide(monkeypatch):
    """When NO sid source is present, two concurrent unidentified requests must
    NOT route to the same tree (the old literal 'default' would). Each gets a
    fresh anon-<uuid> sid -> its own tree."""
    from anyharness.adapters.downstream.common import _request_session_id
    # a request with no SLIME_SESSION_ID env, no Bearer, no x-api-key
    class BareRequest:
        headers: dict = {}
    os.environ.pop("SLIME_SESSION_ID", None)
    sid1 = _request_session_id(BareRequest())
    sid2 = _request_session_id(BareRequest())
    assert sid1 != sid2  # no collision
    assert sid1.startswith("anon-") and sid2.startswith("anon-")
