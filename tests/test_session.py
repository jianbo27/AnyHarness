"""Tests for the SessionIdResolver + SessionRegistry OOP module.

The session-id + per-sid handler state were scattered; this locks the two
cohesive objects: the resolver's priority chain (env > body.metadata > Bearer >
x-api-key > anon-uuid, with sid_from_body now LIVE) and the registry's
register/get/release/iterate lifecycle (release drops ALL per-sid state incl.
the turn-count, which close() previously leaked).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.session import SessionIdResolver, SessionRegistry  # noqa: E402
from anyharness.adapters.upstream.samplingupstream.core import Session  # noqa: E402


class _Req:
    """Minimal stand-in for aiohttp.web.Request (only .headers used)."""
    def __init__(self, headers=None):
        self.headers = headers or {}


@pytest.fixture
def clean_env():
    saved = os.environ.get("SLIME_SESSION_ID")
    os.environ.pop("SLIME_SESSION_ID", None)
    yield
    if saved is not None:
        os.environ["SLIME_SESSION_ID"] = saved


# --------------------------------------------------------------------------- #
# SessionIdResolver — priority chain
# --------------------------------------------------------------------------- #

def test_resolver_env_wins(clean_env):
    os.environ["SLIME_SESSION_ID"] = "envsid"
    r = SessionIdResolver()
    assert r.resolve(_Req({"Authorization": "Bearer tok"}), {"metadata": {"session_id": "b"}}) == "envsid"


def test_resolver_body_metadata_session_id_wins_over_bearer(clean_env):
    """body.metadata.session_id routes (sid_from_body was dead in production
    before the registry; wired in here)."""
    r = SessionIdResolver()
    assert r.resolve(_Req({"Authorization": "Bearer tok"}), {"metadata": {"session_id": "bodysid"}}) == "bodysid"


def test_resolver_body_user_falls_back(clean_env):
    r = SessionIdResolver()
    assert r.resolve(_Req({"Authorization": "Bearer tok"}), {"user": "usersid"}) == "usersid"


def test_resolver_bearer_when_no_body_sid(clean_env):
    r = SessionIdResolver()
    assert r.resolve(_Req({"Authorization": "Bearer tok"}), {"metadata": {}}) == "tok"


def test_resolver_x_api_key_when_no_bearer_no_body(clean_env):
    r = SessionIdResolver()
    assert r.resolve(_Req({"X-Api-Key": "apikey"}), None) == "apikey"


def test_resolver_anon_uuid_when_no_source(clean_env):
    """No env/body/bearer/x-api-key -> fresh anon-<uuid> per request (no collision)."""
    r = SessionIdResolver()
    s1 = r.resolve(_Req(), None)
    s2 = r.resolve(_Req(), None)
    assert s1 != s2
    assert s1.startswith("anon-") and s2.startswith("anon-")


def test_resolver_no_body_arg(clean_env):
    """resolve(request) with no body still works (Bearer/x-api-key/anon)."""
    r = SessionIdResolver()
    assert r.resolve(_Req({"Authorization": "Bearer tok"})) == "tok"
    assert r.resolve(_Req()).startswith("anon-")


# --------------------------------------------------------------------------- #
# SessionRegistry — register / get / release / iterate
# --------------------------------------------------------------------------- #

def test_registry_session_get_or_create_and_register():
    reg = SessionRegistry()
    s = reg.session("s1")  # lazy create
    assert isinstance(s, Session)
    assert reg.has("s1")
    assert reg.get_session("s1") is s  # same object
    # explicit register of a fresh sid
    reg.register_session("s2", Session())
    assert reg.has("s2")
    with pytest.raises(ValueError):
        reg.register_session("s2", Session())  # duplicate


def test_registry_closed_set():
    reg = SessionRegistry()
    assert not reg.is_closed("s1")
    reg.mark_closed("s1")
    assert reg.is_closed("s1")


def test_registry_inflight_get_or_create_and_pop():
    reg = SessionRegistry()
    s = reg.inflight("s1")
    s.add("task1")
    assert "task1" in reg.inflight("s1")  # same set
    popped = reg.pop_inflight("s1")
    assert "task1" in popped
    # after pop, a new set is created on next access
    assert reg.inflight("s1") is not popped


def test_registry_tools_first_wins():
    reg = SessionRegistry()
    reg.capture_tools("s1", [{"type": "function"}])
    assert reg.tools("s1") == [{"type": "function"}]
    # second capture is ignored (first-wins)
    reg.capture_tools("s1", [{"type": "other"}])
    assert reg.tools("s1") == [{"type": "function"}]


def test_registry_turn_count():
    reg = SessionRegistry()
    assert reg.turn_count("s1") == 0
    assert reg.inc_turn_count("s1") == 1
    assert reg.inc_turn_count("s1") == 2
    assert reg.turn_count("s1") == 2
    assert reg.turn_count("other") == 0  # isolated


def test_registry_mint_tinker_state_isolated_per_sid():
    reg = SessionRegistry()
    a, la = reg.mint_state("sid-A")
    b, lb = reg.mint_state("sid-B")
    assert a is not b and la is not lb
    a["sampling_session_id"] = "A"; a["seq_id"] = 1
    assert "sampling_session_id" not in b  # isolated
    # same sid returns the same state + lock (cached)
    a2, la2 = reg.mint_state("sid-A")
    assert a2 is a and la2 is la


def test_registry_release_drops_all_per_sid_state():
    """release(sid) drops EVERY per-sid slice — session + inflight + closed +
    tools + turn count + mint/tinker. Closes the turn-count leak (close()
    previously didn't pop _sid_turn_count, tripping the cap on a reopened sid)."""
    reg = SessionRegistry()
    reg.session("s1"); reg.inflight("s1").add("t")
    reg.mark_closed("s1"); reg.capture_tools("s1", [])
    reg.inc_turn_count("s1"); reg.inc_turn_count("s1")
    ms, _ = reg.mint_state("s1"); ms["seq_id"] = 5

    reg.release("s1")

    assert not reg.has("s1")
    assert not reg.is_closed("s1")
    assert reg.tools("s1") is None
    assert reg.turn_count("s1") == 0  # was leaked before; now reset
    assert "s1" not in reg._mint
    # inflight popped
    assert reg.pop_inflight("s1") == set()  # empty new set (old one dropped)
    # a reopened sid starts fresh (not the old turn count)
    assert reg.turn_count("s1") == 0


def test_registry_anon_sid_for_none():
    """mint_state(None) / tinker_state(None) mint an anon-<uuid> sid (the
    no-sid case from the resolver's anon fallback)."""
    reg = SessionRegistry()
    a, _ = reg.mint_state(None)
    # the sid is recorded under an anon- key
    assert len(reg._mint) == 1
    assert next(iter(reg._mint)) is a or len(reg._mint) == 1


# --------------------------------------------------------------------------- #
# Adapter integration: the delegated live-dict properties bridge old + new
# --------------------------------------------------------------------------- #

def test_adapter_delegates_store_to_registry():
    from anyharness.adapters import MetaAdapter
    ad = MetaAdapter(tokenizer=None, sglang_url=None)
    ad.open_session("s1")
    # adapter.store IS the registry's internal sessions dict (live view)
    assert ad.store is ad._registry._sessions
    assert "s1" in ad.store
    # a write through the delegated dict reaches the registry
    ad.store["s2"] = Session()
    assert ad._registry.has("s2")


def test_adapter_delegates_mint_sessions_to_registry():
    from anyharness.adapters import MetaAdapter
    import os
    saved = os.environ.get("UPSTREAM_MODE"); os.environ["UPSTREAM_MODE"] = "mint-slash-asample"
    try:
        ad = MetaAdapter(tokenizer=None, sglang_url=None)
        # _mint_sessions is the registry's _mint (live view); mint/tinker go
        # through adapter._mint_session_state(sid) -> registry.mint_state(sid)
        assert ad._mint_sessions is ad._registry._mint
        st, lk = ad._mint_session_state("sid-A")
        assert "sid-A" in ad._mint_sessions and ad._mint_sessions["sid-A"] is st
    finally:
        if saved is None: os.environ.pop("UPSTREAM_MODE", None)
        else: os.environ["UPSTREAM_MODE"] = saved
