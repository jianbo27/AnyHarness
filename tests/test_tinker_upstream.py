"""Tinker (Thinking Machines) ``asample`` upstream: native token-in token-out.

Shapes mirror a live capture of the TM gateway (tinker SDK 0.24.0, Nemotron-120B):

    POST /api/v1/client/config          -> {...config...}         (tml-key)
    POST /api/v1/auth/token             -> {"jwt": "..."}         (tml-key -> PJWT)
    POST /api/v1/create_session         -> {"session_id": "..."}  (jwt)
    POST /api/v1/create_sampling_session -> {"sampling_session_id": "<sid>:sample:0"}  (jwt)
    POST /api/v1/asample                -> {"request_id": "..."}  (jwt + backpressure header)
    POST /api/v1/retrieve_future
        -> {"sequences": [{"tokens": [...], "logprobs": [...], "stop_reason": "stop"}],
            "prompt_logprobs": [...], "type": "retrieve_future"}

The point of this mode is the 6-step PJWT protocol: the tml-key is exchanged for
a JWT, a sampling session is created, and the asample call must carry
``x-tinker-sampling-backpressure: 1`` or the gateway rejects it as
"Tinker SDK is outdated". JWT + sampling_session are cached across turns.
"""
# ponytail: one check per non-trivial protocol invariant (6-step order, JWT
# cache reuse, seq_id increment, backpressure header, top-level sequences parse).

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("UPSTREAM_MODE", "sglang-slash-generate")

from anyharness.adapters import upstream as C  # noqa: E402
from anyharness.adapters import MetaAdapter  # noqa: E402

LIVE_TOKENS = [1311, 2331, 85103, 1046, 47427, 1010, 1293, 1603]
LIVE_LOGPROBS = [-2.26, -4.08, -8.85, -1.2, -0.5, -3.1, -2.7, -1.9]

TINKER_ENV = ("UPSTREAM_MODE", "TINKER_BASE_URL", "TINKER_API_KEY",
              "TINKER_BASE_MODEL", "TINKER_MODEL_ID", "TINKER_LOGPROBS",
              "TINKER_TOPK_PROMPT_LOGPROBS", "TINKER_FUTURE_TIMEOUT",
              "MODEL_PATH", "PROMPT")


class _Session:
    sampling_defaults: dict = {}
    max_context_tokens = 0


def _install_env(**extra) -> dict:
    saved = {k: os.environ.get(k) for k in TINKER_ENV}
    os.environ.update(
        UPSTREAM_MODE="tinker-slash-asample",
        TINKER_BASE_URL="https://tinker.invalid/services/tinker-prod",
        TINKER_API_KEY="tml-test-key",
        TINKER_BASE_MODEL="nvidia/X",
        MODEL_PATH="/fake", PROMPT="probe", **extra,
    )
    return saved


def _restore_env(saved: dict) -> None:
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


class _FakePost:
    def __init__(self, status: int, payload: dict) -> None:
        self.status, self._payload = status, payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self, content_type=None):
        return self._payload

    async def text(self):
        return str(self._payload)


class _FakeSession:
    """Replays scripted replies per endpoint; records url + body + headers."""

    def __init__(self, script: dict) -> None:
        self.script = script
        self.calls: list[tuple[str, dict, dict]] = []  # url, body, headers

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json or {}, headers or {}))
        for suffix, (status, payload) in self.script.items():
            if url.endswith(suffix):
                return _FakePost(status, payload)
        return _FakePost(404, {"detail": f"no script for {url}"})


def _run_tinker(monkeypatch, script, *, body=None, session=None,
                prompt_ids=(1, 2, 3, 4), adapter=None):
    fake = _FakeSession(script)
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: fake)
    if adapter is None:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    turn = asyncio.run(C.call_tinker_sample(
        list(prompt_ids), session or _Session(), body or {"max_tokens": 8},
        adapter=adapter, session_id="tk-sid",
    ))
    return turn, fake


# Script for the 4 setup steps + asample + retrieve_future. The setup steps are
# only hit on the first turn (JWT + sampling_session cached after).
SETUP = {
    "/client/config": (200, {"sample_max_concurrent_requests": 10}),
    "/auth/token": (200, {"jwt": "jwt-FAKE"}),
    "/create_session": (200, {"session_id": "sess-1"}),
    "/create_sampling_session": (200, {"sampling_session_id": "sess-1:sample:0"}),
    "/asample": (200, {"request_id": "req-1"}),
    "/retrieve_future": (200, {
        "sequences": [{"tokens": LIVE_TOKENS, "logprobs": LIVE_LOGPROBS,
                       "stop_reason": "stop"}],
        "prompt_logprobs": [None, None], "type": "retrieve_future",
    }),
}


def _endpoints(fake):
    """Ordered list of endpoint paths called (stripped of host/api/v1 prefix)."""
    out = []
    for url, _, _ in fake.calls:
        # endpoint is everything after /api/v1/ (e.g. client/config, auth/token)
        tail = url.split("/api/v1/", 1)[-1]
        if tail not in out or out[-1] != tail:
            out.append(tail)
    return out


def test_tinker_runs_full_six_step_protocol_on_first_turn(monkeypatch):
    """First turn hits all 6 endpoints in order: client/config -> auth/token ->
    create_session -> create_sampling_session -> asample -> retrieve_future."""
    saved = _install_env()
    try:
        turn, fake = _run_tinker(monkeypatch, SETUP, prompt_ids=[9707, 11])
    finally:
        _restore_env(saved)
    eps = _endpoints(fake)
    assert eps == ["client/config", "auth/token", "create_session",
                   "create_sampling_session", "asample", "retrieve_future"], (
        f"first turn must run all 6 steps in order, got {eps}")
    assert turn.output_ids == LIVE_TOKENS
    assert turn.output_log_probs == pytest.approx(LIVE_LOGPROBS)
    assert len(turn.output_ids) == len(turn.output_log_probs)
    assert turn.prompt_ids == [9707, 11]
    assert turn.finish_reason == "stop"


def test_tinker_caches_jwt_and_session_across_turns(monkeypatch):
    """Second turn reuses the cached JWT + sampling_session_id: the 4 setup
    endpoints are NOT called again; only asample + retrieve_future run."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_tinker(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
        # second turn on the SAME adapter (shared _tinker_state)
        turn2, fake2 = _run_tinker(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
    finally:
        _restore_env(saved)
    eps2 = _endpoints(fake2)
    assert eps2 == ["asample", "retrieve_future"], (
        f"cached JWT/session must skip the 4 setup steps on turn 2, got {eps2}")
    assert turn2.output_ids == LIVE_TOKENS


def test_tinker_asample_carries_backpressure_header(monkeypatch):
    """Without `x-tinker-sampling-backpressure: 1` the gateway returns
    'SDK is outdated'; the call must send it. Pins the outdated-killer header."""
    saved = _install_env()
    try:
        _, fake = _run_tinker(monkeypatch, SETUP, prompt_ids=[1])
    finally:
        _restore_env(saved)
    asample_calls = [(u, h) for u, _, h in fake.calls if u.endswith("/asample")]
    assert len(asample_calls) == 1
    _, hdr = asample_calls[0]
    assert hdr.get("x-tinker-sampling-backpressure") == "1", (
        "asample must carry x-tinker-sampling-backpressure: 1 (outdated-killer)")
    # JWT (not raw tml-key) authenticates asample
    assert hdr.get("x-api-key") == "jwt-FAKE"


def test_tinker_seq_id_increments_per_turn(monkeypatch):
    """seq_id starts at 0 and increments each turn; the second asample sends
    seq_id=1."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_tinker(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
        _run_tinker(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
        assert adapter._tinker_state["seq_id"] == 2
    finally:
        _restore_env(saved)


def test_tinker_asample_body_has_type_sample_and_sampling_session(monkeypatch):
    """asample body matches SDK 0.24.0: type='sample', sampling_session_id,
    seq_id, prompt_logprobs, topk_prompt_logprobs, prompt.chunks[].tokens."""
    saved = _install_env()
    try:
        _, fake = _run_tinker(monkeypatch, SETUP, prompt_ids=[10, 20])
    finally:
        _restore_env(saved)
    asample_body = next(b for u, b, _ in fake.calls if u.endswith("/asample"))
    assert asample_body["type"] == "sample"
    assert asample_body["num_samples"] == 1
    assert asample_body["prompt"]["chunks"][0]["tokens"] == [10, 20]
    assert asample_body["prompt"]["chunks"][0]["type"] == "encoded_text"
    assert asample_body["sampling_session_id"] == "sess-1:sample:0"
    assert asample_body["seq_id"] == 0
    assert asample_body["prompt_logprobs"] is True
    assert "topk_prompt_logprobs" in asample_body


def test_tinker_drops_logprobs_on_count_mismatch(monkeypatch):
    """If the server returns tokens != logprobs length, drop logprobs rather
    than feed a misaligned pair into record_turn."""
    saved = _install_env()
    script = dict(SETUP)
    script["/retrieve_future"] = (200, {
        "sequences": [{"tokens": [1, 2, 3], "logprobs": [-0.1, -0.2],
                       "stop_reason": "stop"}], "type": "retrieve_future"})
    try:
        turn, _ = _run_tinker(monkeypatch, script, prompt_ids=[1])
    finally:
        _restore_env(saved)
    assert turn.output_ids == [1, 2, 3]
    assert turn.output_log_probs == []  # mismatched -> dropped


def test_tinker_asample_error_raises(monkeypatch):
    saved = _install_env()
    script = dict(SETUP)
    script["/asample"] = (400, {"detail": "Tinker SDK is outdated."})
    try:
        with pytest.raises(RuntimeError, match="tinker asample 400"):
            _run_tinker(monkeypatch, script, prompt_ids=[1])
    finally:
        _restore_env(saved)


if __name__ == "__main__":
    # Self-check needs a real monkeypatch (patches C.aiohttp.ClientSession);
    # run via pytest instead. This confirms import + collection only.
    print("module imports clean; run with: pytest", __file__)

