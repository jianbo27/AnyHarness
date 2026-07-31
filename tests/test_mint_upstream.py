"""Mint ``asample`` upstream: native token-in token-out (Mint gateway, tinker 0.22.x).

Verified live against mint-training-api.macaron.xin (Mint gateway,
pjwt_auth_enabled=false). The protocol is the tinker create_session +
create_sampling_session + asample + retrieve_future flow, but WITHOUT the
auth/token JWT exchange (the tml-key authenticates every endpoint directly):

    POST /api/v1/create_session             -> {"session_id": "..."}      (tml-key)
    POST /api/v1/create_sampling_session     -> {"sampling_session_id": "<sid>"}  (base_model loads LoRA)
    POST /api/v1/asample                     -> {"request_id": "..."}     (tml-key + backpressure)
    POST /api/v1/retrieve_future
        -> {"sequences": [{"tokens": [...], "logprobs": [...], "stop_reason": "..."}],
            "prompt_logprobs": [...], "type": "..."}

Without create_sampling_session, asample fails "invalid resource transition from
failed/closed to accept_task" (the LoRA resource is never loaded). The asample
call must carry ``x-tinker-sampling-backpressure: 1``.
"""
# ponytail: one check per non-trivial protocol invariant (4-step order, session
# cache reuse, backpressure header, seq_id increment, top-level sequences parse).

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

# one real capture: 16 sampled tokens with 16 matching logprobs
LIVE_TOKENS = [198, 71093, 12305, 198, 2, 257, 653, 257, 653, 257, 653, 257, 653, 257, 653, 257]
LIVE_LOGPROBS = [-1.9855, -3.0521, -1.1766, -0.0031, -2.1309, -3.0902, -2.7960, -2.5778,
                 -1.3289, -1.0616, -1.0152, -0.6392, -0.9024, -0.4210, -0.6943, -0.3957]

MINT_ENV = ("UPSTREAM_MODE", "MINT_BASE_URL", "MINT_API_KEY", "MINT_BASE_MODEL",
            "MINT_MODEL_ID", "MINT_PROMPT_LOGPROBS", "MINT_TOPK_PROMPT_LOGPROBS",
            "MINT_LOGPROBS", "MODEL_PATH", "PROMPT")


class _Session:
    sampling_defaults: dict = {}
    max_context_tokens = 0


def _install_env(**extra) -> dict:
    saved = {k: os.environ.get(k) for k in MINT_ENV}
    os.environ.update(UPSTREAM_MODE="mint-slash-asample", MINT_BASE_URL="http://mint.invalid:28000",
                      MINT_API_KEY="test-key", MINT_BASE_MODEL="Qwen/Qwen3.6-35B-A3B",
                      MODEL_PATH="/fake", PROMPT="probe", **extra)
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
    """Replays scripted replies per endpoint; records url + body + headers.

    A script value may be a single (status, payload) tuple, a callable taking
    the call count, or a list of such tuples replayed in order (stateful)."""

    def __init__(self, script: dict) -> None:
        self.script = script
        self.calls: list[tuple[str, dict, dict]] = []
        self._counts: dict[str, int] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json or {}, headers or {}))
        for suffix, val in self.script.items():
            if url.endswith(suffix):
                n = self._counts.get(suffix, 0)
                self._counts[suffix] = n + 1
                if isinstance(val, list):
                    status, payload = val[min(n, len(val) - 1)]
                elif callable(val):
                    status, payload = val(n)
                else:
                    status, payload = val
                return _FakePost(status, payload)
        raise AssertionError(f"unexpected POST {url}")


def _run_mint(monkeypatch, script, *, body=None, session=None,
              prompt_ids=(1, 2, 3, 4), adapter=None):
    fake = _FakeSession(script)
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: fake)
    if adapter is None:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    turn, top_k = asyncio.run(C.call_mint_sample(
        list(prompt_ids), session or _Session(), body or {"max_tokens": 16},
        adapter=adapter, session_id="tk-sid",
    ))
    return turn, top_k, fake


# Script for the 2 setup steps + asample + retrieve_future. Setup runs only on
# the first turn (sampling_session_id cached after).
SETUP = {
    "/api/v1/create_session": (200, {"session_id": "sess-1", "type": "create_session"}),
    "/api/v1/create_sampling_session": (200, {"sampling_session_id": "sess-1:sample:0"}),
    "/api/v1/asample": (200, {"request_id": "rid-1"}),
    "/api/v1/retrieve_future": (200, {
        "sequences": [{"tokens": LIVE_TOKENS, "logprobs": LIVE_LOGPROBS,
                       "routed_experts": None, "stop_reason": "length"}],
        "prompt_logprobs": None, "type": "sample",
    }),
}


def _endpoints(fake):
    """Ordered list of endpoint paths called (stripped of host/api/v1 prefix)."""
    out = []
    for url, _, _ in fake.calls:
        tail = url.split("/api/v1/", 1)[-1]
        if tail not in out or out[-1] != tail:
            out.append(tail)
    return out


def _asample_body(fake):
    return next(b for u, b, _ in fake.calls if u.endswith("/api/v1/asample"))


def test_mint_runs_full_four_step_protocol_on_first_turn(monkeypatch):
    """First turn hits create_session -> create_sampling_session -> asample ->
    retrieve_future in order."""
    saved = _install_env()
    try:
        turn, top_k, fake = _run_mint(monkeypatch, SETUP, prompt_ids=[9707, 11, 1879, 0])
    finally:
        _restore_env(saved)
    assert _endpoints(fake) == ["create_session", "create_sampling_session",
                                 "asample", "retrieve_future"]
    # raw ids on the wire, no text
    assert _asample_body(fake)["prompt"]["chunks"][0]["tokens"] == [9707, 11, 1879, 0]
    assert _asample_body(fake)["prompt"]["chunks"][0]["type"] == "encoded_text"
    assert turn.output_ids == LIVE_TOKENS
    assert turn.output_log_probs == pytest.approx(LIVE_LOGPROBS)
    assert len(turn.output_ids) == len(turn.output_log_probs)
    assert turn.prompt_ids == [9707, 11, 1879, 0]
    assert turn.finish_reason == "length"
    assert top_k is None


def test_mint_caches_sampling_session_across_turns(monkeypatch):
    """Second turn reuses the cached sampling_session_id: the 2 setup endpoints
    are NOT called again; only asample + retrieve_future run."""
    saved = _install_env()
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        _run_mint(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
        turn2, _, fake2 = _run_mint(monkeypatch, SETUP, prompt_ids=[1], adapter=adapter)
    finally:
        _restore_env(saved)
    assert _endpoints(fake2) == ["asample", "retrieve_future"], (
        "cached sampling_session must skip setup on turn 2")
    assert turn2.output_ids == LIVE_TOKENS
    assert adapter._mint_state["seq_id"] == 2


def test_mint_asample_carries_backpressure_header(monkeypatch):
    """Without `x-tinker-sampling-backpressure: 1` the gateway rejects asample;
    the call must send it."""
    saved = _install_env()
    try:
        _, _, fake = _run_mint(monkeypatch, SETUP, prompt_ids=[1])
    finally:
        _restore_env(saved)
    asample_calls = [(u, h) for u, _, h in fake.calls if u.endswith("/api/v1/asample")]
    assert len(asample_calls) == 1
    _, hdr = asample_calls[0]
    assert hdr.get("x-tinker-sampling-backpressure") == "1"
    # tml-key authenticates directly (no JWT exchange)
    assert hdr.get("x-api-key") == "test-key"


def test_mint_model_id_takes_precedence(monkeypatch):
    """MINT_MODEL_ID selects a training step; it goes to create_sampling_session
    (not the asample body — asample carries sampling_session_id, not model_id)."""
    saved = _install_env(MINT_MODEL_ID="sess-21e8b59b_0")
    try:
        _, _, fake = _run_mint(monkeypatch, SETUP, prompt_ids=[1])
    finally:
        _restore_env(saved)
    css_body = next(b for u, b, _ in fake.calls if u.endswith("/create_sampling_session"))
    assert css_body["model_id"] == "sess-21e8b59b_0"
    assert "base_model" not in css_body, "model_id and base_model are mutually exclusive"
    # asample body carries sampling_session_id, NOT model_id/base_model
    assert "model_id" not in _asample_body(fake)
    assert "base_model" not in _asample_body(fake)


def test_mint_requests_logprobs_by_default(monkeypatch):
    """prompt_logprobs defaults on (it also gates the sampled logprobs)."""
    saved = _install_env()
    os.environ.pop("MINT_LOGPROBS", None)
    try:
        _, _, fake = _run_mint(monkeypatch, SETUP, prompt_ids=[1])
    finally:
        _restore_env(saved)
    assert _asample_body(fake)["prompt_logprobs"] is True


def test_mint_logprobs_can_be_disabled(monkeypatch):
    """MINT_LOGPROBS=0 opts out for message-level-only runs."""
    saved = _install_env(MINT_LOGPROBS="0")
    try:
        _, _, fake = _run_mint(monkeypatch, SETUP, prompt_ids=[1])
    finally:
        _restore_env(saved)
    assert _asample_body(fake)["prompt_logprobs"] is False


def test_mint_survives_record_turn(monkeypatch):
    """The pairing must satisfy TrajectoryManager.record_turn's length assert."""
    from anyharness.trajectory import TrajectoryManager

    saved = _install_env()
    try:
        turn, _, _ = _run_mint(monkeypatch, SETUP)
    finally:
        _restore_env(saved)

    mgr = TrajectoryManager()
    mgr.record_turn(
        "tk-sid", turn=turn,
        prompt_messages=[{"role": "user", "content": "hi"}],
        response_message={"role": "assistant", "content": "ok"},
    )


def test_mint_drops_logprobs_on_count_mismatch(monkeypatch):
    """If tokens != logprobs length, drop logprobs rather than misalign."""
    saved = _install_env()
    script = dict(SETUP)
    script["/api/v1/retrieve_future"] = (200, {
        "sequences": [{"tokens": [1, 2, 3], "logprobs": [-0.1, -0.2],
                       "stop_reason": "stop"}], "type": "sample"})
    try:
        turn, _, _ = _run_mint(monkeypatch, script, prompt_ids=[1])
    finally:
        _restore_env(saved)
    assert turn.output_ids == [1, 2, 3]
    assert turn.output_log_probs == []


def test_mint_asample_error_raises(monkeypatch):
    saved = _install_env()
    script = dict(SETUP)
    script["/api/v1/asample"] = (400, {"detail": "bad LoRA"})
    try:
        with pytest.raises(RuntimeError, match="mint asample 400"):
            _run_mint(monkeypatch, script, prompt_ids=[1])
    finally:
        _restore_env(saved)


def test_mint_context_cap_short_circuits(monkeypatch):
    """A prompt past max_context_tokens returns length without calling upstream."""
    class _Capped(_Session):
        max_context_tokens = 4

    saved = _install_env()
    fake = _FakeSession({})
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: fake)
    try:
        adapter = MetaAdapter(tokenizer=None, sglang_url=None)
        turn, top_k = asyncio.run(C.call_mint_sample(
            [1, 2, 3, 4, 5], _Capped(), {"max_tokens": 16}, adapter=adapter, session_id="tk-sid",
        ))
    finally:
        _restore_env(saved)
    assert turn.finish_reason == "length"
    assert turn.output_ids == []
    assert fake.calls == [], "must not hit the network when the prompt overflows"


def test_mint_polls_through_408_try_again(monkeypatch):
    """Mint signals pending with 408 {type:try_again, retry_after_s:N}, NOT 200
    with empty sequences. retrieve_future must treat 408 as 'not ready' and
    retry, honoring retry_after_s, until the ready payload arrives."""
    saved = _install_env()
    # callable script: first retrieve_future -> 408 try_again, second -> ready
    rf_states = [
        (408, {"type": "try_again", "request_id": "rid-poll", "retry_after_s": 1, "status": "pending"}),
        (200, {"sequences": [{"tokens": [7, 8], "logprobs": [-0.7, -0.8],
                              "stop_reason": "stop"}], "type": "sample"}),
    ]
    script = dict(SETUP)
    script["/api/v1/retrieve_future"] = rf_states
    try:
        turn, _, fake = _run_mint(monkeypatch, script, prompt_ids=[1])
    finally:
        _restore_env(saved)
    assert turn.output_ids == [7, 8]
    assert turn.output_log_probs == pytest.approx([-0.7, -0.8])
    # retrieve_future called twice (first 408, then ready)
    rf_calls = [c for c in fake.calls if c[0].endswith("/api/v1/retrieve_future")]
    assert len(rf_calls) == 2


def test_mint_sampling_params_translated(monkeypatch):
    """Mint takes max_tokens, not sglang's max_new_tokens + detokenize knobs."""
    saved = _install_env()
    try:
        _, _, fake = _run_mint(monkeypatch, SETUP,
                               body={"max_tokens": 32, "temperature": 0.7, "top_p": 0.9})
    finally:
        _restore_env(saved)
    sp = _asample_body(fake)["sampling_params"]
    assert sp["max_tokens"] == 32
    assert sp["temperature"] == 0.7
    assert sp["top_p"] == 0.9
    for dead in ("max_new_tokens", "skip_special_tokens", "spaces_between_special_tokens", "no_stop_trim"):
        assert dead not in sp, f"{dead} is sglang-only and meaningless to mint"


def test_cli_mint_mode_requires_model_path_and_url():
    """mint renders locally, so MODEL_PATH and MINT_BASE_URL are both required."""
    from anyharness.cli import Config

    saved = {k: os.environ.get(k) for k in MINT_ENV}
    os.environ.update(UPSTREAM_MODE="mint-slash-asample", PROMPT="do a thing",
                      MINT_BASE_URL="http://mint.invalid:28000",
                      MINT_BASE_MODEL="Qwen/Qwen3.6-35B-A3B")
    os.environ.pop("MODEL_PATH", None)
    try:
        with pytest.raises(ValueError, match="MODEL_PATH"):
            Config().validate()
        os.environ["MODEL_PATH"] = "/fake/model"
        Config().validate()  # now OK
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    print("module imports clean; run with: pytest", __file__)
