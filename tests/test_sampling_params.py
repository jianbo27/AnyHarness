"""Tests for SamplingParams: parse + per-upstream to_* shapes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.adapters.common import Session, SamplingParams  # noqa: E402


def test_from_body_temperature_max_tokens_stop():
    sp = SamplingParams.from_body(
        {"temperature": 0.7, "max_tokens": 32, "stop_sequences": ["END"]},
        Session(), max_token_keys=("max_tokens",), stop_keys=("stop_sequences",),
    )
    assert sp.temperature == 0.7
    assert sp.max_tokens == 32
    assert sp.stop == ["END"]


def test_from_body_top_p_top_k():
    sp = SamplingParams.from_body(
        {"top_p": 0.9, "top_k": 40}, Session(),
        max_token_keys=("max_tokens",), stop_keys=("stop_sequences",),
    )
    assert sp.top_p == 0.9 and sp.top_k == 40


def test_defaults_when_body_empty():
    sp = SamplingParams.from_body({}, Session(),
        max_token_keys=("max_tokens",), stop_keys=("stop_sequences",))
    assert sp.max_tokens == 4096
    assert sp.temperature is None and sp.stop is None


def test_session_defaults_underwrite():
    s = Session(sampling_defaults={"temperature": 0.5, "max_new_tokens": 100, "top_p": 0.8})
    sp = SamplingParams.from_body({}, s, max_token_keys=("max_tokens",), stop_keys=("stop",))
    assert sp.temperature == 0.5 and sp.max_tokens == 100 and sp.top_p == 0.8


def test_body_overrides_session_defaults():
    s = Session(sampling_defaults={"temperature": 0.5})
    sp = SamplingParams.from_body({"temperature": 0.1}, s,
        max_token_keys=("max_tokens",), stop_keys=("stop_sequences",))
    assert sp.temperature == 0.1  # body wins


def test_max_token_keys_priority():
    # anthropic body uses max_tokens; the adapter's max_token_keys picks it up
    sp = SamplingParams.from_body({"max_tokens": 8}, Session(),
        max_token_keys=("max_tokens",), stop_keys=("stop_sequences",))
    assert sp.max_tokens == 8


def test_to_sglang_shape():
    sp = SamplingParams(temperature=0.7, max_tokens=16, top_p=0.9, stop=["X"])
    s = sp.to_sglang()
    assert s["max_new_tokens"] == 16  # renamed
    assert s["skip_special_tokens"] is False
    assert s["no_stop_trim"] is True
    assert s["temperature"] == 0.7 and s["top_p"] == 0.9 and s["stop"] == ["X"]
    assert "max_tokens" not in s  # sglang uses max_new_tokens


def test_to_completions_shape():
    sp = SamplingParams(max_tokens=8, temperature=0.3, top_k=5)
    c = sp.to_completions()
    assert c["max_tokens"] == 8
    assert c["temperature"] == 0.3 and c["top_k"] == 5
    assert "skip_special_tokens" not in c  # no detokenize knobs


def test_to_tinker_shape():
    sp = SamplingParams(max_tokens=8, temperature=0.3)
    t = sp.to_tinker()
    assert t["max_tokens"] == 8 and t["temperature"] == 0.3
    for dead in ("max_new_tokens", "skip_special_tokens", "no_stop_trim"):
        assert dead not in t


def test_omits_none_fields():
    sp = SamplingParams(max_tokens=4)  # everything else None
    c = sp.to_completions()
    assert c == {"max_tokens": 4}
