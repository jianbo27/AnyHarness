"""Tests for the unified UpstreamConfig model + SamplingParams convergence.

Locks: env→config parsing (per-mode subclass correct fields); the two clear
logprobs concepts (capture_output_topk vs capture_prompt_topk) independent +
capture_logprobs derived; SamplingParams to_chat/to_responses forward seed
(was dropped) + to_tinker dropped (== to_mint).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.upstream_config import (  # noqa: E402
    upstream_config_for, UpstreamConfig, SglangConfig, CompletionsConfig,
    ChatConfig, ResponsesConfig, MessagesConfig, MintConfig, TinkerConfig,
)
from anyharness.adapters.upstream.samplingupstream.core import SamplingParams  # noqa: E402


@pytest.fixture
def clean_env():
    saved = {k: os.environ.get(k) for k in (
        "ANYHARNES_UPSTREAM_URL", "ANYHARNES_UPSTREAM_API_KEY", "ANYHARNES_UPSTREAM_MODEL",
        "ANYHARNES_UPSTREAM_MODEL_ID", "ANYHARNES_UPSTREAM_BASE_MODEL",
        "ANYHARNES_LOGPROBS_OUTPUT_TOPK", "ANYHARNES_LOGPROBS_PROMPT_TOPK",
        "ANYHARNES_UPSTREAM_TIMEOUT", "ANYHARNES_CHAT_ARGS_AS_DICT",
    )}
    for k in saved:
        os.environ.pop(k, None)
    yield
    for k, v in saved.items():
        if v is None: os.environ.pop(k, None)
        else: os.environ[k] = v


# --------------------------------------------------------------------------- #
# env → config parsing
# --------------------------------------------------------------------------- #

def test_base_fields_unified(clean_env):
    os.environ.update(ANYHARNES_UPSTREAM_URL="http://x", ANYHARNES_UPSTREAM_API_KEY="k",
                      ANYHARNES_UPSTREAM_MODEL="m", ANYHARNES_UPSTREAM_TIMEOUT="120")
    c = upstream_config_for("sglang-slash-generate")
    assert isinstance(c, SglangConfig)
    assert c.base_url == "http://x" and c.api_key == "k" and c.model == "m"
    assert c.retrieve_timeout == 120.0


def test_mint_tinker_have_model_id_base_model(clean_env):
    os.environ.update(ANYHARNES_UPSTREAM_URL="http://x",
                      ANYHARNES_UPSTREAM_MODEL_ID="sess-1", ANYHARNES_UPSTREAM_BASE_MODEL="qwen")
    m = upstream_config_for("mint-slash-asample")
    assert isinstance(m, MintConfig) and m.model_id == "sess-1" and m.base_model == "qwen"
    t = upstream_config_for("tinker-slash-asample")
    assert isinstance(t, TinkerConfig) and t.model_id == "sess-1" and t.base_model == "qwen"


def test_chat_args_as_dict(clean_env):
    os.environ["ANYHARNES_CHAT_ARGS_AS_DICT"] = "1"
    c = upstream_config_for("chat")
    assert isinstance(c, ChatConfig) and c.args_as_dict is True
    os.environ.pop("ANYHARNES_CHAT_ARGS_AS_DICT")
    assert upstream_config_for("chat").args_as_dict is False


def test_messages_config_is_messagesconfig(clean_env):
    os.environ["ANYHARNES_UPSTREAM_URL"] = "http://msg"
    c = upstream_config_for("messages")
    assert isinstance(c, MessagesConfig) and c.base_url == "http://msg"


def test_bad_mode_raises():
    with pytest.raises(ValueError, match="unknown UPSTREAM_MODE"):
        upstream_config_for("bogus")


# --------------------------------------------------------------------------- #
# logprobs — two clear concepts
# --------------------------------------------------------------------------- #

def test_logprobs_two_concepts_independent(clean_env):
    os.environ["ANYHARNES_LOGPROBS_OUTPUT_TOPK"] = "5"
    c = upstream_config_for("sglang-slash-generate")
    assert c.capture_output_topk == 5 and c.capture_prompt_topk == 0
    assert c.capture_logprobs is True
    os.environ["ANYHARNES_LOGPROBS_PROMPT_TOPK"] = "3"
    c2 = upstream_config_for("mint-slash-asample")
    assert c2.capture_prompt_topk == 3 and c2.capture_output_topk == 5
    assert c2.capture_logprobs is True


def test_logprobs_off_by_default(clean_env):
    c = upstream_config_for("sglang-slash-generate")
    assert c.capture_output_topk == 0 and c.capture_prompt_topk == 0
    assert c.capture_logprobs is False


def test_capture_logprobs_either_topk(clean_env):
    """capture_logprobs is True if EITHER topk is set (gates the chosen-token
    prompt_logprobs on mint/tinker)."""
    os.environ["ANYHARNES_LOGPROBS_PROMPT_TOPK"] = "2"
    assert upstream_config_for("mint-slash-asample").capture_logprobs is True
    os.environ.pop("ANYHARNES_LOGPROBS_PROMPT_TOPK")
    os.environ["ANYHARNES_LOGPROBS_OUTPUT_TOPK"] = "2"
    assert upstream_config_for("mint-slash-asample").capture_logprobs is True


# --------------------------------------------------------------------------- #
# SamplingParams convergence
# --------------------------------------------------------------------------- #

def _sp(**kw):
    base = dict(max_tokens=64)
    base.update(kw)
    return SamplingParams(**base)


def test_to_chat_forwards_seed():
    """to_chat forwards seed (was silently dropped before — hand-forward stopped at stop)."""
    sp = _sp(temperature=0.7, top_p=0.9, top_k=5, stop=["x"], seed=42)
    out = sp.to_chat()
    assert out["max_tokens"] == 64
    assert out["temperature"] == 0.7 and out["top_p"] == 0.9 and out["top_k"] == 5
    assert out["stop"] == ["x"]
    assert out["seed"] == 42, "seed must be forwarded (was dropped before)"


def test_to_responses_renames_max_tokens_and_forwards_seed():
    sp = _sp(temperature=0.5, seed=7)
    out = sp.to_responses()
    assert "max_tokens" not in out, "max_tokens must be renamed to max_output_tokens"
    assert out["max_output_tokens"] == 64
    assert out["temperature"] == 0.5 and out["seed"] == 7


def test_to_mint_equals_to_completions():
    """to_mint and to_completions emit the same payload (both delegate to _to_openai_like)."""
    sp = _sp(temperature=0.3, top_p=0.8, seed=9)
    assert sp.to_mint() == sp.to_completions()


def test_no_to_tinker_method():
    """to_tinker was dropped (was `return self.to_mint()`); tinker now calls to_mint."""
    assert not hasattr(SamplingParams, "to_tinker")


def test_to_sglang_has_detokenize_knobs():
    sp = _sp()
    out = sp.to_sglang()
    assert out["skip_special_tokens"] is False
    assert out["no_stop_trim"] is True
    assert out["max_new_tokens"] == 64, "max_tokens renamed to max_new_tokens for sglang"
