"""Tests for cli.py Config.validate + load_tokenizer (no claude binary needed).

Per-mode env requirements + tokenizer-load selection, the way test_mint_upstream
already tests the mint branch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ALL_MODE_ENV = (
    "UPSTREAM_MODE", "MODEL_PATH", "ANYHARNES_UPSTREAM_URL",
    "ANYHARNES_UPSTREAM_API_KEY", "ANYHARNES_UPSTREAM_MODEL",
    "ANYHARNES_UPSTREAM_BASE_MODEL", "ANYHARNES_UPSTREAM_MODEL_ID",
    "ANYHARNES_LOGPROBS_OUTPUT_TOPK", "ANYHARNES_LOGPROBS_PROMPT_TOPK",
    "ANYHARNES_CHAT_ARGS_AS_DICT", "ANYHARNES_UPSTREAM_TIMEOUT",
    "PROMPT",
)


def _saved_env():
    return {k: os.environ.get(k) for k in ALL_MODE_ENV}


def _restore(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _set_mode(mode, **extra):
    os.environ.update(UPSTREAM_MODE=mode, PROMPT="do a thing", **extra)


# --------------------------------------------------------------------------- #
# Config.validate per mode
# --------------------------------------------------------------------------- #


def test_invalid_mode_rejected():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("bogus")
    try:
        with pytest.raises(ValueError, match="UPSTREAM_MODE"):
            Config()
    finally:
        _restore(saved)


def test_sglang_requires_model_path_and_url():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("sglang-slash-generate")
    os.environ.pop("MODEL_PATH", None); os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    try:
        with pytest.raises(ValueError, match="MODEL_PATH"):
            Config().validate()
        os.environ["MODEL_PATH"] = "/fake/m"
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x:30000"
        Config().validate()  # now OK
    finally:
        _restore(saved)


def test_messages_requires_upstream_url():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("messages")
    os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    try:
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://upstream"
        Config().validate()
    finally:
        _restore(saved)


def test_chat_requires_base_url():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("chat")
    os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    try:
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x/v1"
        Config().validate()
    finally:
        _restore(saved)


def test_chat_requires_base_url():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("chat")
    os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    try:
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x/v1"
        Config().validate()
    finally:
        _restore(saved)


def test_responses_requires_base_url_and_rejects_logprobs():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("responses")
    os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    try:
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x/v1"
        Config().validate()
        os.environ["ANYHARNES_LOGPROBS_OUTPUT_TOPK"] = "1"
        with pytest.raises(ValueError, match="responses mode cannot capture logprobs"):
            Config().validate()
    finally:
        _restore(saved)


def test_mint_requires_model_path_and_url_and_model():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("mint-slash-asample")
    os.environ.pop("MODEL_PATH", None); os.environ.pop("ANYHARNES_UPSTREAM_URL", None)
    os.environ.pop("ANYHARNES_UPSTREAM_BASE_MODEL", None); os.environ.pop("ANYHARNES_UPSTREAM_MODEL_ID", None)
    try:
        with pytest.raises(ValueError, match="MODEL_PATH"):
            Config().validate()
        os.environ["MODEL_PATH"] = "/m"
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x"
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_MODEL_ID"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_BASE_MODEL"] = "Qwen/X"
        Config().validate()
    finally:
        _restore(saved)


def test_completions_requires_base_url_and_accepts_no_model():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("vllm-slash-completions")
    os.environ.pop("ANYHARNES_UPSTREAM_URL", None); os.environ.pop("MODEL_PATH", None)
    try:
        with pytest.raises(ValueError, match="ANYHARNES_UPSTREAM_URL"):
            Config().validate()
        os.environ["ANYHARNES_UPSTREAM_URL"] = "http://x:30001"
        Config().validate()  # no MODEL_PATH needed
    finally:
        _restore(saved)


def test_prompt_required():
    from anyharness.cli import Config
    saved = _saved_env()
    _set_mode("sglang-slash-generate", MODEL_PATH="/m", ANYHARNES_UPSTREAM_URL="http://x")
    os.environ.pop("PROMPT", None)
    try:
        with pytest.raises(ValueError, match="PROMPT"):
            Config().validate()
    finally:
        _restore(saved)


# --------------------------------------------------------------------------- #
# load_tokenizer per mode
# --------------------------------------------------------------------------- #


def test_load_tokenizer_returns_none_for_messages():
    from anyharness.cli import Config, load_tokenizer
    saved = _saved_env()
    _set_mode("messages", ANYHARNES_UPSTREAM_URL="http://x")
    try:
        assert load_tokenizer(Config()) is None
    finally:
        _restore(saved)


def test_load_tokenizer_optional_for_chat_without_model_path():
    from anyharness.cli import Config, load_tokenizer
    saved = _saved_env()
    _set_mode("chat", ANYHARNES_UPSTREAM_URL="http://x/v1")
    os.environ.pop("MODEL_PATH", None)
    try:
        assert load_tokenizer(Config()) is None
    finally:
        _restore(saved)


def test_load_tokenizer_optional_for_completions_without_model_path():
    from anyharness.cli import Config, load_tokenizer
    saved = _saved_env()
    _set_mode("vllm-slash-completions", ANYHARNES_UPSTREAM_URL="http://x")
    os.environ.pop("MODEL_PATH", None)
    try:
        assert load_tokenizer(Config()) is None
    finally:
        _restore(saved)


def test_load_tokenizer_loads_for_sglang(monkeypatch):
    # importorskip BEFORE _set_mode: without transformers this skips without ever
    # touching os.environ, so a missing dep cannot leak SLIME_*_URL into later
    # tests (which previously caused e2e's "host x:80" connection errors).
    pytest.importorskip("transformers")
    from anyharness.cli import Config, load_tokenizer
    saved = _saved_env()
    _set_mode("sglang-slash-generate", MODEL_PATH="/fake/m", ANYHARNES_UPSTREAM_URL="http://x")
    loaded = []
    import anyharness.cli as cli
    fake_tok = object()

    class _FakeAuto:
        @staticmethod
        def from_pretrained(path, trust_remote_code=True):
            loaded.append(path)
            return fake_tok
    monkeypatch.setattr(cli, "AutoTokenizer", None, raising=False)
    # the import is local inside load_tokenizer; patch transformers.AutoTokenizer
    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAuto)
    try:
        tok = load_tokenizer(Config())
        assert tok is fake_tok
        assert loaded == ["/fake/m"]
    finally:
        _restore(saved)


def test_load_tokenizer_loads_for_mint(monkeypatch):
    # importorskip BEFORE _set_mode: see test_load_tokenizer_loads_for_sglang.
    pytest.importorskip("transformers")
    from anyharness.cli import Config, load_tokenizer
    saved = _saved_env()
    _set_mode("mint-slash-asample", MODEL_PATH="/fake/t", ANYHARNES_UPSTREAM_URL="http://x",
              ANYHARNES_UPSTREAM_BASE_MODEL="Q/X")
    import transformers
    fake_tok = object()
    class _FakeAuto:
        @staticmethod
        def from_pretrained(path, trust_remote_code=True):
            return fake_tok
    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAuto)
    try:
        assert load_tokenizer(Config()) is fake_tok
    finally:
        _restore(saved)
