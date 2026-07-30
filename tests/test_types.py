"""Tests for types.Sample: fields, defaults, to_dict/from_dict round-trip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness import Sample  # noqa: E402


def test_sample_defaults():
    s = Sample(index=0)
    assert s.index == 0
    assert s.prompt == ""
    assert s.tokens == []
    assert s.response == ""
    assert s.response_length == 0
    assert s.reward is None
    assert s.loss_mask is None
    assert s.rollout_log_probs is None
    assert s.output_top_logprobs is None
    assert s.teacher_log_probs is None
    assert s.status == Sample.Status.PENDING
    assert s.metadata == {}


def test_sample_status_enum():
    assert Sample.Status.PENDING.value == "pending"
    assert Sample.Status.COMPLETED.value == "completed"
    assert {s.value for s in Sample.Status} == {"pending", "completed", "truncated", "aborted", "failed"}


def test_sample_to_dict_serializes_status():
    s = Sample(index=2, status=Sample.Status.COMPLETED, reward=1.0)
    d = s.to_dict()
    assert d["status"] == "completed"  # value, not enum
    assert d["index"] == 2
    assert d["reward"] == 1.0


def test_sample_from_dict_round_trips():
    s = Sample(index=1, prompt="hi", response="hello", tokens=[1, 2],
               loss_mask=[0, 1], reward=0.5, status=Sample.Status.COMPLETED,
               metadata={"sid": "s1"})
    d = s.to_dict()
    s2 = Sample.from_dict(d)
    assert s2.index == 1 and s2.prompt == "hi" and s2.response == "hello"
    assert s2.tokens == [1, 2] and s2.loss_mask == [0, 1]
    assert s2.reward == 0.5 and s2.status == Sample.Status.COMPLETED
    assert s2.metadata["sid"] == "s1"


def test_sample_from_dict_preserves_unknown_keys():
    """Extra keys in the dict are set as attributes (forward-compat)."""
    s = Sample.from_dict({"index": 0, "status": "pending", "future_field": 42})
    assert s.future_field == 42


def test_sample_effective_response_length():
    """Uses loss_mask sum when set, else response_length."""
    assert Sample(loss_mask=[0, 1, 1]).effective_response_length == 2
    assert Sample(response_length=5).effective_response_length == 5
    assert Sample(loss_mask=None, response_length=3).effective_response_length == 3


def test_sample_get_reward_value():
    s = Sample(reward={"task": 0.7, "format": 0.3})
    args = type("A", (), {"reward_key": "task"})()
    assert s.get_reward_value(args) == 0.7
    args_none = type("A", (), {"reward_key": None})()
    assert s.get_reward_value(args_none) == {"task": 0.7, "format": 0.3}
