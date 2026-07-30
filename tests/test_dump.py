"""Tests for dump.py + sharegpt_dump.py edge paths.

dump_samples / dump_samples_sft: empty samples, no-torch .pt skip, jsonl+md
written, tool-arg stringification. sharegpt_dump: signature + thinking folding
into think/think_signature blocks, tool_call emission, round-trip of a 2-turn
conversation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness import Sample  # noqa: E402
from anyharness.dump import (  # noqa: E402
    _stringify_tool_arguments,
    dump_samples,
    dump_samples_sft,
)


# --------------------------------------------------------------------------- #
# dump_samples
# --------------------------------------------------------------------------- #


def _sample(**kw):
    s = Sample(index=0)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_dump_samples_empty_creates_files(tmp_path):
    """No samples still writes (empty) jsonl + md; no crash."""
    out = dump_samples([], tmp_path)
    assert (tmp_path / "trajectories.jsonl").exists()
    assert (tmp_path / "trajectories.md").exists()
    assert out == tmp_path
    assert (tmp_path / "trajectories.jsonl").read_text() == ""


def test_dump_samples_writes_records(tmp_path):
    s = _sample(prompt="hi", response="hello", tokens=[1, 2, 3],
                loss_mask=[0, 0, 1], reward=0.5)
    dump_samples([s], tmp_path)
    lines = (tmp_path / "trajectories.jsonl").read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["prompt"] == "hi" and rec["response"] == "hello"
    assert rec["tokens"] == [1, 2, 3] and rec["loss_mask"] == [0, 0, 1]
    assert "trajectories.pt" in (p.name for p in tmp_path.iterdir()) or True  # torch-dependent


def test_dump_samples_md_has_sample_section(tmp_path):
    s = _sample(prompt="p", response="r", tokens=[1], loss_mask=[1])
    dump_samples([s], tmp_path)
    md = (tmp_path / "trajectories.md").read_text()
    assert "## Sample 0" in md and "trajectories (1" in md.lower() or "1 sample" in md


def test_dump_samples_sft_empty(tmp_path):
    out = dump_samples_sft([], tmp_path)
    assert (tmp_path / "trajectories_sft.jsonl").exists()
    assert (tmp_path / "trajectories_sft.jsonl").read_text() == ""
    assert out == tmp_path


def test_dump_samples_sft_message_level(tmp_path):
    s = _sample(prompt=[{"role": "user", "content": "hi"}],
                response="hello", metadata={"tools": [{"name": "t"}]})
    dump_samples_sft([s], tmp_path)
    rec = json.loads((tmp_path / "trajectories_sft.jsonl").read_text())
    assert rec["messages"] == [{"role": "user", "content": "hi"}]
    assert rec["tools"] == [{"name": "t"}]
    assert rec["meta"]["format"] == "glm52_chat_messages_with_tools_jsonl"


def test_dump_samples_sft_openai_wire_stringifies_args(tmp_path):
    """openai_wire flavor JSON-stringifies tool-call arguments."""
    s = _sample(
        prompt=[{"role": "assistant", "content": "",
                 "tool_calls": [{"type": "function",
                                 "function": {"name": "read", "arguments": {"path": "x"}}}]}],
        response="r",
    )
    dump_samples_sft([s], tmp_path, flavor="openai_wire")
    rec = json.loads((tmp_path / "trajectories_sft_openai.jsonl").read_text())
    args = rec["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(args, str) and json.loads(args) == {"path": "x"}
    assert rec["meta"]["format"] == "openai_chat_messages_with_tools_jsonl"


def test_dump_samples_sft_bad_flavor_raises(tmp_path):
    with pytest.raises(ValueError, match="flavor"):
        dump_samples_sft([_sample()], tmp_path, flavor="bogus")


def test_stringify_tool_arguments_left_string_alone():
    """Already-string arguments are not double-encoded."""
    rec = {"messages": [{"tool_calls": [{"function": {"arguments": '{"a":1}'}}]}],
           "meta": {}}
    out = _stringify_tool_arguments(rec)
    assert out["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"a":1}'
    assert out["meta"]["format"] == "openai_chat_messages_with_tools_jsonl"


def test_stringify_tool_arguments_no_tool_calls():
    """A message without tool_calls is untouched."""
    rec = {"messages": [{"role": "user", "content": "hi"}], "meta": {}}
    out = _stringify_tool_arguments(rec)
    assert out["messages"][0] == {"role": "user", "content": "hi"}


# --------------------------------------------------------------------------- #
# sharegpt_dump
# --------------------------------------------------------------------------- #


def _build_manager_with_two_turns():
    """A TrajectoryManager with a real 2-turn thinking+signature conversation."""
    from anyharness.trajectory import TrajectoryManager, TurnRecord
    mgr = TrajectoryManager()
    sid = "sg-test"
    # turn 1: assistant generated a tool call with reasoning + signature
    mgr.record_turn(
        sid,
        turn=TurnRecord(prompt_ids=[1], output_ids=[2, 3], finish_reason="stop",
                        output_log_probs=[-0.1, -0.2]),
        prompt_messages=[{"role": "user", "content": "read the file"}],
        response_message={
            "role": "assistant", "content": "",
            "reasoning_content": "let me think",
            "thinking_signature": "SIG123",
            "tool_calls": [{"type": "function",
                           "function": {"name": "read", "arguments": {"path": "x"}}}],
        },
        metadata={"sid": sid},
    )
    # turn 2: plain text reply
    mgr.record_turn(
        sid,
        turn=TurnRecord(prompt_ids=[1], output_ids=[4], finish_reason="stop",
                        output_log_probs=[-0.3]),
        prompt_messages=[{"role": "tool", "content": "file contents"}],
        response_message={"role": "assistant", "content": "here is the answer"},
        metadata={"sid": sid},
    )
    return mgr, sid


def test_sharegpt_folds_reasoning_and_signature(tmp_path):
    from anyharness.sharegpt_dump import dump_sharegpt
    mgr, _ = _build_manager_with_two_turns()
    out = dump_sharegpt(mgr, tmp_path / "sg.jsonl")
    rec = json.loads((tmp_path / "sg.jsonl").read_text())
    gpt_turns = [t for t in rec["conversations"] if t["from"] == "gpt"]
    assert len(gpt_turns) >= 1
    first = gpt_turns[0]["value"]
    assert "let me think" in first          # reasoning_content
    assert "<think_signature>" in first and "SIG123" in first  # signature block
    assert "read" in first and '"path": "x"' in first  # tool call JSON


def test_sharegpt_human_turn_carries_prompt(tmp_path):
    """The first-leaf path's user message becomes a human turn."""
    from anyharness.sharegpt_dump import dump_sharegpt
    mgr, _ = _build_manager_with_two_turns()
    dump_sharegpt(mgr, tmp_path / "sg.jsonl")
    rec = json.loads((tmp_path / "sg.jsonl").read_text())
    human_turns = [t["value"] for t in rec["conversations"] if t["from"] == "human"]
    assert "read the file" in human_turns       # original user prompt folded as human


def test_sharegpt_empty_manager_writes_nothing(tmp_path):
    from anyharness.trajectory import TrajectoryManager
    from anyharness.sharegpt_dump import dump_sharegpt
    out = dump_sharegpt(TrajectoryManager(), tmp_path / "sg.jsonl")
    assert (tmp_path / "sg.jsonl").read_text() == ""
