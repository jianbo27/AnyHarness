"""Tests for the streaming tree-storage: TreeSink + TrajectoryManager.replay.

Exercises the event-sourcing recovery log: a manager with a TreeSink appends
NDJSON events per turn; replay() rebuilds the tree byte-identical to the
in-memory one (verified via get_trajectory parity); a truncated tail line
(the crash case) replays to the last complete turn; merge_rewrite round-trips;
and a no-sink manager is unchanged.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness import Sample, TrajectoryManager, TurnRecord  # noqa: E402
from anyharness.stream_sink import TreeSink  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _turn(prompt_ids, output_ids, *, finish="stop", logprobs=None):
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=list(output_ids),
        finish_reason=finish,
        output_log_probs=logprobs if logprobs is not None else [-0.5] * len(output_ids),
    )


def _user(text):
    return {"role": "user", "content": text}


def _asst(text):
    return {"role": "assistant", "content": text}


def _two_turn_run(mgr, sid="s"):
    """A clean 2-turn conversation into ``mgr`` (user/asst/user/asst)."""
    mgr.record_turn(
        sid,
        turn=_turn([1, 2], [10, 11]),
        prompt_messages=[_user("hi")],
        response_message=_asst("hello"),
        metadata={"sid": sid},
    )
    mgr.record_turn(
        sid,
        turn=_turn([1, 2, 10, 11, 3], [20]),
        prompt_messages=[_user("hi"), _asst("hello"), _user("more")],
        response_message=_asst("yes"),
        metadata={"sid": sid},
    )


def _sample_records(samples):
    """Project the bits that must match across replay (tokens/mask/logprobs)."""
    return [
        (tuple(s.tokens), tuple(s.loss_mask or ()), tuple(s.rollout_log_probs or ()))
        for s in samples
    ]


# --------------------------------------------------------------------------- #
# 1. record -> events -> replay == in-memory (get_trajectory parity)
# --------------------------------------------------------------------------- #

def test_replay_rebuilds_byte_identical_tree(tmp_path):
    sink = TreeSink(tmp_path)
    live = TrajectoryManager(sink=sink)
    _two_turn_run(live, sid="s")
    base = Sample(index=0)
    live_samples = live.get_trajectory("s", base_sample=base)

    # replay into a fresh manager (no sink) from the stream file
    replayed = TrajectoryManager()
    n = replayed.replay("s", tmp_path / "s.stream.jsonl")
    assert n > 0
    replay_samples = replayed.get_trajectory("s", base_sample=base)

    assert _sample_records(replay_samples) == _sample_records(live_samples)


def test_stream_file_has_expected_events(tmp_path):
    sink = TreeSink(tmp_path)
    mgr = TrajectoryManager(sink=sink)
    _two_turn_run(mgr, sid="s")
    lines = (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").strip().splitlines()
    types = [__import__("json").loads(l)["type"] for l in lines]
    # session, mount(user), turn, mount(user-more), turn
    assert types == ["session", "mount", "turn", "mount", "turn"]


# --------------------------------------------------------------------------- #
# 2. crash = truncate last line -> replay to last complete turn
# --------------------------------------------------------------------------- #

def test_replay_skips_corrupt_tail_line(tmp_path):
    sink = TreeSink(tmp_path)
    live = TrajectoryManager(sink=sink)
    # 2 turns, then a 3rd
    _two_turn_run(live, sid="s")
    live.record_turn(
        "s",
        turn=_turn([1, 2, 10, 11, 3, 20, 4], [30]),
        prompt_messages=[_user("hi"), _asst("hello"), _user("more"), _asst("yes"), _user("again")],
        response_message=_asst("final"),
        metadata={"sid": "s"},
    )
    base = Sample(index=0)
    full = live.get_trajectory("s", base_sample=base)

    # corrupt the last line (simulate a crash mid-write)
    p = tmp_path / "s.stream.jsonl"
    text = p.read_text(encoding="utf-8")
    last_nl = text.rstrip().rfind("\n")
    p.write_text(text[: last_nl + 1] + '{"type":"turn","path":[0,0,0,0,0,0],"role":"assist', encoding="utf-8")

    replayed = TrajectoryManager()
    replayed.replay("s", p)
    partial = replayed.get_trajectory("s", base_sample=base)

    # the 3rd turn's events are on the (now-corrupt) tail line -> dropped ->
    # replay matches the first 2 turns' output (the run up to the 2-turn case)
    two_turn = TrajectoryManager()
    _two_turn_run(two_turn, sid="s")
    two_turn_samples = two_turn.get_trajectory("s", base_sample=base)
    assert _sample_records(partial) == _sample_records(two_turn_samples)
    assert _sample_records(partial) != _sample_records(full)  # 3rd turn was dropped


# --------------------------------------------------------------------------- #
# 3. merge_rewrite round-trips
# --------------------------------------------------------------------------- #

def test_merge_rewrite_round_trips(tmp_path):
    """A turn that re-renders a prior short assistant (triggering
    _try_merge_assistant_rewrite) round-trips through the stream: the demoted
    node has turn=None + metadata['merged_rewrite'] + the new message, and the
    dead-end branch is absent from get_trajectory."""
    sink = TreeSink(tmp_path)
    live = TrajectoryManager(fork_threshold_tokens=1024, sink=sink)
    sid = "s"
    # turn 1: short assistant response
    live.record_turn(
        sid, turn=_turn([1, 2], [10]),
        prompt_messages=[_user("hi")],
        response_message=_asst("hello"),
        metadata={"sid": sid},
    )
    # turn 2: replay the SAME user + a slightly re-rendered assistant + new user
    # the re-rendered assistant ("hello ") != stored ("hello") -> merge rewrite
    live.record_turn(
        sid, turn=_turn([1, 2, 10, 3], [20]),
        prompt_messages=[_user("hi"), _asst("hello "), _user("more")],
        response_message=_asst("yes"),
        metadata={"sid": sid},
    )

    # the stream should contain a merge_rewrite event
    import json as _json
    lines = (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").strip().splitlines()
    mrs = [_json.loads(l) for l in lines if _json.loads(l)["type"] == "merge_rewrite"]
    assert len(mrs) == 1
    assert mrs[0]["new_message"] == {"role": "assistant", "content": "hello "}
    assert mrs[0]["abandoned_turn_index"] == 1

    # replay and verify the demoted node
    replayed = TrajectoryManager(fork_threshold_tokens=1024)
    replayed.replay(sid, tmp_path / "s.stream.jsonl")
    # walk to the rewritten node: root -> [0]user -> [0]assistant(rewritten)
    root = replayed._trees[sid]
    rewritten = root.children[0].children[0]
    assert rewritten.turn is None
    assert rewritten.turn_index is None
    assert rewritten.metadata["merged_rewrite"]["abandoned_turn_index"] == 1
    assert rewritten.message == {"role": "assistant", "content": "hello "}

    # get_trajectory parity
    base = Sample(index=0)
    assert _sample_records(replayed.get_trajectory(sid, base_sample=base)) == \
           _sample_records(live.get_trajectory(sid, base_sample=base))


# --------------------------------------------------------------------------- #
# 4. no-sink parity (the existing suite is the main gate; this is a direct check)
# --------------------------------------------------------------------------- #

def test_no_sink_manager_behaves_as_before(tmp_path):
    mgr = TrajectoryManager()  # sink=None
    assert mgr.sink is None
    _two_turn_run(mgr, sid="s")
    # no stream file should exist (sink absent)
    assert not (tmp_path / "s.stream.jsonl").exists()
    base = Sample(index=0)
    samples = mgr.get_trajectory("s", base_sample=base)
    assert len(samples) == 1
    # loss_mask: response tokens are 1, prompt tail 0
    assert any(samples[0].loss_mask)


# --------------------------------------------------------------------------- #
# 5. resume: reopen manager + sink same sid -> replay-then-append
# --------------------------------------------------------------------------- #

def test_resume_appends_to_existing_stream(tmp_path):
    sink = TreeSink(tmp_path)
    live = TrajectoryManager(sink=sink)
    _two_turn_run(live, sid="s")  # 2 turns
    live.drop_session("s")
    sink.close("s")

    # simulate resume: a fresh manager+sink on the same dir, same sid
    sink2 = TreeSink(tmp_path)
    resumed = TrajectoryManager(sink=sink2)
    # replay the existing stream file into the manager (what open_session does)
    resumed.replay("s", tmp_path / "s.stream.jsonl")
    # now record a 3rd turn — it appends to the same file
    resumed.record_turn(
        "s", turn=_turn([1, 2, 10, 11, 3, 20, 4], [30]),
        prompt_messages=[_user("hi"), _asst("hello"), _user("more"), _asst("yes"), _user("again")],
        response_message=_asst("final"),
        metadata={"sid": "s"},
    )
    sink2.close("s")

    base = Sample(index=0)
    resumed_samples = resumed.get_trajectory("s", base_sample=base)

    # a from-scratch 3-turn run (in-memory) should match
    scratch = TrajectoryManager()
    _two_turn_run(scratch, sid="s")
    scratch.record_turn(
        "s", turn=_turn([1, 2, 10, 11, 3, 20, 4], [30]),
        prompt_messages=[_user("hi"), _asst("hello"), _user("more"), _asst("yes"), _user("again")],
        response_message=_asst("final"),
        metadata={"sid": "s"},
    )
    scratch_samples = scratch.get_trajectory("s", base_sample=base)
    assert _sample_records(resumed_samples) == _sample_records(scratch_samples)

    # the resumed 3rd-turn events landed in the same file (it was appended, not
    # overwritten): the file now has 2-turn events + the 3rd-turn events
    lines = (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").strip().splitlines()
    types = [__import__("json").loads(l)["type"] for l in lines]
    assert types.count("turn") == 3  # 3 turns recorded total
    assert types[0] == "session"  # session header preserved (not re-emitted)
