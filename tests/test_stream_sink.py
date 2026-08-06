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


# --------------------------------------------------------------------------- #
# 6. tools dedup: the tool schema is written once, turns carry tools_ref
# --------------------------------------------------------------------------- #

_TOOLS = [{"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}}]


def _two_turn_run_with_tools(mgr, sid="s"):
    """Like _two_turn_run but each turn's metadata carries the tools schema."""
    mgr.record_turn(
        sid, turn=_turn([1, 2], [10, 11]),
        prompt_messages=[_user("hi")], response_message=_asst("hello"),
        metadata={"sid": sid, "tools": _TOOLS},
    )
    mgr.record_turn(
        sid, turn=_turn([1, 2, 10, 11, 3], [20]),
        prompt_messages=[_user("hi"), _asst("hello"), _user("more")],
        response_message=_asst("yes"),
        metadata={"sid": sid, "tools": _TOOLS},
    )


def test_tools_schema_deduped_to_one_event(tmp_path):
    """The tool schema is identical every turn, so it's written once as a
    ``tools`` event; each turn carries only ``tools_ref`` (not the full schema)."""
    sink = TreeSink(tmp_path)
    mgr = TrajectoryManager(sink=sink)
    _two_turn_run_with_tools(mgr, sid="s")
    import json as _json
    lines = (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").strip().splitlines()
    evs = [_json.loads(l) for l in lines]

    # exactly one tools event (emitted lazily from the first on_turn that
    # carries tools, so it sits among that turn's mount/turn events — not
    # necessarily right after the session header).
    tools_evts = [e for e in evs if e["type"] == "tools"]
    assert len(tools_evts) == 1
    assert tools_evts[0]["tools"] == _TOOLS
    assert evs[0]["type"] == "session"  # header first

    # no turn event inlines the full schema; every turn carries the ref
    turns = [e for e in evs if e["type"] == "turn"]
    assert len(turns) == 2
    assert all("tools" not in (e.get("metadata") or {}) for e in turns)
    refs = {e["metadata"]["tools_ref"] for e in turns}
    assert len(refs) == 1  # same ref across both turns
    assert refs.pop() == tools_evts[0]["ref"]


def test_tools_ref_reattached_on_replay(tmp_path):
    """Replay resolves ``tools_ref`` back to the full schema on the rebuilt
    tree's assistant leaves (the dedup is transparent to downstream code)."""
    sink = TreeSink(tmp_path)
    mgr = TrajectoryManager(sink=sink)
    _two_turn_run_with_tools(mgr, sid="s")
    base = Sample(index=0)
    live = mgr.get_trajectory("s", base_sample=base)

    replayed = TrajectoryManager()
    replayed.replay("s", tmp_path / "s.stream.jsonl")
    # inspect the rebuilt tree BEFORE get_trajectory (which consumes the sid)
    root = replayed._trees["s"]

    def leaves(n):
        if not n.children:
            yield n
        for c in n.children:
            yield from leaves(c)

    asst_leaves = [l for l in leaves(root) if l.role == "assistant"]
    assert all(l.metadata.get("tools") == _TOOLS for l in asst_leaves)
    assert all("tools_ref" not in l.metadata for l in asst_leaves)

    replay = replayed.get_trajectory("s", base_sample=base)
    # token-level parity (the dedup path must match the live in-memory path)
    assert _sample_records(replay) == _sample_records(live)

    def leaves(n):
        if not n.children:
            yield n
        for c in n.children:
            yield from leaves(c)

    asst_leaves = [l for l in leaves(root) if l.role == "assistant"]
    assert all(l.metadata.get("tools") == _TOOLS for l in asst_leaves)
    assert all("tools_ref" not in l.metadata for l in asst_leaves)


# --------------------------------------------------------------------------- #
# 7. path encoding: linear -> depth, fork -> path; decode round-trips both
# --------------------------------------------------------------------------- #

def test_path_encoding_linear_collapses_to_depth():
    """A pure linear chain (all sibling idx 0) stores ``depth`` not a list."""
    from anyharness.stream_sink import encode_path, decode_path
    assert encode_path([]) == {}
    assert encode_path([0, 0, 0]) == {"depth": 3}
    assert decode_path({"depth": 3}) == [0, 0, 0]
    assert decode_path({}) == []


def test_path_encoding_fork_is_sparse_rle():
    """A forked path (any sibling idx > 0) is stored sparse (run-length): only
    the non-zero (pos, val) pairs + depth. The common long-chain-with-one-fork
    shape collapses from an N-long list to one pair + one int."""
    from anyharness.stream_sink import encode_path, decode_path
    # short fork: [0,1,0] -> only the (1,1) pair + depth 3
    assert encode_path([0, 1, 0]) == {"fork": [[1, 1]], "depth": 3}
    assert decode_path({"fork": [[1, 1]], "depth": 3}) == [0, 1, 0]
    # long chain with one fork: 8-list with a single 1 -> one pair + depth 8
    long_fork = [1, 0, 0, 0, 0, 0, 0, 0]
    assert encode_path(long_fork) == {"fork": [[0, 1]], "depth": 8}
    assert decode_path({"fork": [[0, 1]], "depth": 8}) == long_fork
    # multiple non-zero positions all kept
    assert encode_path([1, 2, 0, 3]) == {"fork": [[0, 1], [1, 2], [3, 3]], "depth": 4}
    assert decode_path({"fork": [[0, 1], [1, 2], [3, 3]], "depth": 4}) == [1, 2, 0, 3]


def test_path_encoding_legacy_path_still_decodes():
    """Legacy events written before RLE (the full ``path`` list) still decode."""
    from anyharness.stream_sink import decode_path
    assert decode_path({"path": [0, 1, 0]}) == [0, 1, 0]
    assert decode_path({"path": [1, 0, 0, 0, 0, 0, 0, 0]}) == [1, 0, 0, 0, 0, 0, 0, 0]


def test_forked_tree_round_trips_through_stream(tmp_path):
    """A forked tree (sibling index > 0) survives the stream: ``path`` form is
    written, replay rebuilds the branching structure, both leaves are present."""
    import json as _json
    p = tmp_path / "fk.stream.jsonl"
    # root -> [0]user -> [0]asst(t1) -> [0]user -> [0]asst(t2)
    #                              -> [1]user -> [0]asst(t2b)   <- fork (sibling 1)
    events = [
        {"type": "session", "sid": "fk", "fork_threshold": 64},
        {"type": "mount", "path": [0], "role": "user", "message": _user("u1")},
        {"type": "turn", "path": [0, 0], "role": "assistant", "message": _asst("a1"),
         "turn_index": 1, "turn": _turn([], [1]).model_dump(), "metadata": {"sid": "fk"}},
        {"type": "mount", "path": [0, 0, 0], "role": "user", "message": _user("u2")},
        {"type": "turn", "path": [0, 0, 0, 0], "role": "assistant", "message": _asst("a2"),
         "turn_index": 2, "turn": _turn([], [2]).model_dump(), "metadata": {"sid": "fk"}},
        {"type": "mount", "path": [0, 0, 1], "role": "user", "message": _user("u2b")},
        {"type": "turn", "path": [0, 0, 1, 0], "role": "assistant", "message": _asst("a2b"),
         "turn_index": 3, "turn": _turn([], [3]).model_dump(), "metadata": {"sid": "fk"}},
    ]
    p.write_text("".join(_json.dumps(e) + "\n" for e in events), encoding="utf-8")

    m = TrajectoryManager(fork_threshold_tokens=1024)
    n = m.replay("fk", p)
    assert n == len(events)
    root = m._trees["fk"]
    # node [0,0] (turn 1) must have 2 children -> the fork is real
    turn1 = root.children[0].children[0]
    assert len(turn1.children) == 2
    # both assistant leaves are distinct turns
    asst_turns = sorted(
        c.turn_index for c in turn1.children for c in c.children
        if c.role == "assistant" and c.turn is not None
    )
    assert asst_turns == [2, 3]


# --------------------------------------------------------------------------- #
# 8. backward compat: legacy (path-list + inline-tools) files still replay
# --------------------------------------------------------------------------- #

def test_legacy_path_and_inline_tools_replay(tmp_path):
    """A stream file written by the old format (``path`` as a list on every
    event, ``metadata.tools`` inlined on every turn, no ``tools`` event) must
    replay unchanged — the decoder accepts ``path``-only events and the first
    inlined tools seeds the cache for any later ref."""
    import json as _json
    p = tmp_path / "legacy.stream.jsonl"
    events = [
        {"type": "session", "sid": "old", "fork_threshold": 64},
        {"type": "turn", "path": [0], "role": "assistant", "message": _asst("a1"),
         "turn_index": 1, "turn": _turn([], [1]).model_dump(),
         "metadata": {"sid": "old", "tools": _TOOLS}},
        {"type": "turn", "path": [0, 0], "role": "assistant", "message": _asst("a2"),
         "turn_index": 2, "turn": _turn([], [2]).model_dump(),
         "metadata": {"sid": "old", "tools": _TOOLS}},
    ]
    p.write_text("".join(_json.dumps(e) + "\n" for e in events), encoding="utf-8")

    m = TrajectoryManager(fork_threshold_tokens=1024)
    n = m.replay("old", p)
    assert n == len(events)
    root = m._trees["old"]

    def leaves(n):
        if not n.children:
            yield n
        for c in n.children:
            yield from leaves(c)

    asst = [l for l in leaves(root) if l.role == "assistant"]
    assert all(l.metadata.get("tools") == _TOOLS for l in asst)


def test_unresolved_tools_ref_does_not_crash(tmp_path):
    """A turn referencing a ``tools_ref`` whose ``tools`` event is missing
    (corrupt/partial file) yields ``tools=None`` rather than raising."""
    import json as _json
    p = tmp_path / "dangling.stream.jsonl"
    events = [
        {"type": "session", "sid": "d", "fork_threshold": 64},
        {"type": "turn", "depth": 1, "role": "assistant", "message": _asst("a1"),
         "turn_index": 1, "turn": _turn([], [1]).model_dump(),
         "metadata": {"sid": "d", "tools_ref": "t_never_emitted"}},
    ]
    p.write_text("".join(_json.dumps(e) + "\n" for e in events), encoding="utf-8")
    m = TrajectoryManager(fork_threshold_tokens=1024)
    m.replay("d", p)  # must not raise
    root = m._trees["d"]
    assert root.children[0].metadata.get("tools") is None


# --------------------------------------------------------------------------- #
# 9. node ids + parent_id: direct node reference alongside path addressing
# --------------------------------------------------------------------------- #

def test_node_ids_monotonic_and_linked_on_disk(tmp_path):
    """Every mount/turn event carries a monotonic ``node_id`` and the correct
    ``parent_id`` (root=0). The session event declares ``root_id: 0``."""
    sink = TreeSink(tmp_path)
    mgr = TrajectoryManager(sink=sink)
    _two_turn_run(mgr, sid="s")  # user/asst/user/asst (linear)
    import json as _json
    evs = [_json.loads(l) for l in (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").splitlines()]
    sess = [e for e in evs if e["type"] == "session"][0]
    assert sess.get("root_id") == 0
    node_evs = [e for e in evs if "node_id" in e]
    ids = [e["node_id"] for e in node_evs]
    # strictly increasing, starting at 1 (root=0 is in the session event)
    assert ids == sorted(ids) == list(range(1, len(ids) + 1))
    # linear chain: each node's parent is the previous node (root's child -> 0)
    chain = [(e["node_id"], e["parent_id"]) for e in node_evs if e["type"] in ("mount", "turn")]
    assert chain[0][1] == 0  # first node's parent is root
    for (nid, _), (_, pid) in zip(chain, chain[1:]):
        assert pid == nid  # each node's parent is the prior node


def test_node_ids_round_trip_and_match_path(tmp_path):
    """Replay rebuilds nodes with their ``node_id`` intact, the id->node map
    is consistent, and id-resolution agrees with path-resolution for every
    turn (the two addressing schemes point at the same node)."""
    from anyharness.stream_sink import decode_path
    sink = TreeSink(tmp_path)
    mgr = TrajectoryManager(sink=sink)
    _two_turn_run(mgr, sid="s")
    base = Sample(index=0)
    live = mgr.get_trajectory("s", base_sample=base)

    replayed = TrajectoryManager()
    replayed.replay("s", tmp_path / "s.stream.jsonl")
    root = replayed._trees["s"]
    id2node = replayed._replay_id2node["s"]

    # collect every node, verify id2node[id] is the node itself
    all_nodes = []
    def collect(n):
        all_nodes.append(n)
        for c in n.children:
            collect(c)
    collect(root)
    assert all(id2node[n.node_id] is n for n in all_nodes if n.node_id is not None)

    # id and path resolve to the same object for each turn event
    import json as _json
    evs = [_json.loads(l) for l in (tmp_path / "s.stream.jsonl").read_text(encoding="utf-8").splitlines()]
    for e in evs:
        if e.get("type") == "turn":
            by_id = id2node[e["node_id"]]
            by_path = root
            for idx in decode_path(e):
                by_path = by_path.children[idx]
            assert by_id is by_path

    # parity vs the live (pre-drop) linearization
    assert _sample_records(replayed.get_trajectory("s", base_sample=base)) == _sample_records(live)


def test_fork_node_ids_parent_correct(tmp_path):
    """A forked tree: both branch roots share the same ``parent_id`` (the
    fork point), and id/path agree on the forked leaf."""
    from anyharness.stream_sink import decode_path
    import json as _json
    p = tmp_path / "fk.stream.jsonl"
    events = [
        {"type": "session", "sid": "fk", "fork_threshold": 64, "root_id": 0},
        {"type": "mount", "node_id": 1, "parent_id": 0, "path": [0], "role": "user", "message": _user("u1")},
        {"type": "turn", "node_id": 2, "parent_id": 1, "path": [0, 0], "role": "assistant", "message": _asst("a1"),
         "turn_index": 1, "turn": _turn([], [1]).model_dump(), "metadata": {"sid": "fk"}},
        {"type": "mount", "node_id": 3, "parent_id": 2, "path": [0, 0, 0], "role": "user", "message": _user("u2a")},
        {"type": "turn", "node_id": 4, "parent_id": 3, "path": [0, 0, 0, 0], "role": "assistant", "message": _asst("a2a"),
         "turn_index": 2, "turn": _turn([], [2]).model_dump(), "metadata": {"sid": "fk"}},
        # fork: sibling 1 under the turn-1 node
        {"type": "mount", "node_id": 5, "parent_id": 2, "path": [0, 0, 1], "role": "user", "message": _user("u2b")},
        {"type": "turn", "node_id": 6, "parent_id": 5, "path": [0, 0, 1, 0], "role": "assistant", "message": _asst("a2b"),
         "turn_index": 3, "turn": _turn([], [3]).model_dump(), "metadata": {"sid": "fk"}},
    ]
    p.write_text("".join(_json.dumps(e) + "\n" for e in events), encoding="utf-8")
    m = TrajectoryManager(fork_threshold_tokens=64)
    m.replay("fk", p)
    root = m._trees["fk"]
    fork_node = root.children[0].children[0]  # id 2 — the fork point
    assert fork_node.node_id == 2
    assert len(fork_node.children) == 2  # the fork
    branch_ids = [c.node_id for c in fork_node.children]
    assert branch_ids == [3, 5]
    assert all(c.parent.node_id == 2 for c in fork_node.children)
    # id and path agree on the forked leaf
    id2node = m._replay_id2node["fk"]
    leafB = id2node[6]
    by_path = root.children[0].children[0].children[1].children[0]
    assert leafB is by_path
    assert leafB.message == _asst("a2b")


def test_dangling_parent_id_skipped_not_crashed(tmp_path):
    """A turn whose ``parent_id`` was never registered (its mount line was a
    corrupt tail, dropped) is skipped with a warning, not raised — matching
    how out-of-bounds paths were skipped, so a half-line doesn't cascade."""
    import json as _json
    p = tmp_path / "dang.stream.jsonl"
    events = [
        {"type": "session", "sid": "d", "fork_threshold": 64, "root_id": 0},
        # turn referencing parent_id=99 that was never emitted
        {"type": "turn", "node_id": 5, "parent_id": 99, "depth": 1, "role": "assistant",
         "message": _asst("x"), "turn_index": 1,
         "turn": _turn([], [1]).model_dump(), "metadata": {"sid": "d"}},
    ]
    p.write_text("".join(_json.dumps(e) + "\n" for e in events), encoding="utf-8")
    m = TrajectoryManager(fork_threshold_tokens=1024)
    m.replay("d", p)  # must not raise
    assert len(m._trees["d"].children) == 0  # the dangling event was skipped

