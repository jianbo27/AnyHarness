"""Streaming storage for the :class:`~anyharness.trajectory.TrajectoryManager`
routing tree — an append-only, per-session NDJSON event log.

The manager keeps the per-session message tree in memory and only writes
SFT data (``trajectories.jsonl``) at :meth:`~TrajectoryManager.get_trajectory`
time, in one batch. A long agentic run that crashes before then loses every
turn. This module is the **tree's recovery log**: a passive observer
(:class:`TreeSink`) that the manager calls at the end of every
:meth:`~TrajectoryManager.record_turn` appends a small batch of NDJSON events
to ``<stream_dir>/<sid>.stream.jsonl`` describing the nodes that turn
created/mutated, so the tree can be rebuilt to any completed turn via
:meth:`~TrajectoryManager.replay`.

Design — event-sourcing, path-addressed (+ node ids):

* One file per session. Each line is one JSON event with a ``type``.
* Events address nodes by **path** — the sibling indices from the dummy root
  (``[0,1,0]`` = root.children[0].children[1].children[0]; the root is
  ``[]``). The path is the primary replay address (absolute coordinate,
  self-contained across a crash). Each event ALSO carries a stable
  ``node_id``/``parent_id`` pair (relative coordinate) for direct node
  reference — replay prefers id (O(1) lookup) and falls back to path when the
  id is absent (legacy files) or dangling (a corrupt tail dropped the parent).
* **Path encoding** — a path is a list of sibling indices, but the tree is
  almost always a single chain (no forks: every index is 0). Writing that as
  ``[0,0,0,0,0]`` is a unary depth count wasting bytes and clarity, so a
  linear chain is stored as ``depth: <n>`` (one int = the path length). A
  forked path — any sibling index > 0 — is stored **sparse (run-length)** as
  ``{"fork": [[pos, val], ...], "depth": <n>}``: only the non-zero
  ``(position, value)`` pairs, since the common real shape is a long chain
  with one fork (``[1,0,0,0,0,0,0,0]`` → ``{"fork": [[1,1]], "depth": 8}``).
  A single int can't encode a branching sequence without a collision-prone
  or integer-overflowing bijection (Gödel primes balloon exponentially), so
  the sparse pair-list is the compact form. Replay reads whichever field is
  present (``fork``+``depth``, ``depth``, or legacy ``path``), so old
  ``path``-only files replay unchanged.
* **Tools dedup** — the tool schema (``metadata.tools``) is identical every
  turn of a session (tools don't change mid-session), but the naive form wrote
  the full multi-KB schema into every turn event (~80% of file size). The
  schema is written once as a ``tools`` event right after ``session``; each
  turn's ``metadata`` carries only ``tools_ref`` (the session id) and replay
  reattaches the schema from the ``tools`` event. Old files that inline
  ``metadata.tools`` on every turn replay unchanged (the first inline is
  cached, later inlines overwrite the cache — a no-op when they agree).
* Four event types cover every ``record_turn`` side effect (find_mount_point
  is read-only; merge + mount + leaf are the writes) plus the ``tools`` dedup
  event:

  .. code-block:: jsonl

     {"type":"session","sid":"abc","fork_threshold":1024}
     {"type":"tools","sid":"abc","tools":[{...full schema...}]}
     {"type":"mount","depth":1,"role":"user","message":{...}}
     {"type":"turn","depth":2,"role":"assistant","message":{...},
                 "turn_index":1,"turn":{...},"metadata":{...}}
     {"type":"merge_rewrite","path":[0,1,0],"abandoned_turn_index":1,
                 "abandoned_response_tokens":42,"new_message":{...}}

* Crash safety: each line is flushed (+ optional fsync). A half-written last
  line fails ``json.loads`` on replay and is skipped, so the tree rebuilds to
  the last complete turn — the in-flight turn's upstream sample was probably
  incomplete too.

This is orthogonal to ``trajectories.jsonl`` (the consumed training data): the
stream file is the recovery record and persists after ``finish_session`` for
audit / re-replay.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anyharness.adapters.wire_model import to_wire

if TYPE_CHECKING:
    from anyharness.trajectory import MessageNode, TurnRecord

logger = logging.getLogger(__name__)


def path_of(node: "MessageNode") -> list[int]:
    """The sibling-index path of ``node`` from the dummy root.

    ``[0, 1, 0]`` means root.children[0].children[1].children[0]; the root
    itself is ``[]``. Walked up the ``parent`` chain, indexing each node among
    its parent's children. Cheap: siblings are a handful per node.
    """
    path: list[int] = []
    cur: MessageNode | None = node
    while cur is not None and cur.parent is not None:
        path.append(cur.parent.children.index(cur))
        cur = cur.parent
    path.reverse()
    return path


def encode_path(path: list[int]) -> dict[str, Any]:
    """Serialize a path compactly for a stream event.

    Three shapes, by how sparse the path is:

    * root (``[]``) → ``{}``
    * pure linear chain (every index 0) → ``{"depth": n}`` — one int
    * fork (any index > 0) → ``{"fork": [[pos, val], ...], "depth": n}`` —
      run-length sparse: only the non-zero ``(position, value)`` pairs are
      stored; every other position is 0. ``[1,0,0,0,0,0,0,0]`` becomes
      ``{"fork": [[1,1]], "depth": 8}``. The common real shape (a long chain
      with one fork) collapses from an N-long list to one pair + one int.

    :func:`decode_path` reads whichever field is present, so legacy
    ``path``-only events (the pre-RLE full list) decode too.
    """
    if not path:
        return {}
    if all(idx == 0 for idx in path):
        return {"depth": len(path)}
    # Sparse: keep only non-zero (position, value) pairs. A long chain with a
    # single fork is [[fork_pos, fork_val]] + depth, not the full N-list.
    forks = [[i, idx] for i, idx in enumerate(path) if idx != 0]
    return {"fork": forks, "depth": len(path)}


def decode_path(ev: dict[str, Any]) -> list[int]:
    """Inverse of :func:`encode_path`.

    * ``depth`` (no ``fork``) → ``[0]*n`` (linear chain).
    * ``fork`` + ``depth`` → sparse: a depth-length all-zero list with the
      ``(pos, val)`` pairs filled in.
    * ``path`` (legacy, pre-RLE full list) → as-is.
    * none → ``[]`` (the root).

    Accepts legacy ``path``-only events and the new ``depth``/``fork`` forms.
    """
    if "fork" in ev:
        n = int(ev.get("depth", 0))
        out = [0] * n
        for pos, val in ev["fork"]:
            if 0 <= pos < n:
                out[pos] = int(val)
        return out
    if "depth" in ev:
        return [0] * int(ev["depth"])
    if "path" in ev:
        return list(ev["path"])
    return []


def tools_signature(tools: Any) -> str:
    """A stable hash of a tools schema for the ``tools_ref`` dedup key.

    The key only needs to be unique within a session file (replay resolves
    ``tools_ref`` against that file's own ``tools`` events), so a truncated
    sha1 of the canonical JSON is plenty. Never used across files.
    """
    import hashlib
    canon = json.dumps(tools, ensure_ascii=False, sort_keys=True)
    return "t_" + hashlib.sha1(canon.encode("utf-8")).hexdigest()[:16]


class TreeSink:
    """Append-only per-session NDJSON log of tree mutations.

    Constructed by :class:`~anyharness.adapters.midstream.BaseAdapter` when
    ``ANYHARNES_STREAM_DIR`` is set; passed to
    :class:`~anyharness.trajectory.TrajectoryManager` as an observer. One
    lazily-opened append handle per sid, kept in a dict so a session's turns
    stream to one file across the run.
    """

    def __init__(self, stream_dir: str | Path, *, fsync: bool = False) -> None:
        self._dir = Path(stream_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        self._handles: dict[str, Any] = {}  # sid -> open text append handle
        # Tools-schema dedup: per sid, the signature of the schema already
        # written as a ``tools`` event (so the same schema is emitted once, not
        # inlined into every turn). None means "no tools event emitted yet for
        # this sid" — the first turn carrying tools writes it; later turns just
        # reference it via ``tools_ref``. Replay rebuilds this mapping from disk.
        self._tools_sig: dict[str, str | None] = {}

    # -- file handle management ----------------------------------------------

    def _path(self, sid: str) -> Path:
        return self._dir / f"{sid}.stream.jsonl"

    def _handle(self, sid: str) -> Any:
        """The open append handle for ``sid`` (opened on first use).

        The file is created in ``x`` mode on the very first event so we can
        detect a pre-existing file (resume) — but the resume decision is made
        by the adapter (it replays before opening for append); here we just
        open for append, creating if absent.
        """
        h = self._handles.get(sid)
        if h is None:
            h = self._path(sid).open("a", encoding="utf-8")
            self._handles[sid] = h
        return h

    def file_exists(self, sid: str) -> bool:
        """True if a stream file for ``sid`` already exists (a prior run)."""
        return self._path(sid).exists()

    def file_path(self, sid: str) -> Path:
        return self._path(sid)

    def is_empty(self, sid: str) -> bool:
        """True if the stream file is absent or empty (no session event yet)."""
        p = self._path(sid)
        return (not p.exists()) or p.stat().st_size == 0

    # -- write ---------------------------------------------------------------

    def _emit(self, sid: str, event: dict[str, Any]) -> None:
        h = self._handle(sid)
        h.write(json.dumps(event, ensure_ascii=False) + "\n")
        h.flush()
        if self._fsync:
            os.fsync(h.fileno())

    def on_session(self, sid: str, fork_threshold: int) -> None:
        """The first event for a session (the implicit dummy root)."""
        self._tools_sig[sid] = None  # no tools event emitted yet this session
        # Root is node_id 0; downstream ids reference it as parent_id=0. Stated
        # explicitly here so replay can register id 0 before any mount/turn.
        self._emit(sid, {"type": "session", "sid": sid, "fork_threshold": fork_threshold, "root_id": 0})

    def _emit_tools_once(self, sid: str, tools: Any) -> str | None:
        """Write a ``tools`` event once per (sid, tools signature).

        The tool schema is identical across a session's turns, so inlining it
        into every turn event is ~80% wasted bytes. The first turn carrying
        tools emits a ``tools`` event; the signature is memoized so subsequent
        turns (same signature) emit nothing and just carry ``tools_ref``. A
        *changed* signature (tools mutated mid-session, rare) emits a second
        ``tools`` event and the ref points at the new one. Returns the ref key
        to store on the turn event, or None when tools is absent.
        """
        if not tools:
            return None
        sig = tools_signature(tools)
        if self._tools_sig.get(sid) != sig:
            self._emit(sid, {"type": "tools", "sid": sid, "ref": sig, "tools": to_wire(tools)})
            self._tools_sig[sid] = sig
        return sig

    def _node_ids(self, node: "MessageNode") -> dict[str, int]:
        """The ``node_id``/``parent_id`` fields for an event referencing ``node``.

        Both ids come from the manager's monotonic counter (root=0), so they
        survive serialization. Absent (``{}``) when the node has no id (built
        outside the manager, e.g. in tests) — replay treats absent ids as
        "not present" and falls back to path/depth. Parent id is ``0`` for
        root's direct children (root itself is id 0).
        """
        nid = node.node_id
        if nid is None:
            return {}
        pid = node.parent.node_id if node.parent is not None else 0
        return {"node_id": nid, "parent_id": pid}

    def on_turn(
        self,
        sid: str,
        *,
        rewritten: "MessageNode | None",
        mounted: list["MessageNode"],
        leaf: "MessageNode",
        metadata: dict[str, Any] | None,
    ) -> None:
        """Emit the events for one ``record_turn`` call.

        ``rewritten`` is the assistant node ``_try_merge_assistant_rewrite``
        demoted this turn (or None). ``mounted`` are the routing-only nodes
        ``_mount_prompt_messages`` created this turn, in mount order. ``leaf``
        is the generated assistant leaf ``_attach_assistant_leaf`` created.

        Order: ``merge_rewrite`` first (it happened before the mount in
        ``record_turn`` and the new chain mounts *under* the rewritten node),
        then the ``mount`` events, then the ``turn`` event. Replay applies
        them in this order so paths stay valid (merge is in-place; mounts
        extend under it).

        Each event carries BOTH a path (``depth`` for linear, ``path`` for
        fork — the absolute-coordinate, stateless address) AND a
        ``node_id``/``parent_id`` pair (the relative-coordinate, direct
        reference). They coexist: path is the primary replay address (works
        on old files); node ids are a convenience for downstream tooling and
        cross-node reference, validated against the path on replay.
        """
        if rewritten is not None:
            mr = rewritten.metadata.get("merged_rewrite")
            self._emit(sid, {
                "type": "merge_rewrite",
                **encode_path(path_of(rewritten)),
                **self._node_ids(rewritten),
                "abandoned_turn_index": mr.get("abandoned_turn_index") if mr else None,
                "abandoned_response_tokens": mr.get("abandoned_response_tokens") if mr else None,
                "new_message": to_wire(rewritten.message),
            })
        for node in mounted:
            self._emit(sid, {
                "type": "mount",
                **encode_path(path_of(node)),
                **self._node_ids(node),
                "role": node.role,
                "message": to_wire(node.message),
            })
        # Tools dedup: emit the schema once, then reference it from the turn.
        md = dict(leaf.metadata) if leaf.metadata else {}
        tools = md.pop("tools", None)
        tools_ref = self._emit_tools_once(sid, tools)
        if tools_ref is not None:
            md["tools_ref"] = tools_ref
        # The leaf carries the TurnRecord. model_dump() yields the 5 declared
        # fields; the `sequence` property re-derives on replay. metadata is
        # the per-turn metadata (sid + tools_ref); the message is the assistant
        # manager_message (may carry tool_calls as WireModels -> to_wire).
        self._emit(sid, {
            "type": "turn",
            **encode_path(path_of(leaf)),
            **self._node_ids(leaf),
            "role": leaf.role,
            "message": to_wire(leaf.message),
            "turn_index": leaf.turn_index,
            "turn": leaf.turn.model_dump() if leaf.turn is not None else None,
            "metadata": to_wire(md) if md else {},
        })

    # -- close ---------------------------------------------------------------

    def close(self, sid: str) -> None:
        """Flush + close the handle for ``sid`` (the file persists)."""
        h = self._handles.pop(sid, None)
        # Drop the tools-dedup signature for this sid too — it's per-session
        # state, so holding it past close leaks one entry per recycled sid on
        # a long-lived adapter.
        self._tools_sig.pop(sid, None)
        if h is not None:
            h.flush()
            if self._fsync:
                os.fsync(h.fileno())
            h.close()


__all__ = ["TreeSink", "path_of", "encode_path", "decode_path", "tools_signature"]
