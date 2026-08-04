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

Design — event-sourcing, path-addressed:

* One file per session. Each line is one JSON event with a ``type``.
* Events address nodes by **path** — the list of sibling indices from the
  dummy root (``[0,1,0]`` = root.children[0].children[1].children[0]; the root
  is ``[]``). Stateless: no id field on :class:`MessageNode`, no id->node map
  to keep consistent across a crash.
* Three event types cover every ``record_turn`` side effect (find_mount_point
  is read-only; merge + mount + leaf are the writes):

  .. code-block:: jsonl

     {"type":"session","sid":"abc","fork_threshold":1024}
     {"type":"mount","path":[0],"role":"user","message":{...}}
     {"type":"turn","path":[0,0],"role":"assistant","message":{...},
                 "turn_index":1,"turn":{...},"metadata":{...}}
     {"type":"merge_rewrite","path":[0,0],"abandoned_turn_index":1,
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
        self._emit(sid, {"type": "session", "sid": sid, "fork_threshold": fork_threshold})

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
        """
        if rewritten is not None:
            mr = rewritten.metadata.get("merged_rewrite")
            self._emit(sid, {
                "type": "merge_rewrite",
                "path": path_of(rewritten),
                "abandoned_turn_index": mr.get("abandoned_turn_index") if mr else None,
                "abandoned_response_tokens": mr.get("abandoned_response_tokens") if mr else None,
                "new_message": to_wire(rewritten.message),
            })
        for node in mounted:
            self._emit(sid, {
                "type": "mount",
                "path": path_of(node),
                "role": node.role,
                "message": to_wire(node.message),
            })
        # The leaf carries the TurnRecord. model_dump() yields the 5 declared
        # fields; the `sequence` property re-derives on replay. metadata is
        # the per-turn metadata (sid/tools); the message is the assistant
        # manager_message (may carry tool_calls as WireModels -> to_wire).
        self._emit(sid, {
            "type": "turn",
            "path": path_of(leaf),
            "role": leaf.role,
            "message": to_wire(leaf.message),
            "turn_index": leaf.turn_index,
            "turn": leaf.turn.model_dump() if leaf.turn is not None else None,
            "metadata": to_wire(dict(leaf.metadata)) if leaf.metadata else {},
        })

    # -- close ---------------------------------------------------------------

    def close(self, sid: str) -> None:
        """Flush + close the handle for ``sid`` (the file persists)."""
        h = self._handles.pop(sid, None)
        if h is not None:
            h.flush()
            if self._fsync:
                os.fsync(h.fileno())
            h.close()

    def close_all(self) -> None:
        for sid in list(self._handles):
            self.close(sid)


__all__ = ["TreeSink", "path_of"]
