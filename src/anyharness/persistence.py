"""Trajectory persistence — two concepts, one owner.

**dump**: per-turn O(1), appends tree events (mount/turn/merge_rewrite) to
``<stream_dir>/<sid>.stream.jsonl``. The source of truth — the on-disk
tree state. Called automatically by ``record_turn`` when a TreeSink is
attached.

**export**: on-demand, reads the dump from disk → replays into a fresh
TrajectoryManager → linearizes → returns ``list[Sample]``. Does NOT depend
on the in-memory tree — can be called anytime, from any process, as long as
the dump file exists. Falls back to the in-memory tree when no dump exists
(tests / no-stream-dir mode).

Before this, dump (TreeSink) lived in ``stream_sink.py``, export lived on
``BaseAdapter`` (midstream/__init__.py), and replay lived on
``TrajectoryManager`` (trajectory.py) — three modules, no shared owner.
``TrajectoryPersistence`` owns all three.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from anyharness.trajectory import MessageNode, TrajectoryManager, TurnRecord
    from anyharness.types import Sample

logger = logging.getLogger(__name__)


class TrajectoryPersistence:
    """One owner for dump + export.

    Wraps a :class:`~anyharness.stream_sink.TreeSink` (the dump) and provides
    :meth:`export` (read dump from disk → replay → linearize). The dump is
    per-turn O(1) via the TreeSink's ``on_turn``; export is on-demand O(N²T)
    (token-level) / O(N) (message-level).

    Constructed once per adapter; the adapter's ``record_turn`` calls
    ``self._persistence.dump.on_turn(sid, ...)`` (via the manager's sink),
    and ``self._persistence.export(sid, ...)`` when training data is needed.
    """

    def __init__(
        self,
        stream_dir: str | Path | None = None,
        *,
        fsync: bool = False,
        fork_threshold: int = 1024,
        upstream_is_server: bool = False,
        tokenizer: Any = None,
        export_callback: Callable[[str, list], None] | None = None,
    ) -> None:
        from anyharness.stream_sink import TreeSink

        self.dump: TreeSink | None = None
        if stream_dir:
            self.dump = TreeSink(stream_dir, fsync=fsync)
        self._fork_threshold = fork_threshold
        self._upstream_is_server = upstream_is_server
        self._tokenizer = tokenizer
        self._export_callback = export_callback

    @property
    def has_dump(self) -> bool:
        """True if a TreeSink dump is configured (stream_dir was set)."""
        return self.dump is not None

    def dump_file_path(self, sid: str) -> Path | None:
        """Path to the on-disk dump for ``sid``, or None if no dump configured."""
        if self.dump is None:
            return None
        return self.dump.file_path(sid)

    def dump_file_exists(self, sid: str) -> bool:
        """True if the on-disk dump file for ``sid`` exists."""
        if self.dump is None:
            return False
        return self.dump.file_exists(sid)

    def close_dump(self, sid: str) -> None:
        """Flush + close the dump file handle for ``sid`` (the file persists)."""
        if self.dump is not None:
            self.dump.close(sid)

    def export(
        self,
        sid: str,
        *,
        base_sample: "Sample",
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        decode_response: bool = True,
        sid_tools: dict | None = None,
        in_memory_manager: "TrajectoryManager | None" = None,
    ) -> list:
        """Export: read the dump from disk → replay → linearize → Samples.

        If a dump exists on disk, replays it into a fresh TrajectoryManager
        (the dump is the source of truth). If not, falls back to the
        in-memory manager (tests / no-stream-dir mode).

        Args:
            sid: session id.
            base_sample: template Sample (index, group_index, etc.).
            reward: assigned to every emitted Sample.
            extra_metadata: merged into each Sample's metadata.
            decode_response: if True and a tokenizer is set, decode the
                trained tail into ``.response`` (token-level backends only).
            sid_tools: tools schema the model saw (surfaced onto the Sample
                for message-level export).
            in_memory_manager: the live TrajectoryManager (fallback when no
                dump on disk).
        """
        mgr = self._rebuild_or_use_memory(sid, in_memory_manager)

        if self._upstream_is_server:
            samples = self._export_messages(mgr, sid, base_sample=base_sample,
                                             reward=reward,
                                             extra_metadata=extra_metadata,
                                             sid_tools=sid_tools)
        else:
            session = mgr.store.get(sid) if hasattr(mgr, 'store') else None
            max_sample_tokens = int(getattr(session, "max_context_tokens", 0) or 0) if session is not None else 0
            samples = mgr.peek_trajectory(
                sid,
                base_sample=base_sample,
                reward=reward,
                extra_metadata=extra_metadata,
                max_sample_tokens=max_sample_tokens,
            )
            if decode_response:
                for s in samples:
                    rlen = int(s.response_length or 0)
                    s.response = (
                        self._tokenizer.decode(s.tokens[-rlen:], skip_special_tokens=False)
                        if rlen and s.tokens and self._tokenizer is not None else ""
                    )

        self._fire_callback(sid, samples)
        return samples

    def _rebuild_or_use_memory(
        self, sid: str, in_memory: "TrajectoryManager | None"
    ) -> "TrajectoryManager":
        """Replay the dump into a fresh manager, or fall back to the in-memory one."""
        if self.dump is not None and self.dump.file_exists(sid):
            from anyharness.trajectory import TrajectoryManager
            fresh = TrajectoryManager(fork_threshold_tokens=self._fork_threshold)
            fresh.replay(sid, self.dump.file_path(sid))
            return fresh
        if in_memory is not None:
            return in_memory
        from anyharness.trajectory import TrajectoryManager
        return TrajectoryManager(fork_threshold_tokens=self._fork_threshold)

    def _export_messages(
        self, mgr, sid: str, *,
        base_sample, reward: float = 0.0,
        extra_metadata: dict | None = None,
        sid_tools: dict | None = None,
    ) -> list:
        """Message-level linearize (ServerUpstream path)."""
        from anyharness.message_dump import peek_trajectory_messages

        md = dict(extra_metadata or {})
        if sid_tools is not None and "tools" not in md:
            md["tools"] = sid_tools
        return peek_trajectory_messages(
            mgr, sid, base_sample=base_sample, reward=reward, extra_metadata=md
        )

    def _fire_callback(self, sid: str, samples: list) -> None:
        if self._export_callback is None:
            return
        try:
            self._export_callback(sid, samples)
        except Exception:
            logger.exception("export_callback failed (sid=%s)", sid)


__all__ = ["TrajectoryPersistence"]
