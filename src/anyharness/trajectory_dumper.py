"""Trajectory dumper interface — shared leaf-walk contract for SFT formats.

Three output formats (token-level jsonl, message-level SFT jsonl, ShareGPT)
each implement their own tree-walk + record-builder. This module defines the
shared interface they should converge toward: a ``TrajectoryDumper`` base with
``linearize(manager, sid)`` (shared leaf-walk) + ``serialize(chain)`` (per-format
record-builder). The existing free functions (``peek_trajectory`` /
``peek_trajectory_messages`` / ``_node_chain_to_sharegpt``) are the current
implementations; this ABC documents the contract for a future convergence pass.

Leaf-walk policies:
- **all leaves**: token-level (``peek_trajectory``) + message-level
  (``peek_trajectory_messages``) — one Sample per routing leaf (multi-branch
  training data).
- **first leaf**: ShareGPT (``_node_chain_to_sharegpt``) — the canonical
  conversation (forks are replay-mismatch dead-ends the signature-carrying echo
  prevents; the first leaf is the live conversation).
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anyharness.trajectory import MessageNode, TrajectoryManager


class TrajectoryDumper(abc.ABC):
    """Base for a trajectory-tree linearizer + record-builder.

    Subclasses implement :meth:`leaf_policy` (all vs first) and
    :meth:`serialize_chain` (the per-format record-builder). The shared
    :meth:`linearize` walks the tree's routing leaves per the policy and calls
    ``serialize_chain`` on each, producing one or more records per session.
    """

    @abc.abstractmethod
    def leaf_policy(self) -> str:
        """``"all"`` (every routing leaf → multi-branch training data) or
        ``"first"`` (only the first leaf → canonical conversation)."""

    @abc.abstractmethod
    def serialize_chain(self, chain: list["MessageNode"]) -> Any:
        """Build one output record from a root-to-leaf chain of MessageNodes."""

    def linearize(self, manager: "TrajectoryManager", sid: str) -> list[Any]:
        """Walk the per-sid tree's routing leaves per :meth:`leaf_policy`,
        calling :meth:`serialize_chain` on each. Returns one record per leaf
        (or one for the first leaf when policy is "first")."""
        root = manager._trees.get(sid)
        if root is None:
            return []
        leaves = [root] if self.leaf_policy() == "first" else root.leaves()
        records: list[Any] = []
        for leaf in leaves:
            if leaf.is_root:
                continue
            chain = leaf.path_from_root()
            records.append(self.serialize_chain(chain))
        return records


__all__ = ["TrajectoryDumper"]
