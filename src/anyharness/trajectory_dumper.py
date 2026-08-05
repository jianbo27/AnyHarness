"""Trajectory dumper interface — shared leaf-walk contract for SFT formats.

Three output formats (token-level jsonl, message-level SFT jsonl, ShareGPT)
each used to implement their own tree-walk: the leaf-enumeration
(``root.leaves()`` → skip the dummy root → ``path_from_root()``) was
copy-pasted across :func:`~anyharness.trajectory.TrajectoryManager.peek_trajectory`,
:func:`anyharness.message_dump.peek_trajectory_messages`, and
:func:`anyharness.sharegpt_dump._node_chain_to_sharegpt`. This module owns the
shared walk so the three formats converge on one leaf-enumeration and only
diverge on the per-chain record-builder.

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
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from anyharness.trajectory import MessageNode, TrajectoryManager


def iter_leaf_chains(root: "MessageNode", *, policy: str) -> Iterator[list["MessageNode"]]:
    """Yield each root-to-leaf chain (list of MessageNodes) per ``policy``.

    ``policy="all"``: every routing leaf (skipping the dummy root), one chain
    per leaf — multi-branch training data. ``policy="first"``: the single
    root-to-first-leaf chain (the canonical conversation; forks are
    replay-mismatch dead-ends). The chain excludes the dummy root itself
    (it carries no message).

    ``first`` follows the leftmost child chain (``node.children[0]``) rather
    than ``root.leaves()`` — that keeps the walker duck-typed (callers like
    the ShareGPT path pass a minimal node-like object that has ``children``
    but not the full :class:`MessageNode` API).
    """
    if policy == "first":
        # leftmost chain: root -> root.children[0] -> ... -> leaf (no siblings)
        chain: list[MessageNode] = []
        node: MessageNode | None = root
        while node is not None:
            chain.append(node)
            node = node.children[0] if node.children else None
        if len(chain) > 1:  # more than just the dummy root
            yield chain[1:]  # drop the dummy root
        return
    for leaf in root.leaves():
        if leaf.is_root:
            continue
        yield leaf.path_from_root()


class TrajectoryDumper(abc.ABC):
    """Base for a trajectory-tree linearizer + record-builder.

    Subclasses implement :meth:`leaf_policy` (all vs first) and
    :meth:`serialize_chain` (the per-format record-builder). The shared
    :meth:`linearize` enumerates routing-leaf chains per the policy (via
    :func:`iter_leaf_chains`) and calls ``serialize_chain`` on each.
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
        return [
            self.serialize_chain(chain)
            for chain in iter_leaf_chains(root, policy=self.leaf_policy())
        ]


__all__ = ["TrajectoryDumper", "iter_leaf_chains"]
