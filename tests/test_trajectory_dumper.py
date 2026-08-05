"""Tests for the shared leaf-walk (``iter_leaf_chains``) in trajectory_dumper.

The three dump formats (token-level, message-level, ShareGPT) used to each
copy-paste the leaf-enumeration; they now share ``iter_leaf_chains``. These
tests pin the two policies (all-leaves vs first-leaf) and the fork case
directly against the shared walker, independent of any format.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.trajectory import MessageNode  # noqa: E402
from anyharness.trajectory_dumper import iter_leaf_chains  # noqa: E402


def _chain_msgs(chain):
    """The list of node messages in a chain (None messages -> None), for
    readable assertions without exposing node identity."""
    return [n.message for n in chain]


def _build_linear_tree():
    """root -> user('u1') -> asst('a1') -> user('u2') -> asst('a2')."""
    root = MessageNode()
    n1 = root.add_child(MessageNode(role="user", message={"role": "user", "content": "u1"}))
    n2 = n1.add_child(MessageNode(role="assistant", message={"role": "assistant", "content": "a1"}))
    n3 = n2.add_child(MessageNode(role="user", message={"role": "user", "content": "u2"}))
    n4 = n3.add_child(MessageNode(role="assistant", message={"role": "assistant", "content": "a2"}))
    return root


def _build_forked_tree():
    """root -> user('u1') -> asst('a1') -> fork:
        branch A: user('u2a') -> asst('a2a')
        branch B: user('u2b') -> asst('a2b')
    """
    root = MessageNode()
    n1 = root.add_child(MessageNode(role="user", message={"r": "u1"}))
    a1 = n1.add_child(MessageNode(role="assistant", message={"r": "a1"}))
    # branch A
    ua = a1.add_child(MessageNode(role="user", message={"r": "u2a"}))
    ua.add_child(MessageNode(role="assistant", message={"r": "a2a"}))
    # branch B (the fork)
    ub = a1.add_child(MessageNode(role="user", message={"r": "u2b"}))
    ub.add_child(MessageNode(role="assistant", message={"r": "a2b"}))
    return root


def test_all_policy_linear_yields_one_chain_excluding_root():
    root = _build_linear_tree()
    chains = list(iter_leaf_chains(root, policy="all"))
    assert len(chains) == 1  # linear tree: one leaf
    assert chains[0][0].message["content"] == "u1"  # root (dummy) excluded
    assert chains[0][-1].message["content"] == "a2"


def test_all_policy_forked_yields_one_chain_per_leaf():
    root = _build_forked_tree()
    chains = list(iter_leaf_chains(root, policy="all"))
    assert len(chains) == 2  # two leaves (the fork)
    # each chain runs u1 -> a1 -> branch; root excluded
    for c in chains:
        assert c[0].message["r"] == "u1"
        assert c[1].message["r"] == "a1"
    leaf_msgs = {c[-1].message["r"] for c in chains}
    assert leaf_msgs == {"a2a", "a2b"}  # both branches present


def test_first_policy_linear_yields_the_single_chain():
    root = _build_linear_tree()
    chains = list(iter_leaf_chains(root, policy="first"))
    assert len(chains) == 1
    assert _chain_msgs(chains[0]) == [{"role": "user", "content": "u1"},
                                     {"role": "assistant", "content": "a1"},
                                     {"role": "user", "content": "u2"},
                                     {"role": "assistant", "content": "a2"}]


def test_first_policy_forked_picks_leftmost_only():
    """first-leaf policy follows the leftmost child chain, ignoring the fork."""
    root = _build_forked_tree()
    chains = list(iter_leaf_chains(root, policy="first"))
    assert len(chains) == 1  # NOT both branches — first only
    chain = chains[0]
    assert [m["r"] for m in _chain_msgs(chain)] == ["u1", "a1", "u2a", "a2a"]


def test_empty_root_yields_nothing():
    root = MessageNode()  # dummy root, no children
    assert list(iter_leaf_chains(root, policy="all")) == []
    assert list(iter_leaf_chains(root, policy="first")) == []
