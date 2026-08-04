"""Tests for the export/close split (deprecating finish_session).

export(sid) linearizes the tree into Samples NON-destructively (repeatable);
close(sid) stops + releases + drops the tree + flushes the stream log.
finish_session is kept as a deprecated export+close shim.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness import Sample  # noqa: E402
from anyharness.adapters import MetaAdapter  # noqa: E402
from anyharness.trajectory import TurnRecord  # noqa: E402


def _turn(prompt_ids, output_ids, *, finish="stop", logprobs=None):
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=list(output_ids),
        finish_reason=finish,
        output_log_probs=logprobs if logprobs is not None else [-0.5] * len(output_ids),
    )


def _record_two_turns(adapter, sid):
    adapter.manager.record_turn(
        sid, turn=_turn([1, 2], [10, 11]),
        prompt_messages=[{"role": "user", "content": "hi"}],
        response_message={"role": "assistant", "content": "ok"},
        metadata={"sid": sid},
    )
    adapter.manager.record_turn(
        sid, turn=_turn([1, 2, 10, 11, 3], [20]),
        prompt_messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "more"},
        ],
        response_message={"role": "assistant", "content": "yes"},
        metadata={"sid": sid},
    )


def _sample_records(samples):
    return [
        (tuple(s.tokens), tuple(s.loss_mask or ()), tuple(s.rollout_log_probs or ()))
        for s in samples
    ]


# --------------------------------------------------------------------------- #
# 1. export is non-destructive + repeatable
# --------------------------------------------------------------------------- #

def test_export_non_destructive_and_repeatable():
    adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")

    base = Sample(index=0)
    first = adapter.export("s1", base_sample=base)
    # tree STILL in memory after export (export does not consume)
    assert adapter.manager.has_session("s1")
    # _sid_tools untouched (would be set by _capture_tools_schema, none here)
    second = adapter.export("s1", base_sample=base)
    assert _sample_records(second) == _sample_records(first)  # repeatable

    # close now drops the tree
    asyncio.run(adapter.close("s1"))
    assert not adapter.manager.has_session("s1")
    assert "s1" not in adapter.store


def test_export_with_different_reward_after_first_export():
    """Because export is non-destructive, re-export with a different reward."""
    adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")
    base = Sample(index=0)

    a = adapter.export("s1", base_sample=base, reward=0.0)
    b = adapter.export("s1", base_sample=base, reward=1.0)
    assert len(a) == len(b)
    assert all(s.reward == 0.0 for s in a)
    assert all(s.reward == 1.0 for s in b)  # re-export with new reward works
    asyncio.run(adapter.close("s1"))


# --------------------------------------------------------------------------- #
# 2. export_callback fires with (sid, samples)
# --------------------------------------------------------------------------- #

def test_export_callback_fires():
    seen = []
    adapter = MetaAdapter(
        tokenizer=None, sglang_url=None, export_callback=lambda sid, s: seen.append((sid, s))
    )
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")

    samples = adapter.export("s1", base_sample=Sample(index=0))
    assert len(seen) == 1
    fired_sid, fired_samples = seen[0]
    assert fired_sid == "s1"
    assert _sample_records(fired_samples) == _sample_records(samples)
    asyncio.run(adapter.close("s1"))


def test_export_callback_exception_does_not_break_export():
    """A failing callback must not break export (mirrors debug_callback guard)."""
    def boom(sid, samples):
        raise RuntimeError("callback exploded")

    adapter = MetaAdapter(tokenizer=None, sglang_url=None, export_callback=boom)
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")
    # export still returns the samples despite the callback raising
    samples = adapter.export("s1", base_sample=Sample(index=0))
    assert len(samples) >= 1
    asyncio.run(adapter.close("s1"))


# --------------------------------------------------------------------------- #
# 3. close releases + stream file persists
# --------------------------------------------------------------------------- #

def test_close_releases_and_keeps_stream_file(tmp_path):
    adapter = MetaAdapter(tokenizer=None, sglang_url=None, stream_dir=str(tmp_path))
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")
    adapter.export("s1", base_sample=Sample(index=0))  # export before close

    stream_file = tmp_path / "s1.stream.jsonl"
    assert stream_file.exists()
    asyncio.run(adapter.close("s1"))

    assert not adapter.manager.has_session("s1")
    assert "s1" not in adapter.store
    # the stream log persists (close flushes, does not delete — recovery record)
    assert stream_file.exists()


# --------------------------------------------------------------------------- #
# 4. deprecated finish_session still works (shim: export + close)
# --------------------------------------------------------------------------- #

def test_finish_session_deprecated_shim_still_works():
    adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")

    samples = asyncio.run(
        adapter.finish_session("s1", base_sample=Sample(index=0), reward=0.0)
    )
    assert len(samples) >= 1
    # finish consumed (shim = export + close) -> tree gone
    assert not adapter.manager.has_session("s1")


def test_drop_session_deprecated_alias_for_close():
    adapter = MetaAdapter(tokenizer=None, sglang_url=None)
    adapter.open_session("s1")
    _record_two_turns(adapter, "s1")
    asyncio.run(adapter.drop_session("s1"))
    assert not adapter.manager.has_session("s1")
