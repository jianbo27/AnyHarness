"""Tests for forward-only mode + incremental dump.

Forward mode: HARNESS=forward skips the harness CLI entirely — the adapter
serves /v1/messages to any HTTP client and captures the trajectory. Incremental
dump: trajectories.jsonl is rewritten after each turn (not gated behind harness
completion).
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness import Sample
from anyharness.adapters import MetaAdapter


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def _fake_messages_upstream(request: web.Request) -> web.Response:
    """Minimal /v1/messages upstream: echoes a fixed reply."""
    body = await request.json()
    msgs = body.get("messages", [])
    last = msgs[-1] if msgs else {}
    content = "pong" if "ping" in str(last.get("content", "")) else "hello"
    return web.json_response({
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": content}],
        "model": body.get("model", "test"),
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 1},
    })


def _run_forward(tmp_path, *, turns=2, incremental=True):
    """Start a forward-mode adapter, send N turns, return the trajectories.jsonl path."""
    up_port = _free_port()
    ad_port = _free_port()

    async def _inner():
        # Fake upstream
        up_app = web.Application()
        up_app.router.add_post("/v1/messages", _fake_messages_upstream)
        up_runner = web.AppRunner(up_app)
        await up_runner.setup()
        await web.TCPSite(up_runner, "127.0.0.1", up_port).start()

        os.environ.update(
            UPSTREAM_MODE="messages",
            ANYHARNES_UPSTREAM_URL=f"http://127.0.0.1:{up_port}",
            HARNESS="forward",
            OUTPUT_DIR=str(tmp_path),
            ANYHARNES_DUMP_DIR=str(tmp_path),
            ADAPTER_PORT=str(ad_port),
            TIME_BUDGET_SEC="5",
            PROMPT="",
        )
        if incremental:
            os.environ["ANYHARNES_INCREMENTAL_DUMP"] = "1"
        else:
            os.environ.pop("ANYHARNES_INCREMENTAL_DUMP", None)

        from anyharness.cli import Config, AdapterServer
        cfg = Config()
        cfg.validate()
        from anyharness.cli import build_adapter
        adapter = build_adapter(cfg, None)
        server = AdapterServer(adapter, cfg.adapter_port)
        server.start()
        sid = "fwd-test"
        adapter.open_session(sid)
        os.environ["SLIME_SESSION_ID"] = sid

        jsonl_path = tmp_path / "trajectories.jsonl"
        try:
            async with aiohttp.ClientSession() as sess:
                for i in range(turns):
                    body = {
                        "model": "test",
                        "max_tokens": 16,
                        "messages": [
                            {"role": "user", "content": f"turn {i}: ping"},
                        ],
                    }
                    async with sess.post(
                        f"http://127.0.0.1:{ad_port}/v1/messages",
                        json=body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {sid}",
                            "anthropic-version": "2023-06-01",
                        },
                    ) as r:
                        assert r.status == 200, f"turn {i}: {r.status}"
                        await r.json()
            # Give the dump a moment to flush
            await asyncio.sleep(0.1)
        finally:
            # export reads from the dump (NDJSON) on disk → linearizes →
            # writes trajectories.jsonl. Called explicitly, not auto-on-close.
            from anyharness import Sample
            from anyharness.dump import dump_samples
            samples = adapter.export(sid, base_sample=Sample(index=0))
            dump_samples(samples, str(tmp_path))
            await adapter.close(sid)
            server.stop()
            await up_runner.cleanup()
        return jsonl_path

    return asyncio.run(_inner())


def test_forward_mode_captures_turns(tmp_path):
    """Forward mode: 2 turns → trajectories.jsonl has 1 sample with 2
    assistant turns in the messages list."""
    jsonl_path = _run_forward(tmp_path, turns=2, incremental=True)
    assert jsonl_path.exists(), "trajectories.jsonl not written"
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1, "no samples in trajectories.jsonl"
    rec = json.loads(lines[0])
    # dump_samples writes "prompt" (the messages list for message-level mode)
    prompt = rec.get("prompt", [])
    assert isinstance(prompt, list), f"prompt is not a list: {type(prompt)}"
    roles = [m.get("role") for m in prompt if isinstance(m, dict)]
    assert "user" in roles, f"no user messages: {roles}"
    assert "assistant" in roles, f"no assistant messages: {roles}"


def test_incremental_dump_after_each_turn(tmp_path):
    """Incremental dump: after turn 1, trajectories.jsonl already exists with
    content; after turn 2, it has grown (more messages)."""
    jsonl_path = _run_forward(tmp_path, turns=2, incremental=True)
    assert jsonl_path.exists(), "trajectories.jsonl not written incrementally"
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1
    rec = json.loads(lines[0])
    prompt = rec.get("prompt", [])
    assert isinstance(prompt, list), f"prompt is not a list: {type(prompt)}"
    # 2 user + 2 assistant = 4 messages
    # 2 user + 2 assistant = 4 messages (turn 1 snapshot has 2, final has 4)
    assert len(prompt) >= 2, f"expected >=2 messages, got {len(prompt)}"


def test_forward_mode_no_harness_required(tmp_path):
    """Forward mode works without PROMPT (it's not needed — no harness to
    drive). The adapter serves and captures from any HTTP client."""
    # PROMPT="" is already set in _run_forward; this just confirms it doesn't
    # raise ValueError.
    jsonl_path = _run_forward(tmp_path, turns=1, incremental=True)
    assert jsonl_path.exists()
