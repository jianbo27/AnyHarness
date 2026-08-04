"""responses mode must flatten the chat-shaped tool schema before sending upstream."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os

import pytest

from anyharness.adapters import MetaAdapter  # noqa: E402
from anyharness.adapters.upstream import Session  # noqa: E402
from _fakes import FakeResp, HandlerSession  # noqa: E402

SAVED = ("UPSTREAM_MODE", "ANYHARNES_UPSTREAM_URL", "ANYHARNES_UPSTREAM_MODEL",
         "ANYHARNES_UPSTREAM_API_KEY")


def _env(**kw):
    saved = {k: os.environ.get(k) for k in SAVED}
    os.environ.update(UPSTREAM_MODE="responses", ANYHARNES_UPSTREAM_URL="http://x/v1",
                      ANYHARNES_UPSTREAM_MODEL="m", ANYHARNES_UPSTREAM_API_KEY="k", **kw)
    return saved


def _restore(saved):
    for k, v in saved.items():
        (os.environ.pop if v is None else os.environ.__setitem__)(k, v)


def test_responses_flattens_nested_tools(monkeypatch):
    """nested {type,function:{...}} -> flat {type,name,description,parameters}."""
    from anyharness.adapters import midstream as C
    # minimal valid responses payload so parsing doesn't crash
    resp = {"id": "r1", "status": "completed", "output": []}
    session = HandlerSession(lambda url, kw: FakeResp(200, resp))
    monkeypatch.setattr(C.aiohttp, "ClientSession", lambda *a, **k: session)
    saved = _env()
    try:
        a = MetaAdapter(tokenizer=None, sglang_url=None)
        nested = [{"type": "function", "function": {"name": "read", "description": "d",
                   "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        import asyncio
        asyncio.run(a._call_responses_upstream(nested, nested, {"max_tokens": 64}, Session(), "s"))
        payload = session.posts[0][1]["json"]
        tools = payload.get("tools")
        assert tools is not None
        assert tools == [{"type": "function", "name": "read", "description": "d",
                          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}], tools
    finally:
        _restore(saved)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
