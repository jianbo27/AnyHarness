"""responses mode must flatten the chat-shaped tool schema before sending upstream."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os

import pytest

from anyharness.adapters import MetaAdapter  # noqa: E402
from anyharness.adapters.upstream import Session  # noqa: E402

SAVED = ("UPSTREAM_MODE", "SLIME_RESPONSES_BASE_URL", "SLIME_RESPONSES_MODEL",
         "SLIME_RESPONSES_API_KEY")


def _env(**kw):
    saved = {k: os.environ.get(k) for k in SAVED}
    os.environ.update(UPSTREAM_MODE="responses", SLIME_RESPONSES_BASE_URL="http://x/v1",
                      SLIME_RESPONSES_MODEL="m", SLIME_RESPONSES_API_KEY="k", **kw)
    return saved


def _restore(saved):
    for k, v in saved.items():
        (os.environ.pop if v is None else os.environ.__setitem__)(k, v)


class _FakeResp:
    def __init__(self, payload):
        self.status = 200
        self._p = payload
    async def __aenter__(self): return self
    async def __aexit__(self, *e): return False
    async def json(self, content_type=None): return self._p


class _FakeSession:
    def __init__(self, payload):
        self._p = payload
        self.posts = []
    async def __aenter__(self): return self
    async def __aexit__(self, *e): return False
    def post(self, url, **kw):
        self.posts.append((url, kw))
        return _FakeResp(self._p)


def test_responses_flattens_nested_tools(monkeypatch):
    """nested {type,function:{...}} -> flat {type,name,description,parameters}."""
    from anyharness.adapters import midstream as C
    # minimal valid responses payload so parsing doesn't crash
    resp = {"id": "r1", "status": "completed", "output": []}
    session = _FakeSession(resp)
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
