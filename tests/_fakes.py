"""Shared aiohttp fake-session helpers for the upstream test suite.

Plain classes (NOT pytest fixtures) so the ``python tests/<file>.py`` __main__
import-clean self-checks in test_round_trip / test_mint / test_tinker can import
them without a pytest context. Adopted by the single-step POST backends
(sglang/completions/chat/responses/usage) and the two-step asample backends
(mint/tinker).

Why not a conftest with fixtures: a conftest would imply fixture-injection, which
is invisible under the ``__main__`` direct-call path several tests use. Plain
classes import cleanly under both pytest and ``python tests/x.py``.
"""

from __future__ import annotations


class FakeResp:
    """A fake aiohttp POST response context manager.

    Merges the byte-identical ``_FakeResp`` (single-step backends) and
    ``_FakePost`` (asample backends) — they were renamed/type-hinted twins of the
    same 4 methods. ``status`` has no default: every call site passes it
    explicitly (the old A2 variant hard-coded 200; those adopters pass 200).
    """

    def __init__(self, status: int, payload) -> None:
        self.status = status
        self._p = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self, content_type=None):
        return self._p

    async def text(self):
        return str(self._p)


class HandlerSession:
    """Fake aiohttp.ClientSession for the single-step POST backends
    (sglang/completions/chat/responses/usage).

    Takes a ``handler(url, kw)`` callable returning a :class:`FakeResp`, and
    records every POST as ``(url, kw)`` in ``self.posts`` for payload assertions.
    The superset of the per-file ``_FakeSession`` variants (some typed ``posts``,
    some dropped the annotation, one never read it — the field is harmless to all).
    """

    def __init__(self, handler) -> None:
        self._h = handler
        self.posts: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, **kw):
        self.posts.append((url, kw))
        return self._h(url, kw)


class ScriptedSession:
    """Fake aiohttp.ClientSession for the two-step asample backends (mint/tinker).

    Replays scripted replies keyed by URL suffix, and records every call as
    ``(url, body, headers)``. The mint variant (superset): a script value may be a
    single ``(status, payload)`` tuple, a callable taking the per-suffix call
    count, or a list of such tuples replayed in order (stateful). Tinker's
    plain-tuple scripts satisfy it unchanged.

    ``strict=True`` (mint) raises ``AssertionError`` on an unmatched POST;
    ``strict=False`` (tinker, the default) returns a 404 ``FakeResp``. Returns
    :class:`FakeResp`, folding the old ``_FakePost`` twin out of existence.
    """

    def __init__(self, script: dict, *, strict: bool = False) -> None:
        self.script = script
        self.calls: list[tuple[str, dict, dict]] = []
        self._counts: dict[str, int] = {}
        self._strict = strict

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json or {}, headers or {}))
        for suffix, val in self.script.items():
            if url.endswith(suffix):
                n = self._counts.get(suffix, 0)
                self._counts[suffix] = n + 1
                if isinstance(val, list):
                    status, payload = val[min(n, len(val) - 1)]
                elif callable(val):
                    status, payload = val(n)
                else:
                    status, payload = val
                return FakeResp(status, payload)
        if self._strict:
            raise AssertionError(f"unexpected POST {url}")
        return FakeResp(404, {"detail": f"no script for {url}"})
