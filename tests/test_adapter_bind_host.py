"""Tests for the adapter's bind interface (``ADAPTER_HOST``).

The default must stay loopback -- the adapter forwards an upstream credential, so
widening the bind is opt-in. ``0.0.0.0`` exists for the case where the agent runs
somewhere else (a container, another host) and has to dial in.
"""
from __future__ import annotations

import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anyharness.cli import AdapterServer, Config  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _non_loopback_ip() -> str | None:
    """This host's own routable address, or None if it only has loopback.

    Uses a UDP connect, which just picks a route and sends nothing -- unlike
    gethostbyname(gethostname()), which returns a 127.x address on many machines
    (macOS especially) and would skip the tests that matter most here.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        except OSError:
            ip = ""
    if ip and not ip.startswith("127."):
        return ip
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except socket.gaierror:
        return None
    return None if ip.startswith("127.") else ip


def _serve(host: str, port: int) -> AdapterServer:
    """An AdapterServer over a one-route app, bound as asked."""
    from aiohttp import web

    async def handler(_request):
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_get("/ping", handler)
    server = AdapterServer(adapter=SimpleNamespace(app=app), port=port, host=host)
    server.start()
    return server


@pytest.fixture
def clean_env(monkeypatch):
    for key in ("ADAPTER_HOST", "ADAPTER_PORT", "UPSTREAM_MODE", "MODEL_PATH"):
        monkeypatch.delenv(key, raising=False)
    # A mode with no MODEL_PATH requirement, so Config() constructs bare.
    monkeypatch.setenv("UPSTREAM_MODE", "chat")


def test_default_bind_is_loopback(clean_env):
    """Not binding every interface by default is a security property, not a taste."""
    assert Config().adapter_host == "127.0.0.1"


def test_adapter_host_is_read_from_env(clean_env, monkeypatch):
    monkeypatch.setenv("ADAPTER_HOST", "0.0.0.0")
    assert Config().adapter_host == "0.0.0.0"


def test_blank_adapter_host_falls_back_to_loopback(clean_env, monkeypatch):
    """An empty or whitespace value must not become a wildcard bind by accident."""
    monkeypatch.setenv("ADAPTER_HOST", "   ")
    assert Config().adapter_host == "127.0.0.1"


@pytest.mark.parametrize("wildcard", ["0.0.0.0", "::", ""])
def test_url_advertises_loopback_for_a_wildcard_bind(wildcard):
    """A wildcard is an interface selector, not an address.

    ``url`` is handed to the local harness as its adapter_url, so echoing 0.0.0.0
    back would give it something it cannot reliably dial.
    """
    server = AdapterServer(adapter=None, port=1234, host=wildcard)
    assert server.url == "http://127.0.0.1:1234"


def test_url_brackets_a_bare_ipv6_literal():
    server = AdapterServer(adapter=None, port=1234, host="::1")
    assert server.url == "http://[::1]:1234"


def test_url_passes_through_a_normal_host():
    server = AdapterServer(adapter=None, port=1234, host="10.1.2.3")
    assert server.url == "http://10.1.2.3:1234"


def test_wildcard_bind_is_reachable_on_a_routable_address():
    """The point of the option: reachable other than through loopback."""
    local_ip = _non_loopback_ip()
    if local_ip is None:
        pytest.skip("host has no non-loopback address")

    port = _free_port()
    server = _serve("0.0.0.0", port)
    try:
        with urllib.request.urlopen(f"http://{local_ip}:{port}/ping", timeout=5) as resp:
            assert resp.status == 200
    finally:
        server.stop()


def test_loopback_bind_is_not_reachable_on_a_routable_address():
    """The default really is confined to loopback -- which is why it is the default.

    Without this, "defaults to 127.0.0.1" is only an assertion about a string.
    """
    local_ip = _non_loopback_ip()
    if local_ip is None:
        pytest.skip("host has no non-loopback address")

    port = _free_port()
    server = _serve("127.0.0.1", port)
    try:
        with pytest.raises((urllib.error.URLError, OSError)):
            urllib.request.urlopen(f"http://{local_ip}:{port}/ping", timeout=3)
    finally:
        server.stop()
