"""CLI entrypoint: run one Claude Code rollout through the trace-capturing adapter.

Mirrors Slime's ``examples/coding_agent_rl/generate.py`` run loop, simplified to
a single process:

1. Load config from env (MODEL_PATH, upstream URL + mode, ports, prompt, output).
2. Build the :class:`MetaAdapter` (the other agent's vendored module).
3. Serve its aiohttp ``.app`` on ``ADAPTER_HOST``:``ADAPTER_PORT`` in a background thread via
   :class:`aiohttp.web.AppRunner` (so the harness can talk to it from the main
   thread).
4. ``open_session`` -> run the :class:`ClaudeCodeHarness` -> ``finish_session``
   -> :func:`dump.dump_samples``.

Upstream mode is chosen by env ``UPSTREAM_MODE``:
* ``sglang`` (default): adapter talks to an sglang ``/generate`` with logprobs.
  Needs ``MODEL_PATH`` (HF tokenizer) + ``ANYHARNES_UPSTREAM_URL``.
* ``messages``: adapter forwards to an arbitrary ``/v1/messages`` API upstream.
  Needs ``ANYHARNES_UPSTREAM_URL``; tokenizer is None.
* ``chat``: adapter forwards to any OpenAI-compatible endpoint via litellm.
  Needs ``ANYHARNES_UPSTREAM_URL``. Message-level only (no token ids / logprobs);
  use ``vllm-slash-completions`` for token-level data.
* ``responses``: same via the OpenAI Responses API. Needs
  ``ANYHARNES_UPSTREAM_URL``. Cannot capture logprobs (no token ids in that API).
* ``completions``: native token-in token-out against a vLLM (or sglang
  OpenAI-serve) ``/v1/completions`` endpoint — a text-completion path structurally
  identical to sglang's ``/generate``. The prompt goes out as a raw token-id array
  and ``choice.token_ids`` + ``logprobs.token_logprobs`` come back paired from one
  response. Needs ``ANYHARNES_UPSTREAM_URL``; ``MODEL_PATH`` is optional (the
  server's ``/tokenize`` can render, with a local fallback).
  ``ANYHARNES_LOGPROBS_OUTPUT_TOPK=1`` + ``ANYHARNES_LOGPROBS_OUTPUT_TOPK=N`` capture
  per-token and top-k logprobs.
* ``mint``: native token-in token-out against a Mint/Mint-style
  ``/api/v1/asample``; token ids and matching logprobs both come straight from
  the server. Needs ``MODEL_PATH`` + ``ANYHARNES_UPSTREAM_URL`` and one of
  ``ANYHARNES_UPSTREAM_MODEL_ID`` / ``ANYHARNES_UPSTREAM_BASE_MODEL``.

The Claude Code harness runs claude directly on the local host (asyncio
subprocess); there is no sandbox abstraction. For remote execution, run claude
elsewhere and point its ``ANTHROPIC_BASE_URL`` at the adapter.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import shlex
import signal
import sys
import threading
from typing import Any

from .dump import dump_samples
from .harness import ClaudeCodeHarness, CodexHarness, OpencodeHarness, PiHarness

logger = logging.getLogger("anyharness.cli")


# ===========================================================================
# Config
# ===========================================================================


class Config:
    """Run configuration, all sourced from environment variables.

    The single source of truth: global fields are flat attributes; per-upstream-
    mode settings are an :class:`~anyharness.upstream_config.UpstreamConfig`
    subclass under ``self.<mode>`` (built once via
    :func:`~anyharness.upstream_config.upstream_config_for` from the unified
    ``ANYHARNES_*`` env set). The adapter reads ``self.config.<mode>.*`` at
    request time rather than re-reading ``os.environ``.

    Breaking: the old env names (``SLIME_*`` / ``MINT_*`` / ``TINKER_*``) are
    NOT recognized — one ``ANYHARNES_*`` set. See README for the old→new table.
    """

    def __init__(self) -> None:
        from anyharness.upstream_config import upstream_config_for

        self.upstream_mode = os.environ.get("UPSTREAM_MODE", "sglang-slash-generate").strip().lower()
        if self.upstream_mode not in (
            "sglang-slash-generate", "messages", "chat", "responses",
            "mint-slash-asample", "tinker-slash-asample", "vllm-slash-completions",
        ):
            raise ValueError(
                "UPSTREAM_MODE must be 'sglang-slash-generate', 'messages', 'chat', "
                "'responses', 'mint-slash-asample', 'tinker-slash-asample', or "
                "'vllm-slash-completions', "
                f"got {self.upstream_mode!r}"
            )

        self.model_path = os.environ.get("MODEL_PATH") or None
        self.adapter_port = int(os.environ.get("ADAPTER_PORT", "18080"))
        # Interface to bind. Loopback by default: the adapter forwards a
        # credential to the upstream, so it must not become reachable off-box
        # unless that is asked for. Set 0.0.0.0 when the agent runs somewhere
        # else -- a container, another host -- and has to dial in.
        self.adapter_host = os.environ.get("ADAPTER_HOST", "127.0.0.1").strip() or "127.0.0.1"
        self.claude_model = os.environ.get("CLAUDE_MODEL", "slime-actor")
        # which harness drives the agent CLI: "claude" (default), "pi", "codex",
        # "opencode", or "forward" (no harness — adapter serves any HTTP client).
        self.harness = os.environ.get("HARNESS", "claude").strip().lower()
        # Per-harness config (model + binary path) is owned by HarnessConfig
        # (harness/harness_config.py); Config stops reading per-harness model env
        # vars here — the harness ctor reads them via harness_config_for.
        # claude_model kept as a flat attr for backward compat (read by build_harness
        # as a fallback; the harness ctor is the real source now).
        # passthrough args forwarded verbatim to the harness CLI (after -- on the
        # anyharness command line, plus HARNESS_ARGS env). main() merges the --
        # argv tail in; Config only seeds from env so it's never empty-of-context.
        self.harness_args = shlex.split(os.environ.get("HARNESS_ARGS", ""))
        self.prompt = os.environ.get("PROMPT", "")
        self.output_dir = os.environ.get("OUTPUT_DIR", "./trajectories")
        self.time_budget_sec = int(os.environ.get("TIME_BUDGET_SEC", "600"))
        self.tool_parser = os.environ.get("TOOL_PARSER") or None
        self.reasoning_parser = os.environ.get("REASONING_PARSER") or None
        self.fork_threshold_tokens = int(os.environ["FORK_THRESHOLD_TOKENS"]) if os.environ.get(
            "FORK_THRESHOLD_TOKENS"
        ) else None
        # Streaming tree-storage: when set, the manager appends a per-session
        # NDJSON event log under this dir so the routing tree survives a crash
        # and can be replayed/resumed. None = in-memory only (default).
        self.stream_dir = os.environ.get("ANYHARNES_STREAM_DIR") or None
        # Incremental dump: after each turn, re-linearize + rewrite
        # trajectories.jsonl so the file is always up-to-date (not gated behind
        # harness completion). Default off; on for forward mode.
        self.incremental_dump = os.environ.get("ANYHARNES_INCREMENTAL_DUMP", "") == "1"
        self.dump_dir = os.environ.get("ANYHARNES_DUMP_DIR") or self.output_dir

        # Per-upstream-mode config: one UpstreamConfig subclass per mode, built
        # from the unified ANYHARNES_* env set (base_url/api_key/model/
        # retrieve_timeout/capture_output_topk/capture_prompt_topk + mint/tinker
        # model_id/base_model + chat args_as_dict). Replaces the 7 scattered
        # SimpleNamespace blocks + the flat ANYHARNES_UPSTREAM_URL. All seven are built
        # (the active one is self.config.<upstream_mode>); the inactive ones are
        # inert. Built under the short name each backend reads (cfg=self.config.mint).
        self.sglang = upstream_config_for("sglang-slash-generate")
        self.completions = upstream_config_for("vllm-slash-completions")
        self.mint = upstream_config_for("mint-slash-asample")
        self.tinker = upstream_config_for("tinker-slash-asample")
        self.chat = upstream_config_for("chat")
        self.responses = upstream_config_for("responses")
        self.messages = upstream_config_for("messages")
        # sglang's URL is also surfaced flat (adapter.sglang_url, read by the
        # server-side tokenize path); the unified config IS the source now.
        self.sglang_url = self.sglang.base_url or None

    def validate(self) -> None:
        if self.upstream_mode == "sglang-slash-generate":
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in sglang-slash-generate mode (HF tokenizer path)")
            if not self.sglang.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in sglang mode")
        elif self.upstream_mode == "messages":
            if not self.messages.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in messages mode")
        elif self.upstream_mode == "responses":
            if not self.responses.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in responses mode")
        elif self.upstream_mode == "mint-slash-asample":
            # mint renders the chat template locally and sends token ids, so the
            # tokenizer is as load-bearing here as in sglang mode.
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in mint-slash-asample mode (HF tokenizer path)")
            if not self.mint.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in mint mode")
            if not (self.mint.model_id or self.mint.base_model):
                raise ValueError(
                    "mint mode needs ANYHARNES_UPSTREAM_MODEL_ID (a specific training step) or "
                    "ANYHARNES_UPSTREAM_BASE_MODEL (the served base model)"
                )
        elif self.upstream_mode == "tinker-slash-asample":
            # tinker (Thinking Machines) renders the chat template locally and sends
            # token ids; same tokenizer requirement as sglang/mint.
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in tinker-slash-asample mode (HF tokenizer path)")
            if not self.tinker.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in tinker mode")
            if not self.tinker.api_key:
                raise ValueError("ANYHARNES_UPSTREAM_API_KEY is required in tinker mode (the tml-key)")
            if not (self.tinker.model_id or self.tinker.base_model):
                raise ValueError(
                    "tinker mode needs ANYHARNES_UPSTREAM_MODEL_ID (a specific training step) or "
                    "ANYHARNES_UPSTREAM_BASE_MODEL (the served base model)"
                )
        elif self.upstream_mode == "vllm-slash-completions":
            if not self.completions.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in vllm-slash-completions mode")
        else:  # chat
            if not self.chat.base_url:
                raise ValueError("ANYHARNES_UPSTREAM_URL is required in chat mode")
        # chat mode gets token ids from the upstream (vLLM return_token_ids); without
        if self.upstream_mode == "responses" and self.responses.capture_output_topk:
            raise ValueError(
                "responses mode cannot capture logprobs token-in-token-out: the "
                "Responses API exposes no token ids. Use UPSTREAM_MODE=mint-slash-asample, "
                "tinker-slash-asample, or sglang-slash-generate for token-level data, "
                "or unset ANYHARNES_LOGPROBS_OUTPUT_TOPK"
            )
        # PROMPT is not required in forward mode (no harness to drive).
        if self.harness != "forward" and not self.prompt:
            raise ValueError("PROMPT env var is required")


# ===========================================================================
# Adapter server (background thread)
# ===========================================================================


class AdapterServer:
    """Run an aiohttp web.Application in a background thread.

    ``start()`` blocks until the server is listening (so the caller can hit the
    URL); ``stop()`` shuts it down. The adapter object is accessible via
    ``.adapter`` for ``open_session`` / ``finish_session``.
    """

    def __init__(self, adapter: Any, port: int, host: str = "127.0.0.1") -> None:
        self.adapter = adapter
        self.port = port
        self.host = host
        self._runner: Any = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._start_exc: BaseException | None = None
        self._stop: Any = None  # asyncio.Event, set once the loop is running

    @property
    def url(self) -> str:
        """A URL a client on this machine can actually dial.

        A wildcard bind is an interface selector, not an address, so 0.0.0.0 and ::
        are advertised as loopback rather than echoed back -- the local harness has
        to be handed something connectable. Remote clients need the host's routable
        address, which this process has no reliable way to know.
        """
        host = self.host
        if host in ("0.0.0.0", "::", "*", ""):
            host = "127.0.0.1"
        elif ":" in host and not host.startswith("["):
            host = f"[{host}]"  # bare IPv6 literal
        return f"http://{host}:{self.port}"

    def start(self, timeout: float = 30.0) -> None:
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError(f"adapter server did not become ready within {timeout}s")
        if self._start_exc is not None:
            raise self._start_exc

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # pragma: no cover - server crash
            self._start_exc = exc
            self._ready.set()
        finally:
            loop.close()

    async def _serve(self) -> None:
        from aiohttp import web

        self._stop = asyncio.Event()  # created on the server loop
        self._runner = web.AppRunner(self.adapter.app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self._ready.set()
        # Block until stop() sets the event.
        await self._stop.wait()

    def stop(self) -> None:
        if self._loop is None:
            return

        async def _shutdown() -> None:
            if self._stop is not None:
                self._stop.set()
            if self._runner is not None:
                await self._runner.cleanup()

        fut = asyncio.run_coroutine_threadsafe(_shutdown(), self._loop)
        try:
            fut.result(timeout=15)
        except Exception:
            logger.exception("adapter server shutdown failed")
        if self._thread is not None:
            self._thread.join(timeout=15)


# ===========================================================================
# Wiring
# ===========================================================================


def load_tokenizer(cfg: Config):
    """Load the HF tokenizer when one is needed (or usable).

    Required in sglang-slash-generate, mint-slash-asample, and tinker-slash-asample
    modes, which render the chat template locally and speak token ids on the wire.
    Optional in chat/responses/vllm-slash-completions mode (those get token ids
    from the upstream / server tokenize, not from us). In vllm-slash-completions
    mode a tokenizer also enables the top-k token-string→id mapping (best-effort).
    messages mode never needs one.
    """
    if cfg.upstream_mode in ("sglang-slash-generate", "mint-slash-asample", "tinker-slash-asample"):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if cfg.upstream_mode in ("chat", "responses", "vllm-slash-completions") and cfg.model_path:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    return None


def build_adapter(cfg: Config, tokenizer: Any) -> Any:
    """Construct the vendored MetaAdapter.

    Adapter API (vendored by the parallel agent):
        MetaAdapter(tokenizer=, sglang_url=, tool_parser=,
                         reasoning_parser=, fork_threshold_tokens=)
    The adapter reads ``UPSTREAM_MODE`` and ``ANYHARNES_UPSTREAM_URL`` from
    the environment itself (inside BaseAdapter.__init__ / _call_messages_upstream),
    so we pass the same kwargs in both modes — ``sglang_url`` is required by the
    signature but unused in messages mode (None is tolerated).
    """
    from anyharness.adapters import MetaAdapter

    return MetaAdapter(
        tokenizer=tokenizer,
        sglang_url=cfg.sglang_url,
        config=cfg,
        tool_parser=cfg.tool_parser,
        reasoning_parser=cfg.reasoning_parser,
        fork_threshold_tokens=cfg.fork_threshold_tokens,
        stream_dir=cfg.stream_dir,
        incremental_dump=cfg.incremental_dump or cfg.harness == "forward",
        dump_dir=cfg.dump_dir,
    )


def build_harness(cfg: Config):
    """Build the agent CLI harness selected by ``HARNESS`` (claude | pi | codex
    | opencode | forward). Returns None for forward mode (no harness — the
    adapter serves any HTTP client)."""
    if cfg.harness == "forward":
        return None
    if cfg.harness == "pi":
        return PiHarness()
    if cfg.harness == "codex":
        return CodexHarness()
    if cfg.harness == "opencode":
        return OpencodeHarness()
    if cfg.harness != "claude":
        raise ValueError(f"HARNESS must be 'claude', 'pi', 'codex', 'opencode', or 'forward', got {cfg.harness!r}")
    return ClaudeCodeHarness()


async def serve_until_stopped(budget_sec: int) -> bool:
    """Wait for the time budget, or for SIGINT/SIGTERM, whichever comes first.

    Returns True when a signal ended the wait, False when the budget expired.

    Forward mode does its final dump after this returns, so whatever ends the wait
    decides whether a capture is kept. ``asyncio.sleep`` under ``except
    KeyboardInterrupt`` does not work here: the signal is not delivered into the
    awaiting coroutine, so the handler never runs, and SIGTERM -- what a process
    manager or ``kill`` sends -- is not covered by that exception at all. Either
    signal therefore killed the process with only the streaming tree on disk, losing
    trajectories.jsonl and the SFT files for the whole run.
    """
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed: list[Any] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (AttributeError, NotImplementedError, RuntimeError):
            # add_signal_handler is not available on every platform/loop (Windows
            # most notably). Falling back to a plain budget wait keeps the previous
            # behaviour there rather than failing to start.
            continue
        installed.append(sig)
    try:
        await asyncio.wait_for(stop.wait(), timeout=budget_sec)
        return True
    except asyncio.TimeoutError:
        return False
    finally:
        for sig in installed:
            loop.remove_signal_handler(sig)


async def run_once(cfg: Config, *, session_id: str | None = None) -> list:
    """One end-to-end rollout: adapter up -> harness -> finish -> samples.

    A deterministic ``session_id`` may be passed for testing/reproducibility;
    otherwise a random one is generated. The id is also exported to the harness
    environment as ``ADAPTER_AUTH`` so a custom claude binary can echo it back as
    the Authorization Bearer token.
    """
    from anyharness import Sample  # vendored by the parallel agent

    tokenizer = load_tokenizer(cfg)
    adapter = build_adapter(cfg, tokenizer)

    server = AdapterServer(adapter, cfg.adapter_port, cfg.adapter_host)
    server.start()
    logger.info("adapter serving at %s", server.url)

    try:
        session_id = session_id or secrets.token_hex(8)
        adapter.open_session(session_id)
        os.environ["ADAPTER_AUTH"] = session_id
        os.environ["ADAPTER_URL"] = server.url
        os.environ["SLIME_SESSION_ID"] = session_id

        harness = build_harness(cfg)

        if harness is None:
            # Forward-only mode: no harness CLI. The adapter serves /v1/messages
            # (and /v1/chat/completions, /v1/responses) to any HTTP client.
            # Block until the time budget expires or a stop signal arrives.
            # Incremental dump is auto-on (the streaming tree is written per turn).
            logger.info(
                "[%s] forward mode: adapter serving at %s, sid=%s, "
                "waiting for HTTP clients (budget=%ds)",
                "anyharness", server.url, session_id, cfg.time_budget_sec,
            )
            if await serve_until_stopped(cfg.time_budget_sec):
                logger.info("forward mode: signal received, dumping final trajectory")
        else:
            from anyharness.harness.base import RunConfig
            rc = RunConfig(
                workdir=os.getcwd(),
                session_id=session_id,
                adapter_url=server.url,
                prompt=cfg.prompt,
                time_budget_sec=cfg.time_budget_sec,
                model=harness.model,
                harness_args=cfg.harness_args,
            )
            exit_code = await harness.run(rc)
            logger.info("harness exit_code=%d", exit_code)

        # After the run (harness or forward), export the trajectory from the
        # dump (NDJSON on disk) → linearize → write trajectories.jsonl.
        # export reads from disk (the dump is the source of truth), not from
        # the in-memory tree, so it's safe to call before close (which drops
        # the in-memory tree).
        from anyharness import Sample
        from .dump import dump_samples
        samples = adapter.export(
            session_id, base_sample=Sample(index=0), reward=0.0
        )
        if cfg.upstream_mode in ("messages", "chat", "responses"):
            from .dump import dump_samples_sft
            dump_samples_sft(samples, cfg.output_dir, flavor="glm52")
            dump_samples_sft(samples, cfg.output_dir, flavor="openai_wire")
        dump_samples(samples, cfg.output_dir)
        await adapter.close(session_id)
        return samples
    finally:
        server.stop()


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOGLEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Collect pass-through args after `--`: `anyharness -- --model sonnet`.
    # Everything after `--` goes verbatim to the harness CLI; HARNESS_ARGS env
    # (seeded by Config) is appended after. Neither is parsed by AnyHarness.
    argv = sys.argv[1:]
    tail: list[str] = []
    if "--" in argv:
        idx = argv.index("--")
        tail = argv[idx + 1:]
        argv = argv[:idx]
    cfg = Config()
    cfg.harness_args = [*tail, *cfg.harness_args]
    cfg.validate()

    samples = asyncio.run(run_once(cfg))
    print(f"wrote {len(samples)} sample(s) to {cfg.output_dir}")


if __name__ == "__main__":
    main()
