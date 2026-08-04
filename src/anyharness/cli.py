"""CLI entrypoint: run one Claude Code rollout through the trace-capturing adapter.

Mirrors Slime's ``examples/coding_agent_rl/generate.py`` run loop, simplified to
a single process:

1. Load config from env (MODEL_PATH, upstream URL + mode, ports, prompt, output).
2. Build the :class:`MetaAdapter` (the other agent's vendored module).
3. Serve its aiohttp ``.app`` on ``ADAPTER_PORT`` in a background thread via
   :class:`aiohttp.web.AppRunner` (so the harness can talk to it from the main
   thread).
4. ``open_session`` -> run the :class:`ClaudeCodeHarness` -> ``finish_session``
   -> :func:`dump.dump_samples``.

Upstream mode is chosen by env ``UPSTREAM_MODE``:
* ``sglang`` (default): adapter talks to an sglang ``/generate`` with logprobs.
  Needs ``MODEL_PATH`` (HF tokenizer) + ``SLIME_SGLANG_URL``.
* ``messages``: adapter forwards to an arbitrary ``/v1/messages`` API upstream.
  Needs ``SLIME_MESSAGES_UPSTREAM_URL``; tokenizer is None.
* ``chat``: adapter forwards to any OpenAI-compatible endpoint via litellm.
  Needs ``SLIME_CHAT_BASE_URL``. Message-level only (no token ids / logprobs);
  use ``vllm-slash-completions`` for token-level data.
* ``responses``: same via the OpenAI Responses API. Needs
  ``SLIME_RESPONSES_BASE_URL``. Cannot capture logprobs (no token ids in that API).
* ``completions``: native token-in token-out against a vLLM (or sglang
  OpenAI-serve) ``/v1/completions`` endpoint — a text-completion path structurally
  identical to sglang's ``/generate``. The prompt goes out as a raw token-id array
  and ``choice.token_ids`` + ``logprobs.token_logprobs`` come back paired from one
  response. Needs ``SLIME_COMPLETIONS_BASE_URL``; ``MODEL_PATH`` is optional (the
  server's ``/tokenize`` can render, with a local fallback).
  ``SLIME_COMPLETIONS_LOGPROBS=1`` + ``SLIME_COMPLETIONS_TOP_LOGPROBS=N`` capture
  per-token and top-k logprobs.
* ``mint``: native token-in token-out against a Mint/Mint-style
  ``/api/v1/asample``; token ids and matching logprobs both come straight from
  the server. Needs ``MODEL_PATH`` + ``MINT_BASE_URL`` and one of
  ``MINT_MODEL_ID`` / ``MINT_BASE_MODEL``.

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
    mode settings are grouped under ``self.<mode>`` (SimpleNamespace) read once at
    construction. The adapter reads ``self.config.<mode>.*`` at request time
    rather than re-reading ``os.environ``.
    """

    def __init__(self) -> None:
        from types import SimpleNamespace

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
        self.sglang_url = os.environ.get("SLIME_SGLANG_URL") or None
        self.adapter_port = int(os.environ.get("ADAPTER_PORT", "18080"))
        self.claude_model = os.environ.get("CLAUDE_MODEL", "slime-actor")
        # which harness drives the agent CLI: "claude" (default) or "pi".
        self.harness = os.environ.get("HARNESS", "claude").strip().lower()
        # pi harness: model id + provider api shape (anthropic-messages default).
        self.pi_model = os.environ.get("PI_MODEL", "qwen3-9b")
        self.pi_api = os.environ.get("PI_API", "anthropic-messages")
        # codex harness: model id (codex speaks the Responses API at /v1/responses).
        self.codex_model = os.environ.get("CODEX_MODEL", "gpt-5.6-sol")
        # opencode harness: model id (opencode speaks OpenAI chat-completions).
        self.opencode_model = os.environ.get("OPENCODE_MODEL", "qwen3-9b")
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

        # per-mode settings, read once (values are constant within a run)
        self.messages = SimpleNamespace(
            upstream_url=os.environ.get("SLIME_MESSAGES_UPSTREAM_URL") or None,
            model=os.environ.get("SLIME_MESSAGES_MODEL") or None,
        )
        self.chat = SimpleNamespace(
            base_url=os.environ.get("SLIME_CHAT_BASE_URL") or None,
            api_key=os.environ.get("SLIME_CHAT_API_KEY") or None,
            model=os.environ.get("SLIME_CHAT_MODEL") or None,
            args_as_dict=os.environ.get("SLIME_CHAT_ARGS_AS_DICT", "") == "1",
        )
        self.responses = SimpleNamespace(
            base_url=os.environ.get("SLIME_RESPONSES_BASE_URL") or None,
            api_key=os.environ.get("SLIME_RESPONSES_API_KEY") or None,
            model=os.environ.get("SLIME_RESPONSES_MODEL") or None,
            logprobs=os.environ.get("SLIME_RESPONSES_LOGPROBS") == "1",
            top_logprobs=int(os.environ.get("SLIME_RESPONSES_TOP_LOGPROBS", "0") or "0"),
        )
        self.completions = SimpleNamespace(
            base_url=os.environ.get("SLIME_COMPLETIONS_BASE_URL") or None,
            api_key=os.environ.get("SLIME_COMPLETIONS_API_KEY") or None,
            model=os.environ.get("SLIME_COMPLETIONS_MODEL") or None,
            logprobs=os.environ.get("SLIME_COMPLETIONS_LOGPROBS") == "1",
            top_logprobs=int(os.environ.get("SLIME_COMPLETIONS_TOP_LOGPROBS", "0") or "0"),
        )
        self.mint = SimpleNamespace(
            base_url=os.environ.get("MINT_BASE_URL") or None,
            api_key=os.environ.get("MINT_API_KEY") or None,
            model_id=os.environ.get("MINT_MODEL_ID") or None,
            base_model=os.environ.get("MINT_BASE_MODEL") or None,
            logprobs=os.environ.get("MINT_LOGPROBS", "1") != "0",
            topk_prompt_logprobs=int(os.environ.get("MINT_TOPK_PROMPT_LOGPROBS", "0") or "0"),
            future_timeout=float(os.environ.get("MINT_FUTURE_TIMEOUT", "900") or "900"),
        )
        self.tinker = SimpleNamespace(
            base_url=os.environ.get("TINKER_BASE_URL") or None,
            api_key=os.environ.get("TINKER_API_KEY") or None,
            model_id=os.environ.get("TINKER_MODEL_ID") or None,
            base_model=os.environ.get("TINKER_BASE_MODEL") or None,
            logprobs=os.environ.get("TINKER_LOGPROBS", "1") != "0",
            topk_prompt_logprobs=int(os.environ.get("TINKER_TOPK_PROMPT_LOGPROBS", "0") or "0"),
            future_timeout=float(os.environ.get("TINKER_FUTURE_TIMEOUT", "900") or "900"),
        )
        self.sglang = SimpleNamespace(
            top_logprobs=int(os.environ.get("SLIME_TOP_LOGPROBS", "0") or "0"),
        )

    def validate(self) -> None:
        if self.upstream_mode == "sglang-slash-generate":
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in sglang-slash-generate mode (HF tokenizer path)")
            if not self.sglang_url:
                raise ValueError("SLIME_SGLANG_URL is required in sglang mode")
        elif self.upstream_mode == "messages":
            if not self.messages.upstream_url:
                raise ValueError("SLIME_MESSAGES_UPSTREAM_URL is required in messages mode")
        elif self.upstream_mode == "responses":
            if not self.responses.base_url:
                raise ValueError("SLIME_RESPONSES_BASE_URL is required in responses mode")
        elif self.upstream_mode == "mint-slash-asample":
            # mint renders the chat template locally and sends token ids, so the
            # tokenizer is as load-bearing here as in sglang mode.
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in mint-slash-asample mode (HF tokenizer path)")
            if not self.mint.base_url:
                raise ValueError("MINT_BASE_URL is required in mint mode")
            if not (self.mint.model_id or self.mint.base_model):
                raise ValueError(
                    "mint mode needs MINT_MODEL_ID (a specific training step) or "
                    "MINT_BASE_MODEL (the served base model)"
                )
        elif self.upstream_mode == "tinker-slash-asample":
            # tinker (Thinking Machines) renders the chat template locally and sends
            # token ids; same tokenizer requirement as sglang/mint.
            if not self.model_path:
                raise ValueError("MODEL_PATH is required in tinker-slash-asample mode (HF tokenizer path)")
            if not self.tinker.base_url:
                raise ValueError("TINKER_BASE_URL is required in tinker mode")
            if not self.tinker.api_key:
                raise ValueError("TINKER_API_KEY is required in tinker mode (the tml- key)")
            if not (self.tinker.model_id or self.tinker.base_model):
                raise ValueError(
                    "tinker mode needs TINKER_MODEL_ID (a specific training step) or "
                    "TINKER_BASE_MODEL (the served base model)"
                )
        elif self.upstream_mode == "vllm-slash-completions":
            if not self.completions.base_url:
                raise ValueError("SLIME_COMPLETIONS_BASE_URL is required in vllm-slash-completions mode")
        else:  # chat
            if not self.chat.base_url:
                raise ValueError("SLIME_CHAT_BASE_URL is required in chat mode")
        # chat mode gets token ids from the upstream (vLLM return_token_ids); without
        if self.upstream_mode == "responses" and self.responses.logprobs:
            raise ValueError(
                "responses mode cannot capture logprobs token-in-token-out: the "
                "Responses API exposes no token ids. Use UPSTREAM_MODE=mint-slash-asample, "
                "tinker-slash-asample, or sglang-slash-generate for token-level data, "
                "or unset SLIME_RESPONSES_LOGPROBS"
            )
        if not self.prompt:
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
        return f"http://{self.host}:{self.port}"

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
    The adapter reads ``UPSTREAM_MODE`` and ``SLIME_MESSAGES_UPSTREAM_URL`` from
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
    )


def build_harness(cfg: Config):
    """Build the agent CLI harness selected by ``HARNESS`` (claude | pi | codex)."""
    if cfg.harness == "pi":
        return PiHarness(model=cfg.pi_model, api=cfg.pi_api)
    if cfg.harness == "codex":
        return CodexHarness(model=cfg.codex_model)
    if cfg.harness == "opencode":
        return OpencodeHarness(model=cfg.opencode_model)
    if cfg.harness != "claude":
        raise ValueError(f"HARNESS must be 'claude', 'pi', 'codex', or 'opencode', got {cfg.harness!r}")
    return ClaudeCodeHarness(model=cfg.claude_model)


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

    server = AdapterServer(adapter, cfg.adapter_port)
    server.start()
    logger.info("adapter serving at %s", server.url)

    try:
        session_id = session_id or secrets.token_hex(8)
        adapter.open_session(session_id)
        # Export to the ambient env so a custom claude binary can reach the
        # adapter (the real claude CLI uses ANTHROPIC_BASE_URL/ANTHROPIC_AUTH_TOKEN
        # passed via the harness command env; ADAPTER_URL/AUTH are for test
        # stand-ins and reproducibility).
        os.environ["ADAPTER_AUTH"] = session_id
        os.environ["ADAPTER_URL"] = server.url
        # The adapter (background thread) routes requests to the trajectory tree
        # by session id; expose it so _request_session_id reads it instead of
        # overloading the auth credential (which must be the real upstream key).
        os.environ["SLIME_SESSION_ID"] = session_id

        harness = build_harness(cfg)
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

        # Explicit three-step lifecycle (replaces the old finish_session):
        # export (non-destructive linearize -> Samples, tree stays) -> dump ->
        # close (stop + release + drop tree + flush stream log). export is a pure
        # tree read; close is the only async step (waits out in-flight turns).
        samples = adapter.export(
            session_id, base_sample=Sample(index=0), reward=0.0
        )
        # Dump the trajectory so programmatic callers (and main()) see it on disk.
        # Token-level backends (sglang/mint/tinker) carry real tokens+logprobs in
        # each Sample -> dump_samples writes them. Messages-style backends
        # (messages/chat/responses) have empty token arrays (output_ids==[]) so
        # the token dump carries only prompt+response text; we ALSO write the
        # message-level SFT schema (glm52 + openai_wire flavors) so the full
        # conversation with tool calls is captured regardless of datasets version.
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
