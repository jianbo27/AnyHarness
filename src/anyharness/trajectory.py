"""Build a per-session training trajectory from multi-turn conversation data.

The :class:`TrajectoryManager` builds one trajectory per session. ``record_turn``
feeds in each turn (prompt messages + the served model's sglang snapshot),
routing it into a per-sid message tree; ``get_trajectory`` then linearizes that
tree into a ``list[Sample]`` of loss-masked training rows, tolerating TITO
re-tokenization drift via fork/replace.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .types import Sample
# trajectory_dumper imports trajectory only under TYPE_CHECKING, so this is a
# clean one-way runtime edge (no cycle); hoisting it here avoids an inline
# import on the per-sid linearize hot path (peek_trajectory).
from .trajectory_dumper import iter_leaf_chains

if TYPE_CHECKING:
    # Avoid a runtime cycle: stream_sink imports trajectory only for types.
    from anyharness.stream_sink import TreeSink

logger = logging.getLogger(__name__)

# Canonical stop reason on the capture-layer result, matching the Mint SDK
# StopReason = Literal["length", "stop"]. Each upstream maps its wire vocabulary
# to one of these at the result boundary (capture-only; wire rendering keeps its
# own format-specific finish strings).
StopReason = Literal["length", "stop"]

_LENGTH_WIRE = {"length", "max_tokens", "abort"}


def to_stop_reason(wire: str) -> StopReason:
    """Map an upstream's wire finish-reason to the canonical StopReason.

    max_tokens / length / abort -> "length" (budget exhausted); everything else
    (stop / end_turn / tool_calls / stop_sequence) -> "stop" (a tool call is a
    normal stop from the sampling perspective).
    """
    if wire in _LENGTH_WIRE:
        return "length"
    return "stop"


# Mint SDK convention: sentinel for an absent top-k alternative (a dense
# array can't hold None in a cell, so positions with fewer-than-k alternatives
# are padded). token_id 0 + this logprob value mark a padded cell.
MASK_LOGPROB = -99999.0
_MASK_TOKEN_ID = 0


class TopkLogprobs(BaseModel):
    """Per-position top-k alternative logprobs as a dense pair of rectangular
    arrays, shape ``(num_tokens, k)``. Padded with ``(0, MASK_LOGPROB)`` where the
    upstream returned fewer than k alternatives. Mirrors the Mint SDK
    ``TopkPromptLogprobs`` (list-based, not numpy, to keep AnyHarness zero-dep)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    token_ids: list[list[int]]
    logprobs: list[list[float]]


class SampledSequence(BaseModel):
    """One generated sequence: structurally paired tokens and logprobs.

    When ``logprobs`` is not None, ``len(logprobs) == len(tokens)`` is an
    invariant enforced at construction — a misaligned backend fails here, at the
    upstream boundary, rather than tripping a downstream assert in record_turn.
    Mirrors the Mint SDK ``SampledSequence`` (list-based).
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    tokens: list[int]
    logprobs: list[float] | None = None
    stop_reason: StopReason = "stop"

    @model_validator(mode="after")
    def _check_logprob_length(self) -> "SampledSequence":
        if self.logprobs is not None and len(self.logprobs) != len(self.tokens):
            raise ValueError(
                f"SampledSequence: logprobs length {len(self.logprobs)} != "
                f"tokens length {len(self.tokens)}"
            )
        return self


# ===========================================================================
# TurnRecord
# ===========================================================================


class TurnRecord(BaseModel):
    """One upstream turn: the contract between an adapter and the manager.

    Constructed from the legacy flat fields (prompt_ids / output_ids /
    output_log_probs / finish_reason); ``sequence`` is a *derived view*
    (a recomputed :class:`SampledSequence` — structurally-paired tokens+
    logprobs, typed StopReason) so consumers may read either the flat fields
    (compat) or ``turn.sequence`` (preferred). The logprob-length invariant is
    enforced at construction (a misaligned backend fails here, at the upstream
    boundary, not in record_turn) and again whenever ``sequence`` is read.

    ``sequence`` is a ``@property`` (NOT a declared model field — it would
    become a constructor kwarg, which the dataclass rejected), so it always
    reflects the current flat fields even after ``model_copy(update=...)`` —
    unlike a field set once in an after-validator, a property can never go
    stale when ``output_ids``/``output_log_probs``/``finish_reason`` change.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra="forbid")

    prompt_ids: list[int]
    output_ids: list[int]
    finish_reason: str
    output_log_probs: list[float] = []
    ill_formed: bool = False

    @model_validator(mode="after")
    def _check_logprob_length(self) -> "TurnRecord":
        # Enforce the SampledSequence invariant at construction so a misaligned
        # backend fails here, at the upstream boundary, rather than later. The
        # same check is re-applied when ``sequence`` is read (below).
        if self.output_log_probs and len(self.output_log_probs) != len(self.output_ids):
            raise ValueError(
                f"SampledSequence: logprobs length {len(self.output_log_probs)} != "
                f"tokens length {len(self.output_ids)}"
            )
        return self

    @property
    def sequence(self) -> SampledSequence:
        """The structurally-paired tokens+logprobs, typed StopReason. Recomputed
        each read off the current flat fields so it stays correct after
        ``model_copy(update=...)`` (a property can't go stale the way a
        once-set field can)."""
        return SampledSequence(
            tokens=list(self.output_ids),
            logprobs=list(self.output_log_probs) if self.output_log_probs else None,
            stop_reason=to_stop_reason(self.finish_reason),
        )

    @classmethod
    def from_sequence(cls, prompt_ids: list[int], sequence: SampledSequence,
                      ill_formed: bool = False) -> "TurnRecord":
        """Build directly from a SampledSequence (no wire finish_reason mapping)."""
        return cls(
            prompt_ids=list(prompt_ids),
            output_ids=list(sequence.tokens),
            finish_reason=sequence.stop_reason,
            output_log_probs=list(sequence.logprobs) if sequence.logprobs else [],
            ill_formed=ill_formed,
        )


# ===========================================================================
# MessageNode
# ===========================================================================


class MessageNode:
    """One node in a session's routing tree, carrying a single chat message
    (``None`` for the dummy root and for an assistant leaf we generated but
    whose ``response_message`` was empty).

    The two kinds are distinguished by whether ``turn`` is set, which reflects
    WHERE the message came from:

    * **generated** (``turn is not None``): an assistant message the model
      actually generated this turn, fed in via ``record_turn``. ``turn`` holds
      its :class:`TurnRecord` -- the prompt/output ids, logprobs and finish
      reason that ``get_trajectory`` linearizes into training tokens.
    * **routing-only** (``turn is None``): the message came from the prompt, not
      from generation, so it only exists to route. This is every
      system/user/tool node, AND any assistant we did NOT generate: a foreign
      assistant the client replayed in a later prompt, or a prior generated turn
      demoted by the rewrite-merge in ``_try_merge_assistant_rewrite``.
    """

    def __init__(
        self,
        *,
        role: str | None = None,
        message: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        parent: MessageNode | None = None,
        node_id: int | None = None,
    ) -> None:
        self.role = role
        self.message = message
        self.metadata = dict(metadata or {})
        self.parent: MessageNode | None = parent
        self.children: list[MessageNode] = []
        self.turn: TurnRecord | None = None  # the generated TurnRecord, else None (routing-only)
        self.turn_index: int | None = None
        # Shared by sibling leaf paths; the first to reach it trains on it, the rest
        # re-emit it as loss_mask=0 context -- so each response is trained exactly once.
        self.response_trained: bool = False
        # Stable per-session node id (root = 0). Assigned at creation by the
        # manager's monotonic counter so every node has an identity that survives
        # serialization (unlike the in-memory parent/child pointers). Written to
        # the stream log alongside path/depth as ``node_id`` + ``parent_id`` so
        # downstream tooling can reference nodes directly (audit, cross-sample
        # subtree sharing, future beam-search branches). None only on a node
        # built outside the manager (tests); the sink treats None as "absent".
        self.node_id: int | None = node_id

    @property
    def is_root(self) -> bool:
        return self.parent is None

    def add_child(self, child: MessageNode) -> MessageNode:
        child.parent = self
        self.children.append(child)
        return child

    def path_from_root(self) -> list[MessageNode]:
        """Ordered list of nodes from the first non-root ancestor down to self."""
        chain: list[MessageNode] = []
        node: MessageNode | None = self
        while node is not None and not node.is_root:
            chain.append(node)
            node = node.parent
        chain.reverse()
        return chain

    def leaves(self) -> Iterator[MessageNode]:
        # Iterative on purpose. An agent trajectory is a near-linear chain -- one
        # mount plus one turn per step -- so recursing once per node hit Python's
        # 1000-frame limit at ~330 turns and took the whole dump down with it
        # (RecursionError inside the shutdown path, so nothing was written at all).
        # Children are pushed reversed to keep the original left-to-right order.
        stack: list[MessageNode] = [self]
        while stack:
            node = stack.pop()
            if not node.children:
                yield node
                continue
            stack.extend(reversed(node.children))


# ===========================================================================
# drift classification — how an incoming turn's prompt relates to held tokens
# ===========================================================================


def _common_prefix_len(a: list[int], b: list[int], chunk: int = 4096) -> int:
    limit = min(len(a), len(b))
    matched = 0
    while matched < limit:
        chunk_end = min(matched + chunk, limit)
        if a[matched:chunk_end] == b[matched:chunk_end]:
            matched = chunk_end
        else:
            while matched < chunk_end and a[matched] == b[matched]:
                matched += 1
            return matched
    return matched


class DriftKind(enum.Enum):
    CLEAN = "clean"  # drift == 0: prompt_ids exactly extends held tokens; append the tail beyond them
    REALIGN = "realign"  # drift inside the most-recent response span and short incoming response; replace that span (loss_mask=0)
    FORK = "fork"  # everything else: close this builder, open a fresh one as a fork


# ===========================================================================
# SampleBuilder — accumulates turns into one trainable Sample (fork closes it)
# ===========================================================================


class _SampleBuilder:
    """Accumulates a chain's turns into the token sequence of one ``Sample``.

    A chain of turns is appended one at a time via :meth:`append_turn`. Ideally
    each turn's prompt exactly extends the tokens we already hold, but a replayed
    turn rarely re-tokenizes byte-for-byte: TITO round-trips and chat-template
    re-rendering both perturb the ids of content we've already seen. The builder
    handles this drift in a source-agnostic way, classified by where and how far
    the prompt diverges from the held tokens (see :meth:`classify_token_drift`):

    * **CLEAN** -- no drift; append the prompt tail beyond what we hold.
    * **REALIGN** -- a short divergence inside the most-recent response span;
      overwrite that span from the prompt as loss_mask=0 and keep accumulating.
    * **FORK** -- divergence too large or too early to absorb; this builder is
      rejected and the caller closes it and opens a fresh one. That boundary is
      the "fork".

    Each surviving builder yields one Sample.
    """

    def __init__(self, fork_threshold: int) -> None:
        self._fork_threshold = fork_threshold
        self.tokens: list[int] = []
        self.loss_mask: list[int] = []
        self.logprobs: list[float] = []
        self.last_response_start_idx: int | None = None
        self.leading_prompt_len: int = 0

    def classify_token_drift(self, turn: TurnRecord) -> DriftKind:
        """Decide how this builder should absorb ``turn``'s prompt.

        The incoming turn's prompt is expected to match the tokens this builder
        already holds as an exact prefix. When token drift has occurred -- the
        prompt diverges from the held tokens -- we decide whether to REALIGN
        (heal a divergence inside the most-recent response span) or to FORK
        (the divergence sits too early to absorb, or healing it would cost more
        trained signal than forking). With no drift the turn is handled the CLEAN
        way -- a plain prefix extension.

        REALIGN heals by overwriting the drifted span as ``loss_mask=0``, so its
        cost is exactly the *trained* tokens in that span. Forking costs only
        contiguity: the closed builder keeps its own loss mask and the new one
        starts fresh, so every sampled token still trains, just across two Samples.
        Trained signal is therefore never worth trading for contiguity, and REALIGN
        is allowed only when it destroys none.

        This matters because template drift is not always cosmetic. A chat template
        may render an assistant message differently once it is no longer the final
        message -- Qwen3 emits ``<think>...</think>`` when the message is last and
        strips it in history position -- so the re-rendered prompt diverges across
        the whole response, every turn. Healing that would zero every turn but the
        last, which is exactly the tool-call turns an agentic run needs to train on.
        """
        realign_at = _common_prefix_len(self.tokens, turn.prompt_ids)
        drift = len(self.tokens) - realign_at

        if drift == 0:
            return DriftKind.CLEAN

        # Divergence before the most-recent response span (or an empty builder)
        # can't be absorbed at all: earlier turns are already committed.
        start = self.last_response_start_idx
        if start is None or realign_at < start:
            return DriftKind.FORK

        # Healing would rewrite tokens[realign_at:] as loss_mask=0. Fork rather
        # than destroy trained tokens; only an all-untrained span may REALIGN.
        if any(self.loss_mask[realign_at:]):
            return DriftKind.FORK
        return DriftKind.REALIGN

    def append_turn(self, turn: TurnRecord, kind: DriftKind, *, trained: bool = True) -> None:
        """Append one turn into this SampleBuilder, branching on ``kind``: for REALIGN
        we overwrite the already-saved response span, for CLEAN we just append this
        turn's prompt tail."""
        assert kind is not DriftKind.FORK, "append_turn called on a builder that would fork"

        is_first_turn = self.last_response_start_idx is None

        # --- append this turn's prompt tail (loss_mask=0) ---
        if kind is DriftKind.REALIGN:
            self._align_to_prompt(turn.prompt_ids)  # drop the drifted tail, re-append from prompt
        else:  # CLEAN: held tokens are an exact prefix of prompt_ids; append the tail beyond them
            self._append_tokens(turn.prompt_ids[len(self.tokens) :], loss_mask=0)

        # --- append this turn's generated response (loss_mask=1 unless re-emitted as context) ---
        self.last_response_start_idx = len(self.tokens)
        self._append_tokens(
            turn.output_ids, loss_mask=int(trained), logprobs=turn.output_log_probs if trained else None
        )

        if is_first_turn:
            self.leading_prompt_len = len(turn.prompt_ids)

    def _align_to_prompt(self, prompt_ids: list[int]) -> None:
        """Heal REALIGN drift by overwriting the most-recent response span with
        ``prompt_ids`` as loss_mask=0: the drifted tokens carry no signal, and re-appending
        from the prompt keeps the builder contiguous. Earlier turns are untouched."""
        response_start = self.last_response_start_idx
        tail = prompt_ids[response_start:]
        self.tokens[response_start:] = tail
        self.loss_mask[response_start:] = [0] * len(tail)
        self.logprobs[response_start:] = [0.0] * len(tail)

    def _append_tokens(self, ids: list[int], *, loss_mask: int, logprobs: list[float] | None = None) -> None:
        self.tokens.extend(ids)
        self.loss_mask.extend([loss_mask] * len(ids))
        self.logprobs.extend(logprobs if logprobs else [0.0] * len(ids))

    def has_trained_response(self) -> bool:
        return any(self.loss_mask[self.leading_prompt_len :])

    def to_sample(
        self, base_sample: Sample, extra_metadata: dict[str, Any] | None, max_sample_tokens: int = 0
    ) -> Sample:
        """Emit the accumulated tokens as one ``Sample``, stripping the first-turn
        prompt so loss_mask / logprobs cover only the response region."""
        start = self.leading_prompt_len  # first-turn prompt stripped; response region starts here
        tokens = list(self.tokens)
        loss_mask = self.loss_mask
        logprobs = self.logprobs
        if max_sample_tokens and len(tokens) > max_sample_tokens:
            tokens = tokens[:max_sample_tokens]
            loss_mask = loss_mask[:max_sample_tokens]
            logprobs = logprobs[:max_sample_tokens]
        md = dict(extra_metadata or {})
        return Sample(
            index=base_sample.index,
            group_index=base_sample.group_index,
            rollout_id=base_sample.rollout_id if base_sample.rollout_id is not None else base_sample.index,
            prompt=base_sample.prompt,
            label=base_sample.label,
            tokens=tokens,
            response_length=len(loss_mask) - start,
            loss_mask=loss_mask[start:],
            rollout_log_probs=logprobs[start:],
            reward=0.0,
            status=Sample.Status.COMPLETED,
            metadata=md,
        )


# ===========================================================================
# TrajectoryManager
# ===========================================================================


class TrajectoryManager:
    def __init__(
        self,
        *,
        fork_threshold_tokens: int | None = None,
        sink: "TreeSink | None" = None,
    ) -> None:
        self._fork_threshold: int = 1024 if fork_threshold_tokens is None else fork_threshold_tokens
        self._trees: dict[str, MessageNode] = {}
        self._turn_count: dict[str, int] = {}
        # Tools-schema dedup cache used by replay: ref -> full schema, populated
        # from ``tools`` events as they're applied, so a turn event carrying
        # only ``tools_ref`` can be reattached to its full ``metadata.tools``.
        self._tools_ref: dict[str, Any] = {}
        # Per-sid monotonic node-id counter (root=0, then 1,2,...). The id is
        # assigned at node creation and written to the stream log as
        # ``node_id``/``parent_id`` so nodes can be referenced directly across
        # serialization. Replayed sessions rebuild a temporary id->node map
        # (``_replay_id2node``) instead of re-issuing ids, so a replayed tree's
        # ids match what's on disk.
        self._next_id: dict[str, int] = {}
        # Per-sid id->node map, built lazily during replay (not used live).
        # Mount/turn events that carry node_id/parent_id resolve through this;
        # it's reset at the start of each replay() call.
        self._replay_id2node: dict[str, dict[int, MessageNode]] = {}
        # Optional streaming-storage observer: when set, record_turn appends an
        # NDJSON event batch per turn to <stream_dir>/<sid>.stream.jsonl so the
        # tree can be rebuilt (replay) after a crash. None = in-memory only
        # (the default; zero behavior change vs pre-streaming).
        self._sink = sink

    @property
    def sink(self) -> "TreeSink | None":
        """The attached streaming-storage sink (or None). Read-only view; the
        sink is attached at construction by the adapter."""
        return self._sink

    # -------------------- public ------------------------------------------

    def has_session(self, sid: str) -> bool:
        return sid in self._trees

    def turn_count(self, sid: str) -> int:
        return self._turn_count.get(sid, 0)

    def _assign_id(self, sid: str, node: MessageNode) -> int:
        """Assign this session's next monotonic node id to ``node`` (root=0).

        The id is the node's stable identity for serialization (the in-memory
        parent/child pointers don't survive a write). Root is id 0; every
        node created via record_turn gets the next id in sequence.
        """
        if node.node_id is not None:
            return node.node_id
        if sid not in self._next_id:
            self._next_id[sid] = 0  # root takes 0
        node.node_id = self._next_id[sid]
        self._next_id[sid] += 1
        return node.node_id

    def record_turn(
        self,
        sid: str,
        *,
        turn: TurnRecord,
        prompt_messages: list[dict[str, Any]],
        response_message: dict[str, Any] | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not prompt_messages:
            logger.warning("record_turn(sid=%s): empty prompt_messages; skipping", sid)
            return
        assert not turn.output_log_probs or len(turn.output_log_probs) == len(turn.output_ids), (
            f"turn.output_log_probs length {len(turn.output_log_probs)} != "
            f"turn.output_ids length {len(turn.output_ids)}"
        )

        root = self._trees.setdefault(sid, MessageNode())
        self._assign_id(sid, root)  # root = id 0 (no-op if already assigned)
        if self._sink is not None and not self._turn_count.get(sid):
            # First turn for this session: the sink's session event (implicit
            # dummy root). Written once per sid (turn_count gates it; replayed
            # sessions already have the event on disk and don't re-emit it).
            self._sink.on_session(sid, self._fork_threshold)

        node, depth = self._find_mount_point(root, prompt_messages)
        node, depth, rewritten = self._try_merge_assistant_rewrite(sid, node, prompt_messages, depth)
        node, mounted = self._mount_prompt_messages(sid, node, prompt_messages[depth:])
        leaf = self._attach_assistant_leaf(sid, node, turn=turn, response_message=response_message, metadata=metadata)

        if self._sink is not None:
            self._sink.on_turn(
                sid,
                rewritten=rewritten,
                mounted=mounted,
                leaf=leaf,
                metadata=metadata,
            )

    def peek_trajectory(
        self,
        sid: str,
        *,
        base_sample: Sample,
        reward: float = 0.0,
        extra_metadata: dict[str, Any] | None = None,
        max_sample_tokens: int = 0,
    ) -> list[Sample]:
        """Linearize this sid's routing tree into ``Sample`` objects **without
        consuming it** — the tree and turn count stay in memory, so this can be
        called repeatedly (e.g. re-export with a different reward /
        max_sample_tokens). :meth:`get_trajectory` is the destructive alias
        (peek + drop the sid).

        Each routing leaf yields one or more Samples; ``reward`` is assigned in
        full to every emitted Sample (not split across them), so each trained
        turn carries the trajectory's outcome reward.
        """
        root = self._trees.get(sid)
        if root is None:
            return []

        samples: list[Sample] = []
        # Call-local seen set: the first leaf to reach a shared generated node
        # trains it, later siblings re-emit it as loss_mask=0 context. Lives in
        # this pass only (not on the tree), so peek is repeatable/non-destructive.
        seen: set[int] = set()
        for chain in iter_leaf_chains(root, policy="all"):
            samples.extend(
                self._chain_to_samples(
                    chain, base_sample=base_sample, extra_metadata=extra_metadata,
                    max_sample_tokens=max_sample_tokens, seen=seen,
                )
            )

        for s in samples:
            s.reward = reward
        return samples

    def get_trajectory(
        self,
        sid: str,
        *,
        base_sample: Sample,
        reward: float = 0.0,
        extra_metadata: dict[str, Any] | None = None,
        max_sample_tokens: int = 0,
    ) -> list[Sample]:
        """Linearize this sid's routing tree into ``Sample`` objects and
        **consume** the session (the sid is dropped afterwards, so a second
        call returns ``[]``).

        Deprecated for non-destructive use: prefer :meth:`peek_trajectory` (or
        ``BaseAdapter.export``, which peeks without dropping so the tree
        survives for re-export / streaming-store replay). This is kept as the
        terminal-consume primitive the existing callers and tests rely on; it
        is exactly ``peek_trajectory`` + drop the sid.
        """
        samples = self.peek_trajectory(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            max_sample_tokens=max_sample_tokens,
        )
        self._trees.pop(sid, None)
        self._turn_count.pop(sid, None)
        # Drop the per-sid id/counter state so a long-lived manager that
        # opens+closes sessions doesn't accumulate one entry per sid — the
        # replay id->node map especially holds a whole rebuilt tree per sid.
        self._next_id.pop(sid, None)
        self._replay_id2node.pop(sid, None)
        return samples


    def drop_session(self, sid: str) -> None:
        self._trees.pop(sid, None)
        self._turn_count.pop(sid, None)
        self._next_id.pop(sid, None)
        self._replay_id2node.pop(sid, None)

    # -------------------- streaming recovery -------------------------------

    def replay(self, sid: str, stream_path: "str | Path") -> int:
        """Rebuild this sid's tree from a :class:`TreeSink` event stream.

        Walks ``<stream_dir>/<sid>.stream.jsonl`` line by line and re-applies
        each event (session/mount/turn/merge_rewrite) to rebuild the
        :class:`MessageNode` tree up to the last **complete** turn. A
        half-written final line (a crash mid-write) fails ``json.loads`` and
        stops the replay — the tree reflects every committed turn before it.

        Idempotent guard: raises ``ValueError`` if the sid already exists
        in-memory (call ``drop_session`` first to re-replay). Returns the
        number of events applied.
        """
        import json
        from pathlib import Path

        if sid in self._trees:
            raise ValueError(
                f"replay(sid={sid}): session already in-memory; drop_session first"
            )

        p = Path(stream_path)
        if not p.exists():
            return 0

        applied = 0
        # Fresh id->node map for this replay (id2node is populated as events
        # apply; resetting keeps replay idempotent across repeated calls).
        self._replay_id2node.pop(sid, None)
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    # A truncated/corrupt tail line = a crash mid-write; stop
                    # at the last complete turn (every prior line was flushed).
                    logger.warning(
                        "replay(sid=%s): stopping at corrupt tail line: %.120s", sid, line
                    )
                    break
                self._apply_replay_event(sid, ev)
                applied += 1
        return applied

    def _apply_replay_event(self, sid: str, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        # Per-sid id->node map for id-addressed replay. Built lazily; the
        # session event registers root as id 0. Used when events carry
        # ``node_id``/``parent_id`` (new format); absent ids fall back to path.
        id2node = self._replay_id2node.setdefault(sid, {})
        if etype == "session":
            # The implicit dummy root. fork_threshold is informational — warn
            # if it disagrees with the manager's (a config drift across runs).
            ft = ev.get("fork_threshold")
            if ft is not None and ft != self._fork_threshold:
                logger.warning(
                    "replay(sid=%s): stream fork_threshold=%s but manager=%s",
                    sid, ft, self._fork_threshold,
                )
            root = self._trees.setdefault(sid, MessageNode())
            self._turn_count.setdefault(sid, 0)
            # Register root as id 0 (the session event states root_id=0; old
            # files without it still register root here so id-addressed
            # mount/turn events with parent_id=0 resolve).
            root.node_id = ev.get("root_id", 0)
            id2node[root.node_id] = root
            return
        # Tools dedup event: cache the full schema under its ref key so later
        # turn events carrying only ``tools_ref`` can reattach ``metadata.tools``.
        # Legacy files inline ``metadata.tools`` per turn (no ``tools`` event);
        # those still work — the first turn's inline schema seeds the cache and
        # later inlines just overwrite it (a no-op when they agree).
        if etype == "tools":
            ref = ev.get("ref")
            if ref is not None:
                self._tools_ref[ref] = ev.get("tools")
            return
        # Paths are ``depth`` (linear chain) or ``path`` (fork); decode_path
        # accepts both and legacy ``path``-only events. Falling back to a bare
        # ``path`` key would break on new linear events (no ``path`` field).
        # Inline import: stream_sink → wire_model → adapters → midstream →
        # trajectory is a real runtime cycle, so this can't be a module-top import.
        from anyharness.stream_sink import decode_path, tools_signature
        root = self._trees.setdefault(sid, MessageNode())
        self._turn_count.setdefault(sid, 0)

        def resolve_parent(ev: dict[str, Any]) -> MessageNode | None:
            """The parent node for a mount/turn event.

            Prefers ``parent_id`` (direct lookup in id2node — O(1), no path
            walk); falls back to ``decode_path(...)[:-1]`` for legacy/id-less
            events. Returns None when the id is dangling (the parent's line
            was a corrupt tail and got skipped) — the caller skips the event,
            matching how path-out-of-bounds was skipped before, so a half-line
            doesn't cascade.
            """
            pid = ev.get("parent_id")
            if pid is not None:
                p = id2node.get(pid)
                if p is None:
                    logger.warning(
                        "replay(sid=%s): event parent_id=%s not seen yet "
                        "(corrupt tail dropped the parent); skipping event",
                        sid, pid,
                    )
                    return None
                return p
            return self._walk_path(root, decode_path(ev)[:-1])

        if etype == "mount":
            parent = resolve_parent(ev)
            if parent is None:
                return
            child = MessageNode(role=ev.get("role"), message=self._rehydrate_message(ev.get("message")))
            if "node_id" in ev:
                child.node_id = ev["node_id"]
                id2node[child.node_id] = child
            parent.add_child(child)
        elif etype == "turn":
            parent = resolve_parent(ev)
            if parent is None:
                return
            md = dict(ev.get("metadata") or {})
            # Reattach the full tools schema: a new turn carries ``tools_ref``
            # (the dedup key) instead of the multi-KB schema; resolve it from
            # the cached ``tools`` event. A legacy turn inlining ``tools``
            # (no ref) keeps it as-is, and also seeds the cache for any later
            # ref-bearing turn in a mixed file.
            if "tools" in md:
                self._tools_ref.setdefault(tools_signature(md["tools"]), md["tools"])
            ref = md.pop("tools_ref", None)
            if ref is not None:
                md["tools"] = self._tools_ref.get(ref)
            asst = MessageNode(
                role=ev.get("role", "assistant"),
                message=self._rehydrate_message(ev.get("message")),
                metadata=md,
            )
            if "node_id" in ev:
                asst.node_id = ev["node_id"]
                id2node[asst.node_id] = asst
            td = ev.get("turn")
            asst.turn = TurnRecord.model_validate(td) if td is not None else None
            asst.turn_index = ev.get("turn_index")
            parent.add_child(asst)
            if asst.turn_index is not None and asst.turn_index > self._turn_count.get(sid, 0):
                self._turn_count[sid] = asst.turn_index
        elif etype == "merge_rewrite":
            # The rewritten node already exists in the tree; resolve it by id
            # (preferred) or path, then demote in place.
            nid = ev.get("node_id")
            if nid is not None and nid in id2node:
                node = id2node[nid]
            else:
                node = self._walk_path(root, decode_path(ev))
            node.metadata["merged_rewrite"] = {
                "abandoned_turn_index": ev.get("abandoned_turn_index"),
                "abandoned_response_tokens": ev.get("abandoned_response_tokens"),
            }
            node.turn = None
            node.turn_index = None
            node.message = self._rehydrate_message(ev.get("new_message"))
        else:
            logger.warning("replay(sid=%s): unknown event type %r; skipping", sid, etype)

    @staticmethod
    def _walk_path(root: MessageNode, path: list[int]) -> MessageNode:
        """Descend ``path`` (sibling indices from root); return the node at it."""
        node = root
        for idx in path:
            node = node.children[idx]
        return node

    @staticmethod
    def _rehydrate_message(message: Any) -> Any:
        """Restore a replayed message to its production type shape.

        ``TreeSink`` serialized messages via :func:`to_wire` (plain dicts, no
        WireModels). Tree-matching (``child.message == msg``) works on plain
        dicts because WireModel ``__eq__`` compares to dicts, but the production
        ``_translate_messages`` path wraps tool-role messages in
        :class:`ToolMessage` (content-excluded ``==``). Restore that one wrap so
        a resumed ``record_turn`` sees the identical tree shape; everything else
        (tool_calls etc.) stays a plain dict, which ``_stringify_tool_call_args``
        already handles via its ``(dict, WireModel)`` guard.
        """
        if not isinstance(message, dict):
            return message
        if message.get("role") == "tool":
            from anyharness.adapters.downstream.common import ToolMessage
            return ToolMessage(**message)
        return message

    # -------------------- internals ----------------------------------------

    def _find_mount_point(self, root: MessageNode, messages: list[dict[str, Any]]) -> tuple[MessageNode, int]:
        """Walk down the tree matching each message by role and dict equality (==),
        returning the deepest node that still matches and where to mount the rest."""
        node = root
        depth = 0
        while depth < len(messages):
            msg = messages[depth]
            next_child = None
            for child in node.children:
                if child.role == msg.get("role") and child.message == msg:
                    next_child = child
                    break
            if next_child is None:
                break
            node = next_child
            depth += 1
        return node, depth

    def _try_merge_assistant_rewrite(
        self,
        sid: str,
        node: MessageNode,
        prompt_messages: list[dict[str, Any]],
        depth: int,
    ) -> tuple[MessageNode, int, MessageNode | None]:
        """Merge a short assistant-rewrite onto its node instead of forking.

        A harness may replay a prior assistant message slightly re-rendered (e.g.
        whitespace) in a later prompt. It no longer matches the node we generated,
        so it would fork -- stranding the original generated turn as a dead-end
        leaf that still emits its own training Sample. Instead we overwrite that
        node's message in place and stop training its generated content (demote to
        routing-only), so only the live branch trains. This only applies below
        ``fork_threshold``: a long abandoned response carries enough real signal
        to fork and train standalone.

        Forking is always safe (a rewrite mounts as routing-only); this is purely
        a cleanup. So we merge only when the mount point has exactly one assistant
        child that is a leaf, generated (``turn`` set), and short (response <
        ``fork_threshold``), and fork otherwise, since absorbing destroys a
        generated TurnRecord irreversibly.

        Returns ``(mount_node, depth, rewritten)`` where ``rewritten`` is the
        demoted node when a merge happened (for the streaming sink to log) or
        ``None`` when the path was left untouched.
        """
        if self._fork_threshold <= 0:
            return node, depth, None  # feature off
        if depth >= len(prompt_messages) or prompt_messages[depth].get("role") != "assistant":
            return node, depth, None  # genuine non-assistant history fork -> leave it

        asst_children = [c for c in node.children if c.role == "assistant"]
        if len(asst_children) != 1:
            if len(asst_children) > 1:
                logger.warning(
                    "record_turn(sid=%s turn=%s): %d assistant children at mount "
                    "point; can't tell which the rewrite targets, so forking.",
                    sid,
                    self._turn_count.get(sid, 0) + 1,
                    len(asst_children),
                )
            return node, depth, None

        rewritten_node = asst_children[0]
        if (
            rewritten_node.children
            or rewritten_node.turn is None
            or len(rewritten_node.turn.output_ids) >= self._fork_threshold
        ):
            return node, depth, None

        rewritten_node.metadata["merged_rewrite"] = {
            "abandoned_turn_index": rewritten_node.turn_index,
            "abandoned_response_tokens": len(rewritten_node.turn.output_ids),
        }
        rewritten_node.turn = None
        rewritten_node.turn_index = None
        rewritten_node.message = prompt_messages[depth]
        return rewritten_node, depth + 1, rewritten_node

    def _mount_prompt_messages(
        self,
        sid: str,
        node: MessageNode,
        remaining_messages: list[dict[str, Any]],
    ) -> tuple[MessageNode, list[MessageNode]]:
        """Mount the unmatched prompt tail as routing-only nodes.

        Returns ``(tail_node, created)`` — the deepest node after mounting (the
        chain's new tip) and the list of nodes created this call, in mount
        order. ``created`` is what the streaming sink logs as ``mount`` events.
        Each created node is assigned a stable node id (for serialization).
        """
        created: list[MessageNode] = []
        for m in remaining_messages:
            node = node.add_child(MessageNode(role=m.get("role"), message=m))
            self._assign_id(sid, node)
            created.append(node)
        return node, created

    def _attach_assistant_leaf(
        self,
        sid: str,
        node: MessageNode,
        *,
        turn: TurnRecord,
        response_message: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
    ) -> MessageNode:
        asst = MessageNode(
            role="assistant",
            message=response_message,
            metadata=dict(metadata or {}),
        )
        self._assign_id(sid, asst)
        asst.turn = turn
        asst.turn_index = self._turn_count.get(sid, 0) + 1
        node.add_child(asst)
        self._turn_count[sid] = asst.turn_index
        return asst

    def _split_chain_into_builders(
        self, chain: list[MessageNode], seen: set[int]
    ) -> list[_SampleBuilder]:
        """Pack the chain's generated turns into per-Sample token builders.

        Turns flow into the current builder until one can't extend it as an
        exact prefix (re-tokenization drift past what we can drop); that turn
        opens a new builder -- a fork. A generated turn shared by sibling leaves
        is trained only on the first leaf to claim it; later leaves re-emit it
        as loss_mask=0 context so the shared prefix isn't double-counted.

        ``seen`` is a per-linearize-pass set of node ids (``id(node)``) tracking
        which generated assistant nodes have already been trained this pass —
        the first leaf to reach a shared node trains it, later siblings re-emit
        it as context. This is a *call-local* set (passed in by peek/get_trajectory),
        so linearization is **non-destructive**: the tree's nodes are not mutated,
        and a second peek produces identical Samples. (The previous design
        mutated ``node.response_trained`` on the tree itself, which broke
        repeatable peek — a second pass saw every node as already-trained and
        emitted nothing.)
        """
        asst_nodes = [n for n in chain if n.role == "assistant" and n.turn is not None]

        builders: list[_SampleBuilder] = []
        for asst_node in asst_nodes:
            trained = id(asst_node) not in seen
            seen.add(id(asst_node))

            if not builders or (kind := builders[-1].classify_token_drift(asst_node.turn)) is DriftKind.FORK:
                builders.append(_SampleBuilder(self._fork_threshold))
                builders[-1].append_turn(asst_node.turn, DriftKind.CLEAN, trained=trained)
            else:
                builders[-1].append_turn(asst_node.turn, kind, trained=trained)
        return builders

    def _chain_to_samples(
        self,
        chain: list[MessageNode],
        *,
        base_sample: Sample,
        extra_metadata: dict[str, Any] | None,
        max_sample_tokens: int = 0,
        seen: set[int] | None = None,
    ) -> list[Sample]:

        asst_nodes = [n for n in chain if n.role == "assistant" and n.turn is not None]
        truncated = bool(asst_nodes) and asst_nodes[-1].turn.finish_reason == "length"
        use_tool = any(bool((n.message or {}).get("tool_calls")) for n in asst_nodes)
        ill_formed = any(n.turn.ill_formed for n in asst_nodes)
        md = {
            **(extra_metadata or {}),
            "truncated": truncated,
            "use_tool": use_tool,
            "ill_formed": ill_formed,
        }
        return [
            builder.to_sample(base_sample, md, max_sample_tokens)
            for builder in self._split_chain_into_builders(chain, seen or set())
            if builder.has_trained_response()
        ]


__all__ = [
    "TrajectoryManager",
    "TurnRecord",
]
