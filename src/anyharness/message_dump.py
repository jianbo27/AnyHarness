"""Message-level SFT trajectory dump.

Slime's :meth:`TrajectoryManager.get_trajectory` is token-only: with
``output_ids=[]`` (messages mode without a tokenizer) it emits no ``Sample``.
This module mirrors that leaf-walk but linearizes each leaf chain into a
``messages`` list instead of a token sequence, producing one ``Sample`` per
routing leaf whose ``prompt`` IS the full OpenAI/HF messages conversation.

The conversion from Anthropic content-blocks to OpenAI messages reuses the
pure-function logic from :mod:`anyharness.adapters` (messages/chat/responses submodules)
(:func:`_translate_messages` + :func:`_tools_to_chat_tools`), copied here to
avoid a circular import (``adapters`` imports ``trajectory``, which this module
augments). The tree itself is left untouched: ``record_turn`` already built it,
we only linearize.

Output schema (TRL / LLaMA-Factory / axolotl-compatible):
* ``prompt``  -> the messages list (system/user/assistant/tool).
* ``response`` -> the last generated assistant message's content text, or a
  readable summary when that turn is tool-call/thinking-only (never blank).
* ``response_length`` -> count of generated (trainable) assistant turns in
  this leaf's chain.
* ``metadata`` -> truncated / use_tool / ill_formed / session_id / tools
  (when the model saw tool definitions) + caller extra.
* ``tokens`` / ``loss_mask`` left empty/None; trainers derive the mask via
  ``assistant_only_loss``.

Tool-call ids: the persisted ``manager_message`` drops the wire-only tool-call
id (slime matches leaves by dict equality), so HF chat templates cannot pair a
tool result with its call. :func:`_pair_tool_call_ids` re-pairs them at dump
time (synthesized ids + matching ``tool_call_id``) without touching the tree.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from .types import Sample
from .adapters.wire_model import WireModel, to_wire, wire_dumps
from .adapters.downstream import flatten_content, tool_call_dict
from .trajectory_dumper import iter_leaf_chains


# ===========================================================================
# Anthropic wire -> OpenAI/HF messages  (pure functions)
# ===========================================================================
# flatten_content / tool_call_dict are imported from downstream (no cycle —
# verified). These were previously copy-pasted here ("to avoid a circular
# import") but had already drifted; the import is the single source of truth.


def _looks_anthropic(msgs: list[dict]) -> bool:
    """True if any message carries Anthropic-shape content (a list of typed
    blocks, or a ``tool_result``/``thinking``/``tool_use`` block).

    OpenAI/HF messages use a plain ``content`` string (and ``tool_calls`` /
    ``tool_call_id`` keys); Anthropic uses ``content: [{"type": ...}]``.
    """
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in {
                    "text",
                    "thinking",
                    "tool_use",
                    "tool_result",
                }:
                    return True
                # a list-of-blocks user message with non-typed dicts still reads
                # as Anthropic shape
            if c:
                return True
    return False


def anthropic_wire_to_sft(
    anthropic_messages: list[dict], tools: list[dict] | None = None
) -> tuple[list[dict], list[dict] | None]:
    """Convert Anthropic content-block messages (+ optional tools) to OpenAI/HF
    SFT messages (+ tools schema).

    Derived from :func:`anyharness.adapters._translate_messages` (the adapter's
    Anthropic→hub translator) + :func:`_tools_to_chat_tools`, but NOT a pure
    import — it carries the dump path's GAP-A two-pass tool-name pairing
    (collect tool_use id→name first, then attach name to tool messages), which
    the adapter path doesn't need (the adapter gets names from the tool_calls
    on the stored manager_message). The body is kept here to avoid a cycle and
    to carry that extra pass; when the adapter translator is refactored to
    accept a hook, this can delegate.

    * ``system`` (top-level or role) -> ``{"role":"system","content":str}``.
    * assistant ``text`` block -> message ``content`` string.
    * assistant ``thinking`` block -> ``reasoning_content``.
    * assistant ``tool_use`` block -> a ``tool_calls`` entry whose
      ``function.arguments`` is a **dict** (not a JSON string); the wire-only
      ``id`` is dropped.
    * user ``tool_result`` block -> a ``{"role":"tool", ...}`` message carrying
      ``tool_call_id`` (so trainers can pair it with the originating call) and,
      when the preceding assistant turn declared the tool, ``name`` (mirrors
      :func:`export_covered_claude_events_to_glm52_sft.anthropic_request_messages_to_glm52`).
    * top-level ``tools[].input_schema`` -> ``parameters`` wrapped in
      ``{type:function, function:{name,description,parameters}}``.

    Tool-name pairing (GAP A): a FIRST pass collects ``tool_name_by_id`` (tool_use
    ``id`` -> tool ``name``) from every assistant ``tool_use`` block; the emit
    pass then sets ``name`` on each tool message from that map. This keys on the
    ORIGINAL Anthropic ``toolu_`` id -- the same id the production converter
    pairs by. :func:`_pair_tool_call_ids` runs AFTER this and only back-fills
    MISSING ids; in the Anthropic path the tool_use-derived tool_calls have no id
    but the tool message carries the original ``tool_call_id``, which
    :func:`_pair_tool_call_ids` reuses on the matching call (its "reuse an
    existing id on the matching tool message" branch), so the original id (and
    thus the ``name`` we attached to it) is preserved end-to-end and stays
    correctly paired.
    """
    sft_messages: list[dict] = []

    # GAP A, pass 1: collect tool_use id -> name so tool-result messages can
    # carry the tool name (mirrors production anthropic_request_messages_to_glm52).
    tool_name_by_id: dict[str, str] = {}
    for m in anthropic_messages:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if isinstance(b, dict) and b.get("type") in ("tool_use", "server_tool_use"):
                call_id = b.get("id")
                name = b.get("name")
                if call_id and isinstance(name, str):
                    tool_name_by_id[call_id] = name

    for m in anthropic_messages:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "system":
            sft_messages.append({"role": "system", "content": flatten_content(content)})
            continue
        if role == "user":
            blocks = (
                content
                if isinstance(content, list)
                else [{"type": "text", "text": flatten_content(content)}]
            )
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    tool_call_id = b.get("tool_use_id") or b.get("tool_call_id") or ""
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "content": flatten_content(b.get("content")),
                        "tool_call_id": tool_call_id,
                    }
                    name = tool_name_by_id.get(tool_call_id)
                    if name:
                        tool_msg["name"] = name
                    sft_messages.append(tool_msg)
                elif isinstance(b, dict) and b.get("type") in (
                    "web_search_tool_result", "web_fetch_tool_result",
                    "bash_code_execution_tool_result",
                    "text_editor_code_execution_tool_result",
                    "code_execution_tool_result",
                ):
                    # Server-tool result (Anthropic-executed). flatten_content
                    # doesn't know web_result/_result shapes, so serialize the
                    # whole block to preserve the search/fetch output + its
                    # srvtoolu_ pairing id.
                    tid = b.get("tool_use_id") or ""
                    tm: dict[str, Any] = {
                        "role": "tool",
                        "content": wire_dumps(b, ensure_ascii=False),
                        "tool_call_id": tid,
                    }
                    nm = tool_name_by_id.get(tid)
                    if nm:
                        tm["name"] = nm
                    sft_messages.append(tm)
                elif isinstance(b, dict) and b.get("type") == "text":
                    sft_messages.append({"role": "user", "content": b.get("text", "")})
                else:
                    sft_messages.append({"role": "user", "content": flatten_content(b)})
            continue
        if role == "assistant":
            texts, thinkings, server_tcs, client_tcs, server_results = [], [], [], [], []
            blocks = (
                content
                if isinstance(content, list)
                else [{"type": "text", "text": flatten_content(content)}]
            )
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    texts.append(b.get("text", ""))
                elif b.get("type") == "thinking":
                    thinkings.append(b.get("thinking", ""))
                elif b.get("type") == "server_tool_use":
                    # Anthropic-executed (no client tool_result round trip);
                    # surface as a tool_call BEFORE client tool_calls (Anthropic
                    # requires client `tool_use` last in a mixed turn — #13013).
                    server_tcs.append(
                        {
                            "type": "function",
                            "function": {
                                "name": b.get("name", "tool"),
                                "arguments": b.get("input") or {},
                            },
                        }
                    )
                elif b.get("type") == "tool_use":
                    client_tcs.append(
                        {
                            "type": "function",
                            "function": {
                                "name": b.get("name", "tool"),
                                "arguments": b.get("input") or {},
                            },
                        }
                    )
                elif b.get("type") in ("web_search_tool_result", "web_fetch_tool_result",
                                       "bash_code_execution_tool_result",
                                       "text_editor_code_execution_tool_result",
                                       "code_execution_tool_result"):
                    server_results.append(b)
            mo: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if thinkings:
                mo["reasoning_content"] = "".join(thinkings)
            tcs = server_tcs + client_tcs  # server calls first, client calls last
            if tcs:
                mo["tool_calls"] = tcs
            sft_messages.append(mo)
            # Server-tool results inlined in the assistant content (Anthropic runs
            # the tool mid-turn) are emitted as role:tool messages after the
            # assistant turn, paired by srvtoolu_ id.
            for b in server_results:
                tid = b.get("tool_use_id") or ""
                srm: dict[str, Any] = {
                    "role": "tool",
                    "content": wire_dumps(b, ensure_ascii=False),
                    "tool_call_id": tid,
                }
                nm = tool_name_by_id.get(tid)
                if nm:
                    srm["name"] = nm
                sft_messages.append(srm)
            continue
        if role == "tool":
            # already OpenAI-shape tool message; preserve tool_call_id if present
            tm = {"role": "tool", "content": flatten_content(content)}
            if m.get("tool_call_id") is not None:
                tm["tool_call_id"] = m["tool_call_id"]
            sft_messages.append(tm)

    sft_tools = _tools_to_chat_tools(tools)
    return sft_messages, sft_tools


def _tools_to_chat_tools(anth_tools: list[dict] | None) -> list[dict] | None:
    """Anthropic tools -> OpenAI/HF function tool schema (dump-path variant).

    ``input_schema`` is renamed to ``parameters`` and wrapped in
    ``{type:function, function:{name,description,parameters}}``. A missing
    schema defaults to ``{"type":"object","additionalProperties":True}``
    (GAP C: matches :func:`export_covered_claude_events_to_glm52_sft.anthropic_tool_to_glm52_def`,
    i.e. what the model saw at rollout).

    Server-side / built-in tool definitions (``type`` other than ``"function"``)
    pass through VERBATIM — they are provider-private capabilities (web_search /
    code_execution / mcp_toolset / ...) that must not be re-wrapped as client
    function tools (that would drop ``max_uses`` / ``allowed_domains`` / etc.
    and mislabel them as client-executed). Matches the adapter path's
    :func:`anyharness.adapters.downstream.messages._is_server_tool_def`.

    Deliberately NOT imported from :func:`anyharness.adapters._tools_to_chat_tools`
    (which defaults to ``{"type":"object","properties":{}}``): the dump path
    aligns to the production GLM-5.2 converter's schema, the adapter path
    aligns to the OpenAI wire standard. These are two different consumers with
    different default-schema contracts; importing one would silently change
    the other's output. When a schema-config knob is added, this can delegate.
    """
    if not anth_tools:
        return None
    ts: list[dict] = []
    for t in anth_tools:
        if not isinstance(t, dict):
            continue
        tt = t.get("type")
        if tt and tt != "function":
            ts.append(dict(t))  # server/builtin tool: passthrough verbatim
            continue
        if "name" not in t:
            continue
        params = t.get("input_schema") or t.get("parameters") or {
            "type": "object",
            "additionalProperties": True,
        }
        ts.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return ts or None


# ===========================================================================
# Message-level leaf-walk  (mirrors TrajectoryManager.get_trajectory)
# ===========================================================================


def _last_assistant_text(messages: list[dict]) -> str:
    """Content text of the last assistant message in ``messages``.

    FIX 4: a pure tool-call or thinking-only assistant turn has no text
    content (``content == ""``); the SFT target must not be blank, so we fall
    back to a readable summary of the turn's tool calls (or ``"<tool_call>"``
    when there are none) so the response is never empty.
    """
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        content = m.get("content")
        text = content if isinstance(content, str) else flatten_content(content)
        if text:
            return text
        # No text content: synthesize a readable target from the tool calls so
        # the SFT record isn't blank (tool-call-only / thinking-only turns).
        tcs = m.get("tool_calls") or []
        if tcs:
            parts = []
            for tc in tcs:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                name = fn.get("name", "tool")
                args = fn.get("arguments", {})
                parts.append(f"{name}({json.dumps(args, ensure_ascii=False)})" if args else name)
            return " ".join(parts)
        # thinking-only turn with no tool calls and no text
        if m.get("reasoning_content"):
            return "<thinking>"
        return "<tool_call>"
    return ""


def _pair_tool_call_ids(messages: list[dict]) -> None:
    """Ensure every tool_calls entry has a unique ``id`` and every tool message
    has a matching ``tool_call_id`` (FIX 2, dump-time only).

    Slime deliberately drops the wire-only tool-call id from the persisted
    ``manager_message`` so a generated leaf compares equal (dict ``==``) to the
    same turn replayed as history (see ``tool_call_dict``). But an HF chat
    template pairs a tool result with its originating call by id, so the dumped
    record needs them. We synthesize ids here and re-pair tool messages to them,
    *without* touching the tree (which already matched without ids).

    Pairing order: the i-th tool message following an assistant turn is paired
    with the i-th tool_call of that turn (the order tools arrive matches the
    order they were requested, as Anthropic guarantees). If a tool message
    already carries a ``tool_call_id`` (e.g. from a caller-fed OpenAI-shaped
    chain), it is left in place and its id is re-used on the matching call.
    """
    counter = 0

    def _next_id() -> str:
        nonlocal counter
        counter += 1
        return f"call_{counter}"

    for i, m in enumerate(messages):
        if not isinstance(m, (dict, WireModel)) or m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            continue
        # collect tool messages that follow this assistant turn, up to the next
        # assistant turn (those belong to this call set), as (index, msg) pairs
        # so mutations write back into `messages`.
        tool_msgs: list[tuple[int, Any]] = []
        for j in range(i + 1, len(messages)):
            nm = messages[j]
            if not isinstance(nm, (dict, WireModel)):
                continue
            if nm.get("role") == "assistant":
                break
            if nm.get("role") == "tool":
                tool_msgs.append((j, nm))

        for k, tc in enumerate(tcs):
            if not isinstance(tc, (dict, WireModel)):
                continue
            # tool_calls may be WireModel ToolCall instances (from tool_call_dict);
            # convert to a plain dict so we can mutate the id in place, and write
            # it back into the assistant's tool_calls list.
            if isinstance(tc, WireModel):
                tc = to_wire(tc)
                tcs[k] = tc
            existing = tc.get("id")
            # reuse an existing id on the matching tool message if present
            if existing is None and k < len(tool_msgs):
                existing = tool_msgs[k][1].get("tool_call_id")
            if existing is None:
                existing = _next_id()
            tc["id"] = existing
            # back-fill the matching tool message (by position)
            if k < len(tool_msgs):
                j, tm = tool_msgs[k]
                if isinstance(tm, WireModel):
                    tm = to_wire(tm)
                    messages[j] = tm  # write the plain-dict copy back into messages
                tm["tool_call_id"] = existing
                # mirror the production converter's tool_name_by_id: set the tool
                # message's `name` from the originating tool_call (HF/LLaMA-Factory
                # templates that render the tool name on the result expect it).
                fn = tc.get("function")
                tname = fn.get("name") if isinstance(fn, dict) else None
                if tname and not tm.get("name"):
                    tm["name"] = tname


def peek_trajectory_messages(
    manager: Any,
    sid: str,
    *,
    base_sample: Sample,
    reward: float = 0.0,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Sample]:
    """Linearize ``manager``'s per-sid tree into message-level ``Sample`` objects
    **without consuming it** — the tree and turn count stay, so this can be
    called repeatedly. :func:`get_trajectory_messages` is the destructive alias
    (peek + pop the sid).

    Mirrors :meth:`TrajectoryManager.peek_trajectory`: walk every routing leaf
    via :func:`iter_leaf_chains(root, policy="all")` (which enumerates leaves
    skipping the dummy root), and for each leaf chain collect ``node.message``
    for every node whose
    message is set into an ordered ``messages`` list. One ``Sample`` is emitted
    per leaf.

    Parity with the token path (:meth:`TrajectoryManager.peek_trajectory`):

    * ``response_length`` counts the chain's generated assistant turns (nodes
      with ``turn is not None``). Each leaf is linearized independently, so a
      turn shared by sibling leaves counts once per leaf-Sample -- correct for
      "response_length = turns in this conversation". The token path's
      first-wins ``response_trained`` avoids *training* a shared turn twice; it
      does not change the per-leaf turn count.
    * ``metadata["ill_formed"]`` is set when any generated turn was ill-formed.
    * a leaf with no generated assistant turn (all routing-only, or every
      generated assistant demoted by ``_try_merge_assistant_rewrite``) emits no
      Sample -- mirroring the token path's ``has_trained_response`` gate.

    ``metadata["tools"]`` is surfaced from the chain (first non-None
    ``node.metadata["tools"]``) or from ``extra_metadata["tools"]`` so the SFT
    record keeps the tool definitions the model saw at rollout.
    """
    root = manager._trees.get(sid)
    if root is None:
        return []

    # tools the model saw: prefer the caller-supplied schema (set by the
    # adapter from its per-sid capture), else the first non-None tools stashed
    # on a chain node by record_turn metadata.
    session_tools = None
    if isinstance(extra_metadata, dict) and extra_metadata.get("tools") is not None:
        session_tools = extra_metadata["tools"]

    samples: list[Sample] = []
    for chain in iter_leaf_chains(root, policy="all"):
        raw_messages: list[dict] = []
        for node in chain:
            if node.message is None:
                continue
            raw_messages.append(node.message)

        if not raw_messages:
            continue

        # The tree's manager_message is already OpenAI/HF shape (assistant
        # tool_calls carry dict args, thinking -> reasoning_content, tool
        # results live under role:tool). When a caller fed raw Anthropic
        # content-blocks instead, normalize them to the same OpenAI shape.
        if _looks_anthropic(raw_messages):
            sft_messages, _ = anthropic_wire_to_sft(raw_messages, tools=None)
        else:
            sft_messages = [copy.deepcopy(m) for m in raw_messages]

        # Parity FIX 2: pair every tool_calls entry with a unique id and every
        # tool message with a matching tool_call_id, so HF chat templates can
        # associate a tool result with its originating call. Slime deliberately
        # drops the id from the persisted manager_message (dict-equality tree
        # matching), so we re-pair at dump time only.
        _pair_tool_call_ids(sft_messages)

        generated_turns = [n for n in chain if n.turn is not None]

        # Parity FIX 3b: a leaf with no generated assistant turn emits no Sample
        # -- mirrors the token path's has_trained_response gate. This covers
        # both an all-routing-only leaf and one where every generated assistant
        # was demoted by _try_merge_assistant_rewrite (turn -> None). It also
        # drops a degenerate leaf whose response_message was None: such a node
        # keeps turn but has message=None, so it carries nothing to train on.
        generated_with_message = [n for n in generated_turns if n.message is not None]
        if not generated_with_message:
            continue

        last_finish = generated_with_message[-1].turn.finish_reason
        truncated = last_finish == "length"
        use_tool = any(
            bool((m.get("tool_calls"))) for m in sft_messages if isinstance(m, dict) and m.get("role") == "assistant"
        )
        ill_formed = any(n.turn.ill_formed for n in generated_with_message)

        # tools: caller-supplied schema wins; else first non-None on the chain.
        tools = session_tools
        if tools is None:
            for n in chain:
                t = n.metadata.get("tools") if isinstance(n.metadata, dict) else None
                if t is not None:
                    tools = t
                    break

        md = dict(extra_metadata or {})
        md["truncated"] = truncated
        md["use_tool"] = use_tool
        md["ill_formed"] = ill_formed
        md["session_id"] = sid
        if tools is not None:
            md["tools"] = tools

        s = Sample(
            index=base_sample.index,
            group_index=base_sample.group_index,
            rollout_id=base_sample.rollout_id if base_sample.rollout_id is not None else base_sample.index,
            prompt=sft_messages,
            response=_last_assistant_text(sft_messages),
            tokens=[],
            loss_mask=None,
            response_length=len(generated_with_message),
            reward=reward,
            status=Sample.Status.COMPLETED,
            metadata=md,
        )
        samples.append(s)
    return samples


def get_trajectory_messages(
    manager: Any,
    sid: str,
    *,
    base_sample: Sample,
    reward: float = 0.0,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Sample]:
    """Linearize ``manager``'s per-sid tree into message-level ``Sample`` objects
    and **consume** the session (the sid is popped, so a second call returns
    ``[]``).

    Deprecated for non-destructive use: prefer :func:`peek_trajectory_messages`
    (or ``BaseAdapter.export``, which peeks without dropping). Kept as the
    terminal-consume primitive the existing callers/tests rely on; exactly
    ``peek_trajectory_messages`` + pop the sid.
    """
    samples = peek_trajectory_messages(
        manager, sid, base_sample=base_sample, reward=reward, extra_metadata=extra_metadata
    )
    # idempotent consume, mirroring get_trajectory
    manager._trees.pop(sid, None)
    manager._turn_count.pop(sid, None)
    return samples


__all__ = ["get_trajectory_messages", "peek_trajectory_messages", "anthropic_wire_to_sft"]
