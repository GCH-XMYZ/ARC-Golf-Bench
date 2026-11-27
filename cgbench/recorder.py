"""Session recording layer — per-trial message and trace artifacts.

Rebuilds the full per-trial conversation history. Production runs keep unique
content in a disk-backed store and messages.json holds its manifest; trace
indices and replayed message values retain the legacy format.

Message shape (compatible with the legacy ``ChatMessage`` dump)::

    {"id": "<8-hex>", "role": ..., "content": str | [blocks],
     "source": None, "metadata": None, "internal": None, "perf_metrics": None}

Reasoning block shape (compatible with ``ContentReasoning`` dumps)::

    {"internal": None, "type": "reasoning", "reasoning": "...",
     "signature": None, "redacted": False, "reasoning_tokens": N}

The module is pure (no third-party imports) and offline-testable: feed
OpenAI or Anthropic stream samples, assert identical output structure.
"""

import json
import hashlib
import copy
import time
import uuid
from typing import Any, Dict, List, Optional

from .wire import tool_names

# ── Message / block constructors (pure) ──────────────────────────────────

_MESSAGE_KEYS = ("id", "content", "source", "metadata", "internal",
                 "perf_metrics", "role")


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def make_reasoning_block(reasoning: str, *, signature: Optional[str] = None,
                         redacted: bool = False,
                         tokens: Optional[int] = None) -> Dict[str, Any]:
    """Reasoning block in the recorded-format shape."""
    return {
        "internal": None, "type": "reasoning",
        "reasoning": reasoning or "",
        "signature": signature, "redacted": bool(redacted),
        "reasoning_tokens": int(tokens or 0),
    }


def make_text_block(text: str) -> Dict[str, Any]:
    return {"internal": None, "type": "text", "text": text, "refusal": None}


def make_tool_use_block(tool_id: str, name: str, tool_input: Any) -> Dict[str, Any]:
    return {"internal": None, "type": "tool_use", "id": tool_id,
            "name": name, "input": tool_input}


def tool_use_from_arguments(tool_id: str, name: str, arguments: str):
    """Invalid/truncated JSON is evidence, not a successfully parsed {}."""
    try:
        return make_tool_use_block(tool_id, name, json.loads(arguments or "{}"))
    except (ValueError, TypeError):
        block = make_tool_use_block(tool_id, name, None)
        block.update(raw_arguments=arguments, input_parse_error=True)
        return block


def make_message(role: str, content: Any) -> Dict[str, Any]:
    """Message dict with the legacy key set (extra keys default to None)."""
    return {"id": _new_id(), "content": content, "source": None,
            "metadata": None, "internal": None, "perf_metrics": None,
            "role": role}


def _attach_tool_calls_top_level(msg: Dict[str, Any]) -> None:
    """Recorded-format redundancy: assistant messages carrying tool_use
    blocks also expose ``tool_calls`` at the top level (as the legacy
    ``ChatMessage`` dump did), so downstream top-level readers keep
    working."""
    blocks = msg.get("content")
    if not isinstance(blocks, list):
        return
    tcs = [b for b in blocks
           if isinstance(b, dict) and b.get("type") == "tool_use"]
    if not tcs:
        return
    msg["tool_calls"] = [
        {"id": b.get("id") or "", "type": "function",
         "function": {"name": b.get("name") or "",
                      "arguments": b["raw_arguments"] if "raw_arguments" in b else json.dumps(
                          b.get("input") or {}, ensure_ascii=False)}}
        for b in tcs
    ]


# ── Controlled-parameter snapshot (the "no defaults" audit trail) ────────

#: Request-body keys captured on every turn's trace request event — the
#: controlled-parameter snapshot (register §G).  The recorder used to
#: keep only messages/system/tool names, so sampling parameters could
#: not be audited after a run.
_PARAM_KEYS = ("model", "max_tokens", "max_completion_tokens",
               "max_output_tokens", "temperature", "top_p", "thinking",
               "enable_thinking", "thinking_budget", "reasoning_effort",
               "reasoning", "do_sample", "tool_choice", "stream", "stop",
               # GPT / Responses-side controlled parameters (2026-10-11):
               # ``text`` carries verbosity (stripped by the policy for
               # the GPT family), ``store`` the data-retention pin, and
               # ``include`` the reasoning-carrier request — all three
               # are harness decisions on that route and belong in the
               # audit trail.
               "text", "store", "include", "output_config", "context_management",
               "truncation", "parallel_tool_calls")


def param_snapshot(body: Any) -> Dict[str, Any]:
    """Explicit controlled-parameter snapshot for the request event
    (pure).  Only keys PRESENT in the body are captured — an absent
    parameter stays visibly absent instead of being masked by a
    fabricated default (the register's whole point)."""
    if not isinstance(body, dict):
        return {}
    return {k: body[k] for k in _PARAM_KEYS if k in body}


# ── Dual-protocol reasoning normalization (pure) ─────────────────────────

def reasoning_from_openai(text: str, *, tokens: Optional[int] = None) -> Dict[str, Any]:
    """OpenAI-stream reasoning text → unified reasoning block."""
    return make_reasoning_block(text, tokens=tokens)


def reasoning_from_anthropic(text: str, *, signature: Optional[str] = None,
                             redacted: bool = False,
                             tokens: Optional[int] = None) -> Dict[str, Any]:
    """Anthropic ``thinking``/``redacted_thinking`` content → unified block."""
    return make_reasoning_block(text, signature=signature, redacted=redacted,
                                tokens=tokens)


# ── Request-message normalization (pure) ─────────────────────────────────

def normalize_request_message(m: Dict[str, Any], *, protocol: str) -> Dict[str, Any]:
    """Normalize a CLI-sent message into the recorded message shape.

    ``protocol`` is ``"anthropic"`` or ``"openai"`` — both carry
    ``role`` + ``content`` (str or block list); Anthropic blocks carry
    ``type`` names (``thinking``/``text``/``tool_use``/``tool_result``),
    OpenAI blocks are ``{"type": "text"|"tool_use"|"tool_result"}`` with
    the same field set.  Unknown block types are preserved verbatim
    (never dropped — the record must stay lossless).

    The recorded-format top-level redundancy is kept: ``tool`` messages
    carry ``tool_call_id`` + ``function`` (as the legacy dump did), so
    downstream scripts reading top-level fields keep working.
    """
    content = m.get("content")
    blocks: List[Any] = []
    if isinstance(content, str):
        blocks = content
    elif isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                blocks.append(b)
                continue
            btype = b.get("type")
            if btype == "thinking":
                # thinking_tokens extracted when the backend reports it
                # (deepseek's /anthropic echo does) — cross-agent CoT
                # token metadata must not be asymmetric with the
                # response side.
                blocks.append(reasoning_from_anthropic(
                    str(b.get("thinking") or ""),
                    signature=b.get("signature"),
                    tokens=b.get("thinking_tokens")))
            elif btype == "redacted_thinking":
                blocks.append(reasoning_from_anthropic(
                    str(b.get("data") or ""),
                    signature=b.get("signature"), redacted=True))
            elif btype == "reasoning":
                # OpenAI-style reasoning blocks in request history
                # (custom agents re-sending prior thinking) — normalized
                # to the recorded reasoning shape the same way Anthropic
                # thinking is.
                blocks.append(reasoning_from_openai(
                    str(b.get("reasoning") or "")))
            elif btype == "tool_result":
                # Keep the result as-is (content may be str or block list).
                blocks.append(b)
            elif btype == "text":
                blocks.append(b)
            else:
                # Unknown / future block — preserve verbatim.
                blocks.append(b)
    else:
        blocks = content  # non-str/list content (rare) preserved verbatim

    msg = make_message(m.get("role") or "user", blocks)
    if msg["role"] == "assistant":
        # Top-level ``reasoning_content`` (deepseek chat history carries
        # prior thinking this way) — prepended as a reasoning block so
        # the record stays lossless and shape-consistent.
        _rc = m.get("reasoning_content")
        if isinstance(_rc, str) and _rc:
            _content = msg["content"]
            if isinstance(_content, str):
                _content = [make_text_block(_content)] if _content else []
            elif not isinstance(_content, list):
                _content = []
            msg["content"] = [reasoning_from_openai(_rc)] + list(_content)
    # Recorded-format redundancy on tool messages (top-level fields).
    if msg["role"] == "tool":
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        fn = m.get("function")
        if isinstance(fn, dict):
            msg["function"] = fn
        elif isinstance(fn, str):
            msg["function"] = {"name": fn, "arguments": ""}
    return msg


def normalize_responses_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one OpenAI Responses-API ``input`` item into the
    recorded message shape (codex requests carry the conversation
    under ``input``, never ``messages`` — the old messages-only read
    silently recorded NOTHING on the request side of the Responses
    path, so user messages / tool results / instructions were all
    missing from messages.json for codex runs).

    Item shapes handled:
      {"type": "message", "role": "user"|"assistant"|"system",
       "content": str | [{type: "input_text"|"output_text"|"text"|...}]}
        — plain role-message objects without ``type`` are tolerated
          (the API accepts them);
      {"type": "function_call", "call_id", "name", "arguments"(JSON str)}
        — assistant message carrying a tool_use block (top-level
          ``tool_calls`` redundancy like the chat path);
      {"type": "function_call_output", "call_id", "output"(str)}
        — tool message with ``tool_call_id``;
      {"type": "custom_tool_call", "call_id", "name", "input"(str)}
        — code mode's freeform tool call: same assistant tool_use block
          as ``function_call``, but ``input`` is the tool's raw text
          (JavaScript for codex's ``exec``), not a JSON argument
          string — so it is NOT parsed, it is recorded verbatim
          (added 2026-10-11 for the OpenAI GPT route);
      {"type": "custom_tool_call_output", "call_id", "output"}
        — its tool-result counterpart;
      {"type": "reasoning", "summary": [{type: "summary_text", text}]}
        — assistant message with a reasoning block.

    Unknown item types are preserved verbatim (never dropped — the
    record must stay lossless, same rule as normalize_request_message).
    """
    itype = item.get("type")
    role = item.get("role")
    if itype in (None, "message") and role is not None:
        content = item.get("content")
        if isinstance(content, list):
            blocks: List[Any] = []
            for b in content:
                if not isinstance(b, dict):
                    blocks.append(b)
                    continue
                if b.get("type") in ("input_text", "output_text", "text"):
                    blocks.append({"internal": None, "type": "text",
                                   "text": b.get("text") or "",
                                   "refusal": None})
                else:
                    blocks.append(b)  # unknown block — verbatim
        else:
            blocks = content  # str / absent — preserved verbatim
        return make_message(role, blocks)
    if itype == "function_call":
        msg = make_message(
            "assistant",
            [tool_use_from_arguments(item.get("call_id") or "",
                                     item.get("name") or "", item.get("arguments") or "")])
        _attach_tool_calls_top_level(msg)
        return msg
    if itype == "custom_tool_call":
        # Code mode's freeform call — same tool_use block as
        # ``function_call``, but the payload is raw text, not JSON.
        msg = make_message(
            "assistant",
            [make_tool_use_block(item.get("call_id") or "",
                                 item.get("name") or "",
                                 item.get("input") or "")])
        _attach_tool_calls_top_level(msg)
        return msg
    if itype in ("function_call_output", "custom_tool_call_output"):
        msg = make_message("tool", item.get("output") or "")
        if item.get("call_id"):
            msg["tool_call_id"] = item["call_id"]
        return msg
    if itype == "reasoning":
        _sums = item.get("summary") or []
        _text = "".join(
            s.get("text") or "" for s in _sums
            if isinstance(s, dict) and s.get("type") == "summary_text")
        msg = make_message("assistant", [reasoning_from_openai(_text)])
        msg["metadata"] = {"wire_item": item}
        return msg
    # Unknown item type — preserve verbatim (lossless rule).
    return make_message(str(role or itype or "unknown"), [item])


# ── SSE stream aggregators (pure; used by the proxy) ─────────────────────

def _prompt_tokens(usage: Any) -> int:
    """Total prompt tokens from an Anthropic ``usage`` object.

    ``input_tokens`` alone is NOT the prompt: Anthropic — and every
    backend mirroring its shape (deepseek, glm, some relays) — excludes
    the cache counters from it, so a cached conversation reports a
    handful of tokens there and the rest under
    ``cache_read_input_tokens`` (deepseek: input_tokens=21 +
    cache_read=40064 for a 40085-token prompt).  Summing the three also
    matches the OpenAI path's ``prompt_tokens`` semantics (which INCLUDE
    cached tokens), keeping cross-agent token accounting comparable.

    Relays that report the count only in ``message_delta`` (some relays
    send ``message_start.usage.input_tokens = 0``) are covered because
    the same helper feeds both events — see
    :meth:`AnthropicStreamAggregator.on_event`.
    """
    if not isinstance(usage, dict):
        return 0
    total = 0
    for _key in ("input_tokens", "cache_creation_input_tokens",
                 "cache_read_input_tokens"):
        try:
            total += int(usage.get(_key) or 0)
        except (TypeError, ValueError):
            pass
    return total


class AnthropicStreamAggregator:
    """Aggregate an Anthropic SSE event stream into an assistant message.

    Feeds on parsed ``data: {...}`` JSON events (``message_start``,
    ``content_block_start`` / ``_delta`` / ``_stop``, ``message_delta``,
    ``message_stop``).  ``message()`` returns the recorded-format
    assistant message; ``usage`` carries input/output totals.
    """

    def __init__(self, model: str = "") -> None:
        self._model = model
        self._parts: List[Dict[str, Any]] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._cur_block: Optional[Dict[str, Any]] = None  # type + accumulated
        self._signature_events: List[Dict[str, Any]] = []
        #: Terminal stop reason ("end_turn" / "max_tokens" / "tool_use")
        #: — rides the response event so truncation becomes countable
        #: in postmortems (register §G).
        self.stop_reason: Optional[str] = None

    def on_event(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "message_start":
            usage = ((event.get("message") or {}).get("usage") or {})
            self._input_tokens = _prompt_tokens(usage)
        elif etype == "content_block_start":
            blk = event.get("content_block") or {}
            btype = blk.get("type")
            self._cur_block = {"type": btype, "text": "", "name": "",
                               "id": "", "input": "", "signature": None,
                               "redacted": False, "tokens": 0, "data": ""}
            if btype == "thinking":
                self._cur_block["text"] = blk.get("thinking") or ""
                self._cur_block["signature"] = blk.get("signature")
                self._cur_block["tokens"] = blk.get("thinking_tokens") or 0
            elif btype == "redacted_thinking":
                # Was silently dropped before — the response-side record
                # must keep redacted CoT like the request side
                # (normalize_request_message) does.
                self._cur_block["signature"] = blk.get("signature")
                self._cur_block["data"] = blk.get("data") or ""
            elif btype == "tool_use":
                self._cur_block["id"] = blk.get("id") or ""
                self._cur_block["name"] = blk.get("name") or ""
                if blk.get("input"):
                    self._cur_block["input"] = json.dumps(blk["input"], ensure_ascii=False)
            elif btype == "text":
                self._cur_block["text"] = blk.get("text") or ""
        elif etype == "content_block_delta":
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if self._cur_block is None:
                self._cur_block = {"type": "", "text": "", "name": "",
                                   "id": "", "input": "", "signature": None,
                                   "redacted": False, "tokens": 0, "data": ""}
            if dtype == "thinking_delta":
                self._cur_block["type"] = "thinking"
                self._cur_block["text"] += delta.get("thinking") or ""
            elif dtype == "redacted_thinking_delta":
                self._cur_block["type"] = "redacted_thinking"
                self._cur_block["data"] += delta.get("data") or ""
            elif dtype == "text_delta":
                self._cur_block["type"] = "text"
                self._cur_block["text"] += delta.get("text") or ""
            elif dtype == "input_json_delta":
                self._cur_block["type"] = "tool_use"
                self._cur_block["input"] += delta.get("partial_json") or ""
            elif dtype == "signature_delta":
                # Anthropic SDK semantics: signature_delta replaces the value;
                # it is not a text fragment. Keep every event for diagnostics.
                self._cur_block["signature"] = delta.get("signature") or ""
                self._signature_events.append(copy.deepcopy(event))
        elif etype == "content_block_stop":
            if self._cur_block is not None:
                self._flush_block()
        elif etype == "message_delta":
            _delta = event.get("delta") or {}
            if _delta.get("stop_reason"):
                self.stop_reason = _delta["stop_reason"]
            usage = ((event.get("usage") or {}))
            self._output_tokens = usage.get("output_tokens") or 0
            # message_delta's usage is cumulative, and on relays that
            # send 0 in message_start it is the ONLY carrier of the
            # input count (observed with claude-code behind a relay: the
            # run recorded input_tokens=3 for a ~25M-token conversation
            # because only message_start was read).  A delta with no
            # input fields leaves the start value untouched.
            _prompt = _prompt_tokens(usage)
            if _prompt:
                self._input_tokens = _prompt

    def _flush_block(self) -> None:
        blk = self._cur_block
        btype = blk.get("type") or ""
        if btype == "thinking":
            self._parts.append(reasoning_from_anthropic(
                blk.get("text") or "", signature=blk.get("signature"),
                redacted=blk.get("redacted", False), tokens=blk.get("tokens")))
        elif btype == "redacted_thinking":
            self._parts.append(reasoning_from_anthropic(
                blk.get("data") or "", signature=blk.get("signature"),
                redacted=True))
        elif btype == "text":
            if blk.get("text"):
                self._parts.append(make_text_block(blk.get("text") or ""))
        elif btype == "tool_use":
            self._parts.append(tool_use_from_arguments(
                blk.get("id") or "", blk.get("name") or "", blk.get("input") or ""))
        self._cur_block = None

    def message(self) -> Dict[str, Any]:
        if self._cur_block is not None:
            self._flush_block()
        msg = make_message("assistant", self._parts)
        if self._signature_events:
            msg['metadata'] = {'signature_events': copy.deepcopy(self._signature_events)}
        _attach_tool_calls_top_level(msg)
        return msg

    @property
    def input_tokens(self) -> int:
        return self._input_tokens

    @property
    def output_tokens(self) -> int:
        return self._output_tokens

    def on_nonstream(self, body: Dict[str, Any]) -> None:
        """Feed a non-streaming Messages response body (``stream:
        false`` — custom agents) so recording + usage accounting work
        for non-SSE requests.  The body is the full message object:
        ``content`` blocks + ``usage``."""
        self.stop_reason = body.get("stop_reason") or self.stop_reason
        usage = body.get("usage") or {}
        self._input_tokens = _prompt_tokens(usage)
        self._output_tokens = usage.get("output_tokens") or 0
        for blk in body.get("content") or []:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "thinking":
                self._parts.append(reasoning_from_anthropic(
                    str(blk.get("thinking") or ""),
                    signature=blk.get("signature"),
                    tokens=blk.get("thinking_tokens")))
            elif btype == "redacted_thinking":
                self._parts.append(reasoning_from_anthropic(
                    str(blk.get("data") or ""),
                    signature=blk.get("signature"), redacted=True))
            elif btype == "text":
                if blk.get("text"):
                    self._parts.append(
                        make_text_block(str(blk.get("text") or "")))
            elif btype == "tool_use":
                self._parts.append(make_tool_use_block(
                    str(blk.get("id") or ""), str(blk.get("name") or ""),
                    blk.get("input") or {}))


class OpenAIResponsesStreamAggregator:
    """Aggregate OpenAI Responses-API SSE into an assistant message.

    Event shapes observed at api.deepseek.com/openai/v1/responses: the
    stream carries standard Responses events —
    ``response.reasoning_text.delta`` / ``response.output_text.delta``
    deltas, ``response.function_call_arguments.delta`` argument chunks
    (``response.output_item.added/done`` carry the call id/name), and
    the final ``response.completed`` with
    ``response.usage.{input_tokens, output_tokens}``.

    The chat-style ``choices[0].delta`` / ``usage.prompt_tokens`` never
    appear in these streams, so the chat aggregator silently yields
    ZERO usage and an empty message — the budget gate never trips and
    trace.json/messages.json come out blank (observed: codex + deepseek
    ran past its token budget untouched).

    Two more shapes were added 2026-10-11 for the OpenAI GPT route,
    both measured against api.openai.com with codex's actual requests:

      * CODE MODE.  For GPT-family names codex switches its toolset to
        a single freeform ``exec`` custom tool, and the model's call
        arrives as ``response.custom_tool_call_input.delta`` /
        ``.done`` with the payload key ``input`` on an item of type
        ``custom_tool_call`` — NEVER as ``…function_call_arguments…``
        on a ``function_call`` item.  Handling only the function-call
        shape silently dropped every tool call from the response side
        of messages.json on that route.
      * REASONING SUMMARIES.  Reasoning arrives on
        ``response.reasoning_summary_text.delta`` when the request asks
        for ``reasoning.summary`` (raw reasoning text is not
        retrievable — the API rejects ``include: ["reasoning_text"]``),
        so both channels are aggregated into the same reasoning block.
    """

    def __init__(self) -> None:
        self._reasoning_parts: List[str] = []
        self._reasoning_segments = {}
        self._reasoning_items = {}
        self._reasoning_order = {}
        self._compaction_items = []
        self._text_parts: List[str] = []
        #: tool slots keyed by item id (stable across delta events).
        self._tool_calls: Dict[str, Dict[str, Any]] = {}
        #: Terminal status / incomplete reason ("completed" /
        #: incomplete_details.reason) — rides the response event so
        #: max_output_tokens truncation becomes countable (register §G).
        self.stop_reason: Optional[str] = None
        self._input_tokens = 0
        self._output_tokens = 0
        #: Best-effort reasoning token count from the terminal usage
        #: (backends that do not report it leave 0).
        self._reasoning_tokens = 0
        self._output_text_done = {}
        self._terminal_output_text = None

    def _reasoning_key(self, item_id, output_index=None):
        key = str(item_id or (f"@output:{output_index}" if output_index is not None else ""))
        if key not in self._reasoning_order:
            self._reasoning_order[key] = output_index
        elif output_index is not None:
            self._reasoning_order[key] = output_index
        return key

    def _store_reasoning_item(self, item, output_index=None):
        key = self._reasoning_key(item.get("id"), output_index)
        self._reasoning_items[key] = dict(item)
        for channel, field, typename in (("summary", "summary", "summary_text"),
                                         ("raw", "content", "reasoning_text")):
            for index, part in enumerate(item.get(field) or []):
                if isinstance(part, dict) and part.get("type") == typename:
                    self._reasoning_segments[(key, channel, index)] = part.get("text") or ""

    def on_chunk(self, chunk: Dict[str, Any]) -> None:
        ev = chunk.get("type") or ""
        if ev in ("response.reasoning_text.delta", "response.reasoning_text.done",
                  "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done"):
            channel = "summary" if "summary" in ev else "raw"
            index = chunk.get("summary_index", chunk.get("content_index", 0))
            key = (self._reasoning_key(chunk.get("item_id"), chunk.get("output_index")), channel, index)
            value = chunk.get("text" if ev.endswith(".done") else "delta")
            if isinstance(value, str):
                self._reasoning_segments[key] = (value if ev.endswith(".done") else
                                                self._reasoning_segments.get(key, "") + value)
        elif ev == "response.output_text.delta":
            d = chunk.get("delta")
            if isinstance(d, str) and d:
                self._text_parts.append(d)
        elif ev == "response.output_text.done":
            text = chunk.get("text")
            if isinstance(text, str):
                self._output_text_done[(str(chunk.get("item_id") or ""),
                                        chunk.get("content_index", 0))] = text
        elif ev == "response.function_call_arguments.delta":
            d = chunk.get("delta")
            if isinstance(d, str) and d:
                slot = self._tool_calls.setdefault(
                    str(chunk.get("item_id") or ""), {})
                slot["arguments"] = slot.get("arguments", "") + d
        elif ev == "response.custom_tool_call_input.delta":
            # Code mode (2026-10-11): a custom tool's input streams on
            # its OWN event with the payload key ``delta`` — the
            # function-call event name above never appears for it.
            d = chunk.get("delta")
            if isinstance(d, str) and d:
                slot = self._tool_calls.setdefault(
                    str(chunk.get("item_id") or ""), {})
                slot["arguments"] = slot.get("arguments", "") + d
        elif ev == "response.custom_tool_call_input.done":
            # Terminal counterpart; carries the full ``input`` (the
            # delta stream is not guaranteed complete — e.g. a
            # truncated relay).
            d = chunk.get("input")
            if isinstance(d, str) and d:
                self._tool_calls.setdefault(
                    str(chunk.get("item_id") or ""), {})["arguments"] = d
        elif ev in ("response.output_item.added",
                    "response.output_item.done"):
            item = chunk.get("item") or {}
            if item.get("type") == "reasoning":
                self._store_reasoning_item(item, chunk.get("output_index"))
            elif item.get("type") == "message" and ev == "response.output_item.done":
                for index, part in enumerate(item.get("content") or []):
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        self._output_text_done[(str(item.get("id") or ""), index)] = str(part.get("text") or "")
            elif item.get("type") == "compaction":
                self._compaction_items = [item]
            elif item.get("type") == "function_call":
                key = str(item.get("id") or item.get("call_id") or "")
                slot = self._tool_calls.setdefault(key, {})
                slot["id"] = item.get("call_id") or item.get("id") or ""
                slot["name"] = item.get("name") or ""
                if item.get("arguments"):
                    # ``done`` has the full arguments (not always streamed)
                    slot["arguments"] = item["arguments"]
            elif item.get("type") == "custom_tool_call":
                # Code mode's tool call.  Same slot shape as
                # ``function_call`` but the payload key is ``input``
                # (freeform text — codex's ``exec`` takes JavaScript,
                # not a JSON argument object), and the identifier is
                # ``call_id`` (``id`` is the item id, ``ctc_…``; the
                # two differ and the delta events key on the ITEM id,
                # so the slot is keyed by id when present and the
                # call_id is recorded separately — see message()).
                key = str(item.get("id") or item.get("call_id") or "")
                slot = self._tool_calls.setdefault(key, {})
                slot["id"] = item.get("call_id") or item.get("id") or ""
                slot["name"] = item.get("name") or ""
                slot["raw_input"] = True
                if item.get("input"):
                    slot["arguments"] = item["input"]
        elif ev in ("response.completed", "response.incomplete",
                    "response.failed"):
            _resp = chunk.get("response") or {}
            terminal_text = []
            for output_index, item in enumerate(_resp.get("output") or []):
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    self._store_reasoning_item(item, output_index)
                elif isinstance(item, dict) and item.get("type") == "compaction":
                    if item not in self._compaction_items:
                        self._compaction_items.append(copy.deepcopy(item))
                elif isinstance(item, dict) and item.get("type") == "message":
                    terminal_text.extend(str(part.get("text") or "") for part in item.get("content") or []
                        if isinstance(part, dict) and part.get("type") == "output_text")
            # A complete terminal payload is authoritative, including when the
            # provider omitted text deltas or only a prefix reached us.
            if any(terminal_text):
                self._terminal_output_text = terminal_text
            if ev == "response.incomplete":
                self.stop_reason = ((_resp.get("incomplete_details")
                                     or {}).get("reason") or "incomplete")
            else:
                self.stop_reason = _resp.get("status") or ev.split(".")[-1]
            # usage rides on ALL terminal events: a stream that ends
            # max_output_tokens-hit (incomplete) or errored still
            # carries its usage trailer — skipping it undercounted the
            # cap gate and the progress-curve x-axis on the codex path.
            # The message CONTENT of incomplete/failed streams is
            # already collected by the delta events (nothing extra to
            # aggregate here).
            usage = (chunk.get("response") or {}).get("usage")
            if isinstance(usage, dict):
                self._input_tokens = usage.get("input_tokens") or 0
                self._output_tokens = usage.get("output_tokens") or 0
                # Real endpoints nest the reasoning count in
                # ``output_tokens_details.reasoning_tokens`` (verified on
                # both GLM and Qwen responses routes); a top-level
                # ``reasoning_tokens`` is kept for other relays.
                _det = usage.get("output_tokens_details") or {}
                _rt = (usage.get("reasoning_tokens")
                       or _det.get("reasoning_tokens"))
                if _rt:
                    self._reasoning_tokens = _rt

    def message(self) -> Dict[str, Any]:
        parts: List[Dict[str, Any]] = []
        # Select a channel per item: one raw item must not suppress a different
        # summary-only item. Sort parts by protocol index, not delta arrival.
        keys = list(self._reasoning_order)
        insertion = {key: index for index, key in enumerate(keys)}
        keys.sort(key=lambda key: (self._reasoning_order[key]
                  if self._reasoning_order[key] is not None else insertion[key], insertion[key]))
        segments = []
        for key in keys:
            channels = {}
            for channel, name in (("raw", "reasoning_text"), ("summary", "reasoning_summary_text")):
                parts_for_channel = sorted((k[2], value) for k, value in self._reasoning_segments.items()
                                           if k[0] == key and k[1] == channel)
                channels[name] = "".join(value for _, value in parts_for_channel)
            selected = "reasoning_text" if channels["reasoning_text"] else "reasoning_summary_text"
            segments.append({"item_id": key, "output_index": self._reasoning_order[key],
                             "channels": channels, "selected_channel": selected,
                             "text": channels[selected]})
        raw_text = "".join(s["channels"]["reasoning_text"] for s in segments)
        summary_text = "".join(s["channels"]["reasoning_summary_text"] for s in segments)
        reasoning_text = "".join(s["text"] for s in segments) or "".join(self._reasoning_parts)
        if reasoning_text:
            parts.append(reasoning_from_openai(reasoning_text, tokens=self._reasoning_tokens))
        text = ("".join(self._terminal_output_text) if self._terminal_output_text is not None
                else "".join(self._text_parts) or "".join(self._output_text_done.values()))
        if text:
            parts.append(make_text_block(text))
        for slot in self._tool_calls.values():
            if not slot.get("name"):
                continue  # slot seen only in deltas — no added/done event
            if slot.get("raw_input"):
                # Freeform (custom-tool) call — the payload is not JSON,
                # it is the tool's raw input text (codex code mode's
                # ``exec`` receives JavaScript).  ``json.loads`` would
                # fail on it and the ``{}`` fallback would silently
                # erase the call, so the text is recorded verbatim.
                tool_input: Any = slot.get("arguments") or ""
            else:
                parts.append(tool_use_from_arguments(slot.get("id") or "",
                    slot.get("name") or "", slot.get("arguments") or ""))
                continue
            parts.append(make_tool_use_block(slot.get("id") or "", slot.get("name") or "", tool_input))
        msg = make_message("assistant", parts)
        metadata = {}
        if reasoning_text:
            selected_channels = {s["selected_channel"] for s in segments if s["text"]}
            metadata["reasoning_text_channel"] = (next(iter(selected_channels))
                if len(selected_channels) == 1 else "mixed")
            metadata["reasoning_channels"] = {
                "reasoning_text": raw_text, "reasoning_summary_text": summary_text}
        if segments:
            metadata["reasoning_segments"] = segments
        if self._reasoning_items:
            metadata["reasoning_items"] = list(self._reasoning_items.values())
        if self._compaction_items:
            metadata["compaction_items"] = self._compaction_items
        if metadata:
            msg["metadata"] = metadata
        _attach_tool_calls_top_level(msg)
        return msg

    @property
    def input_tokens(self) -> int:
        return self._input_tokens

    @property
    def output_tokens(self) -> int:
        return self._output_tokens

    def on_nonstream(self, body: Dict[str, Any]) -> None:
        """Feed a non-streaming Responses body (``stream: false``) so
        recording + usage accounting work for non-SSE requests.  The
        body carries ``output`` items (message / reasoning /
        function_call) and ``usage``."""
        self.stop_reason = ((body.get("incomplete_details") or {}).get("reason")
                            or body.get("status") or self.stop_reason)
        usage = body.get("usage") or {}
        self._input_tokens = usage.get("input_tokens") or 0
        self._output_tokens = usage.get("output_tokens") or 0
        _det = usage.get("output_tokens_details") or {}
        _rt = usage.get("reasoning_tokens") or _det.get("reasoning_tokens")
        if _rt:
            self._reasoning_tokens = _rt
        for output_index, item in enumerate(body.get("output") or []):
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                for b in item.get("content") or []:
                    if isinstance(b, dict) \
                            and b.get("type") == "output_text" \
                            and b.get("text"):
                        self._text_parts.append(str(b.get("text") or ""))
            elif itype == "reasoning":
                self._store_reasoning_item(item, output_index)
            elif itype == "compaction":
                self._compaction_items.append(item)
            elif itype == "function_call":
                key = str(item.get("id") or item.get("call_id") or "")
                slot = self._tool_calls.setdefault(key, {})
                slot["id"] = item.get("call_id") or item.get("id") or ""
                slot["name"] = item.get("name") or ""
                if item.get("arguments"):
                    slot["arguments"] = item["arguments"]
            elif itype == "custom_tool_call":
                # Code mode's freeform tool call (see on_chunk) — the
                # non-stream body carries the same item shape.
                key = str(item.get("id") or item.get("call_id") or "")
                slot = self._tool_calls.setdefault(key, {})
                slot["id"] = item.get("call_id") or item.get("id") or ""
                slot["name"] = item.get("name") or ""
                slot["raw_input"] = True
                if item.get("input"):
                    slot["arguments"] = item["input"]


# ── Per-trial recorder ───────────────────────────────────────────────────

def iter_request_messages(body, protocol):
    """Normalize one incoming history without retaining a second full list."""
    if protocol == 'openai-responses':
        system = body.get('instructions')
        if isinstance(system, str) and system:
            yield make_message('system', system)
        items = body.get('input')
        if isinstance(items, str):
            yield make_message('user', items)
        elif isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    yield normalize_responses_item(item)
    else:
        system = body.get('system')
        if isinstance(system, str) and system:
            yield make_message('system', system)
        elif isinstance(system, list) and system:
            yield make_message('system', [make_text_block(str(b.get('text') or ''))
                if isinstance(b, dict) and b.get('type') == 'text' else b for b in system])
        for message in body.get('messages') or []:
            if isinstance(message, dict):
                yield normalize_request_message(message, protocol=protocol)


class TrialRecorder:
    """Rebuilds the full conversation history for one trial.

    The proxy feeds request messages (every turn the CLI sends) and
    response messages (aggregated model replies); ``messages()`` /
    ``trace()`` emit the recorded-format artifacts.
    """

    def __init__(self, *, framework: str, trial_id: str,
                 model_name: str = "", environment: str = "docker",
                 max_steps: int = 100, artifact_dir=None) -> None:
        self._framework = framework
        self._trial_id = trial_id
        self._model_name = model_name
        self._environment = environment
        self._max_steps = max_steps
        if artifact_dir is None:
            self._messages = []
        else:
            from .message_store import MessageStore
            self._messages = MessageStore(artifact_dir)
        self._events: List[Dict[str, Any]] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._step = 0
        #: ts of the current turn's request (set by begin_turn) — the
        #: response event's latency anchor.
        self._last_request_ts: Optional[float] = None
        self._last_request_mono: Optional[float] = None
        #: True between begin_turn and record_response — response events
        #: are only emitted for real request→response turns (the
        #: synthetic cap-grace turn records the message but no event).
        self._turn_open = False
        self._attempts: List[Dict[str, Any]] = []
        self._current_attempt = None
        self._unquantified_outputs = 0
        self._recording_failures = 0
        self._wire_attempts = []
        self._unknown_wires = set()

    def unknown_wire_output(self, wire_id):
        self._unknown_wires.add(wire_id)
        if self._current_attempt is not None:
            self._current_attempt['uncertainty_recorded'] = True

    def recording_failed(self):
        self._recording_failures += 1

    def record_attempt(self, body, *, protocol, path):
        """Record arrival independently of the one admitted model turn."""
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        attempt = {"request_id": uuid.uuid4().hex, "received_at": time.time(),
            "received_monotonic": time.monotonic(), "protocol": protocol,
            "path": path, "disposition": "queued", "forwarded": False,
            "received_json_bytes": len(raw),
            "received_json_sha256": hashlib.sha256(raw).hexdigest(),
            "received_params": copy.deepcopy(param_snapshot(body))}
        self._attempts.append(attempt)
        return attempt

    def admit_attempt(self, attempt):
        if attempt is not None:
            attempt.update(admitted_at=time.time(), queue_wait_ms=round(
                (time.monotonic()-attempt["received_monotonic"])*1000, 3))

    def block_attempt(self, attempt, body, *, protocol, reason):
        """Preserve unsent history without opening a synthetic model turn."""
        if attempt is None:
            return
        start = len(self._messages)
        self._messages.extend(iter_request_messages(body, protocol))
        attempt.update(disposition=reason, forwarded=False, finished_at=time.time(),
                       request_message_range=[start, len(self._messages)])
        self._checkpoint()

    def finish_attempt(self, attempt, **fields):
        if attempt is not None:
            attempt.update(fields, finished_at=time.time())
            attempt["disposition"] = ("cancelled" if fields.get("cancelled") else
                "finished" if fields.get("transport_complete") else "incomplete_or_http_error")
            if self._current_attempt is attempt:
                if (self._turn_open and not attempt.get('uncertainty_recorded')
                        and not attempt.get('wire_output_resolved')
                        and (fields.get("cancelled") or fields.get("transport_complete") is False)):
                    self._unquantified_outputs += 1
                self._turn_open = False

    @staticmethod
    def make_message_for_text(text: str) -> Dict[str, Any]:
        """Assistant message carrying a single text block (used for the
        synthetic budget-grace turn)."""
        return make_message("assistant", [make_text_block(text)])

    # ── Request side (CLI → proxy) ──────────────────────────────────
    def record_request(self, body: Dict[str, Any], *,
                       protocol: str,
                       stripped_tools: Optional[List[str]] = None) -> None:
        """Snapshot the messages the CLI sent this turn.

        ``protocol="openai-responses"`` (codex) reads the conversation
        from ``input`` — the Responses wire carries NO ``messages`` key
        (the messages-only read silently recorded nothing on the
        request side of the codex path).  ``input`` may also be a bare
        string (simple prompt).

        The request's SYSTEM layer is recorded too — the Anthropic/
        OpenAI ``system`` field and the Responses ``instructions``
        field carry the task instruction / system prompt, which never
        appear in ``messages``; per-turn toolset visibility (visible
        tools + architecture-stripped tool names) lands on the turn's
        trace request event.  The turn's controlled-parameter snapshot
        (``params``) also lands there — ``param_policy`` pins those
        values BEFORE this call, so the snapshot is what the MODEL
        receives (register §G, the "no defaults" audit trail).
        """
        if not isinstance(body, dict):
            return  # malformed client — never crash the record path
        start_index = len(self._messages)
        self._messages.extend(iter_request_messages(body, protocol))
        # Per-turn toolset visibility: what the model actually saw
        # (post-strip) + what the architecture layer removed (pre-strip
        # evidence) — both on the request event.
        # ORDERING CONTRACT: the bridge handler must call begin_turn()
        # BEFORE record_request() so the tools land on the current
        # turn's request event; if a future caller records without an
        # open turn, the tools are silently skipped (debug-only — the
        # message history below is still recorded losslessly).
        if self._events and self._events[-1].get("action") == "request":
            _ev = self._events[-1]
            _params = param_snapshot(body)
            if _params:
                _ev["params"] = _params
            _ev["protocol"] = protocol
            _ev["request_message_range"] = [start_index, len(self._messages)]
            _ev["request_json_bytes"] = len(json.dumps(body).encode("utf-8"))
            _names = tool_names(body)
            if _names:
                _ev["tools"] = _names
            if stripped_tools:
                _ev["stripped_tools"] = list(stripped_tools)
        self._checkpoint()

    # ── Response side (proxy ← backend) ─────────────────────────────
    def record_response(self, message: Dict[str, Any], *,
                        input_tokens: int = 0, output_tokens: int = 0,
                        emit_event: bool = True,
                        stop_reason: Optional[str] = None) -> None:
        """Append the aggregated assistant message for this turn.

        When a turn is open (begin_turn was called and no response was
        recorded yet), also append the turn's response EVENT with its
        usage and latency — trace.json then carries the per-step
        token/latency data README documents.  The synthetic cap-grace
        turn (recorded without begin_turn) gets the message only, no
        event — there is no request to pair it with.
        ``emit_event=False`` suppresses the response event even with a
        turn open (the cap-grace synthesis: pairing the synthetic turn
        with a dangling half-open request would fabricate a response
        event with 0/0 tokens).
        """
        self._messages.append(message)
        if self._turn_open and emit_event:
            event = {
                "step": self._step,
                "ts": time.time(),
                "action": "response",
                "stop_reason": stop_reason,
                "tokens": {"input_tokens": int(input_tokens or 0),
                           "output_tokens": int(output_tokens or 0)},
                "latency_ms": round(
                    (time.monotonic() - self._last_request_mono) * 1000, 1)
                    if self._last_request_mono is not None else None,
                "response_message_index": len(self._messages) - 1,
            }
            if message.get("perf_metrics"):
                event["timing"] = message["perf_metrics"]
            observation = (message.get("metadata") or {}).get("wire_observation")
            if observation is not None:
                event["wire_observation"] = observation
                if not observation.get("output_usage_complete", False):
                    self._unquantified_outputs += 1
            self._events.append(event)
            self._turn_open = False
        self._checkpoint()

    def add_usage(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self._input_tokens += int(input_tokens or 0)
        self._output_tokens += int(output_tokens or 0)

    def begin_turn(self, *, kind: str = "generation", attempt=None) -> None:
        self._step += 1
        self._last_request_ts = time.time()
        self._last_request_mono = time.monotonic()
        self._events.append({"step": self._step,
                             "ts": self._last_request_ts,
                             "action": "request", "request_kind": kind})
        self._turn_open = True
        self._current_attempt = attempt
        if attempt is not None:
            attempt.update(forwarded=True, disposition="forwarding",
                           dispatched_at=time.time(), step=self._step)
            self._events[-1].update(request_id=attempt["request_id"],
                received_at=attempt["received_at"], queue_wait_ms=attempt.get("queue_wait_ms", 0))

    # ── Output ──────────────────────────────────────────────────────
    def messages(self):
        if hasattr(self._messages, 'checkpoint'):
            from .message_store import MessageReader
            return MessageReader(self._messages.folder, self._messages.checkpoint())
        return self._messages

    def _checkpoint(self):
        if hasattr(self._messages, 'checkpoint'):
            from .artifacts import atomic_json
            self._messages.checkpoint()
            try:
                atomic_json(self._messages.folder / 'trace.json', self.trace())
            except Exception:
                self.recording_failed()
                raise

    def artifact_messages(self):
        """Small manifest in production; legacy in-memory API remains supported."""
        if hasattr(self._messages, 'checkpoint'):
            return self._messages.checkpoint()
        return self._messages

    def trace(self) -> Dict[str, Any]:
        """Recorded-format trace dict (keys match the old AgentTrace dump)."""
        return {
            "framework": self._framework,
            "strategy": self._framework,
            "environment": self._environment,
            "max_steps": self._max_steps,
            "trial_id": self._trial_id,
            "total_usage": {"input_tokens": self._input_tokens,
                            "output_tokens": self._output_tokens,
                            "total_tokens": self._input_tokens + self._output_tokens},
            "events": self._events,
            "request_attempts": self._attempts,
            "wire_attempts": self._wire_attempts,
            "recording_failures": self._recording_failures + getattr(self._messages, 'failures', 0),
            "usage_observation": {
                "output_tokens_complete": self._unquantified_outputs == 0 and not self._unknown_wires,
                "unquantified_output_responses": self._unquantified_outputs,
                "unquantified_wire_attempts": len(self._unknown_wires),
                "output_tokens_semantics": "reported_lower_bound" if self._unquantified_outputs or self._unknown_wires else "reported",
            },
        }
