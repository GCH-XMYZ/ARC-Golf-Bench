"""Pure helpers for walking bridge request bodies (shared).

Subagents and web lookups are DISABLED at the wire: spawn-tool and
web-tool DEFINITIONS are stripped from every request of any protocol
(see :func:`strip_spawn_tools` below — the bridge handlers call it on
each request).  Both wire shapes are covered: named tools AND
type-shaped provider-executed built-ins (``{"type": "web_search", ...}``
— verified executed by both GLM and Qwen, 2026-10-05; verified on
OpenAI too, 2026-10-11, where the same declaration moved input tokens
19 → 8411).  Every NESTING LEVEL is covered as well — the top-level
``tools`` array, codex code-mode's ``additional_tools`` input item
(which is what a GPT-family model name produces) and the ``namespace``
wrapper codex 0.150.1 adds around it (see :func:`_iter_tool_defs`).
This leaf module imports only config (itself a leaf), so the dependency
graph stays acyclic.

It also carries the per-call output cap injection for the Responses
route (:func:`ensure_max_output_tokens` — codex sends no
``max_output_tokens``, so without it the BACKEND default decides).
"""

from typing import Dict, Optional

from .config import (_DISABLED_TOOL_TYPE_PREFIXES, _DISABLED_TOOL_TYPES,
                     _DISABLED_TOOLS)


def _tool_type_disabled(tt: Optional[str]) -> bool:
    """True when a tool definition's ``type`` names a disabled
    provider-executed capability — either the exact ``_DISABLED_TOOL_TYPES``
    set or a ``_DISABLED_TOOL_TYPE_PREFIXES`` prefix (vendors version
    search types by date, e.g. ``web_search_20260209``; measured
    2026-10-06: DeepSeek's ``/anthropic`` route executes exactly such a
    type server-side).  Shared by the strip and the evidence recorder so
    the two can never diverge."""
    if not isinstance(tt, str):
        return False
    if tt in _DISABLED_TOOL_TYPES:
        return True
    return any(tt.startswith(p) for p in _DISABLED_TOOL_TYPE_PREFIXES)


def _tool_name(t: Dict) -> Optional[str]:
    """The tool definition's name across the two wire shapes.

    Anthropic: ``{"name": ...}``; OpenAI chat / Responses:
    ``{"function": {"name": ...}}``.
    """
    name = t.get("name")
    if isinstance(name, str):
        return name
    fn = t.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return None


def _tool_type(t: Dict) -> Optional[str]:
    """The tool definition's ``type`` (OpenAI shapes only — Anthropic
    tools carry no ``type``).  A provider-executed built-in
    (``web_search`` / ``code_interpreter`` / …) has a type but NO name,
    so this is the only handle the strip has on it."""
    tt = t.get("type")
    return tt if isinstance(tt, str) else None


def _is_disabled_tool(t: Dict) -> bool:
    """True when the definition is disabled by NAME (the classic list)
    or by TYPE (provider-executed built-ins, incl. versioned search
    types — see :func:`_tool_type_disabled`)."""
    if _tool_name(t) in _DISABLED_TOOLS:
        return True
    return _tool_type_disabled(_tool_type(t))


def _iter_tool_defs(node):
    """Yield every tool DEFINITION dict under *node*, depth-first — the
    one enumeration the inventory (``tool_names``), the strip evidence
    (``stripped_tool_names``) and :func:`strip_spawn_tools`' recursion
    all mirror, so the readers and the strip stay in step.

    **Three nesting levels exist**, and the deeper two were measured
    blind spots (2026-10-11) — a strip that reads only a top-level
    ``tools`` array silently skips them:

      1. the top-level ``tools`` array (the classic wire shape);
      2. codex **code mode** declares its toolset inside an ``input``
         item instead —
         ``{"type": "additional_tools", "role": "developer",
         "tools": [...]}`` (codex 0.145.0 with a GPT-family model name
         captures with NO top-level ``tools`` key at all, and ``role``
         is required by the API);
      3. codex 0.150.1 — the version the image pins — wraps the set one
         level deeper again, inside a ``namespace`` tool:
         ``{"type": "namespace", "name": "functions", "tools": [...]}``.

    Level 2 is defence in depth rather than a closed hole — measured: a
    ``web_search`` declared there is NOT executed server-side (input
    tokens stayed at the no-tool control level, ~23 vs 8411 for the
    top-level form).  The codex launch pin ``runners.CODEX_WEB_SEARCH``
    and the never-enabled multi-agent feature remain the first line.

    Recursion is unconditional on a ``tools`` key being present, so a
    future wrapper shape is covered without a new branch; a plain
    function/custom tool carries no ``tools`` key and terminates
    immediately.
    """
    if not isinstance(node, dict):
        return
    lst = node.get("tools")
    if isinstance(lst, list):
        for t in lst:
            if isinstance(t, dict):
                yield t
                yield from _iter_tool_defs(t)      # namespace wrappers
    inp = node.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) \
                    and item.get("type") == "additional_tools":
                yield from _iter_tool_defs(item)


def tool_names(body) -> list:
    """Names of the tool definitions in a request body, across the wire
    shapes (Anthropic ``{"name": ...}``; OpenAI chat / Responses
    ``{"type": "function", "function": {"name": ...}}``) and every
    nesting level (see :func:`_iter_tool_defs`).  Non-dict bodies yield
    [] (malformed clients must not crash the caller)."""
    if not isinstance(body, dict):
        return []
    names = []
    for t in _iter_tool_defs(body):
        if isinstance(t, dict):
            n = _tool_name(t)
            if n:
                names.append(n)
    return names


def _tool_ident(t: Dict) -> Optional[str]:
    """How one tool definition is named in the strip evidence: its name,
    or ``type:<type>`` for a nameless provider-executed built-in (the
    wire carries no name for those, so the type is the only handle)."""
    n = _tool_name(t)
    if n:
        return n
    tt = _tool_type(t)
    return f"type:{tt}" if tt else None


def _strip_container(node, removed: list):
    """``(new_node, changed)`` — remove disabled tool definitions from
    every tool list *node* holds, recursing into wrappers, and append
    each removed definition's identifier to *removed*.

    **One traversal produces both the rewritten body and the evidence
    list**, which is what makes them incapable of disagreeing: the
    identifiers in *removed* are exactly the definitions this function
    did not keep.  The previous shape (an inventory walk plus a
    separate filter) reported only DEFINITIONS whose own name/type was
    on the deny list, so it under-reported whenever a *wrapper* was
    removed — and wrappers on the deny list are real: codex 0.150.1
    wraps its multi-agent set as ``{"type": "namespace",
    "name": "multi_agent_v1", "tools": [close_agent, resume_agent,
    send_input, spawn_agent, wait_agent]}`` (present in
    ``captures/obs_codex/requests.jsonl``), where dropping the wrapper
    also removes ``send_input`` / ``wait_agent`` — neither of which is
    on the deny list itself.

    A disabled definition is dropped whole and never recursed into:
    ``_record_subtree`` collects its descendants for the evidence
    instead, which is the same set of definitions, reached for
    reporting rather than for filtering.
    """
    changed = False
    new_tools = None
    lst = node.get("tools")
    if isinstance(lst, list):
        kept = []
        for t in lst:
            if not isinstance(t, dict):
                kept.append(t)
                continue
            if _is_disabled_tool(t):
                # Record the subtree, not just the head: everything under
                # a removed wrapper goes with it, so everything under it
                # is part of the evidence.
                _record_subtree(t, removed)
                changed = True
                continue
            if isinstance(t.get("tools"), list):
                new_t, sub_changed = _strip_container(t, removed)
                if sub_changed:
                    t = new_t
                    changed = True
            kept.append(t)
        if changed:
            new_tools = kept
    new_input = None
    inp = node.get("input")
    if isinstance(inp, list):
        items = []
        input_changed = False
        for item in inp:
            if isinstance(item, dict) \
                    and item.get("type") == "additional_tools":
                new_item, item_changed = _strip_container(item, removed)
                if item_changed:
                    items.append(new_item)
                    input_changed = True
                    continue
            items.append(item)
        if input_changed:
            new_input = items
            changed = True
    if not changed:
        return node, False
    out = dict(node)
    if new_tools is not None:
        out["tools"] = new_tools
    if new_input is not None:
        out["input"] = new_input
    return out, True


def _record_subtree(node, out: list) -> None:
    """Append *node*'s identifier and every nested definition's — a
    removed wrapper takes its whole subtree with it."""
    if not isinstance(node, dict):
        return
    ident = _tool_ident(node)
    if ident:
        out.append(ident)
    for t in node.get("tools") or []:
        _record_subtree(t, out)


def stripped_tool_names(body) -> list:
    """Identifiers this bridge WILL strip from *body* (pre-strip view) —
    the evidence of the architecture-level tool removal, recorded on
    the per-turn trace event.  Name-matched tools report their name;
    type-matched built-ins (no name on the wire) report ``type:<type>``
    so the evidence still shows what was removed.  Covers every nesting
    level, and reports every definition a removed wrapper takes with it
    (see :func:`_strip_container`).

    Derived from the strip itself rather than from a parallel
    inventory walk, so the audit trail cannot diverge from the
    behaviour it describes.
    """
    if not isinstance(body, dict):
        return []
    removed: list = []
    _strip_container(body, removed)
    return removed


def _tool_choice_name(tc: Dict) -> Optional[str]:
    """The tool name a ``tool_choice`` forces, across the wire shapes
    (OpenAI chat/Responses ``{"type": "function",
    "function": {"name": ...}}``; Anthropic has no tool_choice)."""
    fn = tc.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    name = tc.get("name")
    return name if isinstance(name, str) else None


def strip_spawn_tools(body: Dict) -> Dict:
    """Remove disabled-tool DEFINITIONS from a request of ANY bridge
    protocol, so the model can no longer see or call them: spawn tools
    (Agent / Workflow / codex spawn — subagents disabled at the
    architecture level) and web tools (WebSearch / WebFetch /
    web_search / … — the benchmark must not be solvable by searching
    the web).  The tool_use blocks already in the message history are
    untouched — stripping the definitions only affects what the model
    can emit from now on.

    Covers the Anthropic ``tools`` array (``{"name": ...}``) and the
    OpenAI chat / Responses shapes (``{"type": "function",
    "function": {"name": ...}}`` — the two protocols the benchmark
    speaks), AND type-shaped provider-executed built-ins
    (``{"type": "web_search", ...}`` — they carry no ``name``, so the
    name-based pass alone cannot see them; both GLM and Qwen execute
    the search server-side, verified 2026-10-05; Anthropic-versioned
    forms like ``web_search_20260209`` are caught by the same type
    predicate — DeepSeek's ``/anthropic`` route executes those
    server-side, verified 2026-10-06).  A ``tool_choice``
    that forces a stripped tool — by name or by type — is downgraded
    to ``"auto"`` (a request forcing a tool whose definition no longer
    exists would 400 at the backend).

    Every nesting level is covered (see :func:`_iter_tool_defs`): the
    top-level ``tools`` array, codex code-mode's nested
    ``additional_tools`` input item, and the ``namespace`` wrapper
    codex 0.150.1 adds around the code-mode set.  Tools that are NOT
    disabled are preserved exactly — in particular codex's code-mode
    ``exec`` / ``wait`` / ``request_user_input`` (and the wrapper that
    holds them), which are the agent's working tools and whose removal
    would silently disable the agent instead of closing an escape
    hatch.

    Returns the same ``body`` unchanged when there is nothing to strip
    (including non-dict bodies — a malformed client must not crash the
    strip); otherwise a shallow copy with the filtered lists.  Pure and
    offline-testable.
    """
    if not isinstance(body, dict):
        return body
    # ONE traversal (:func:`_strip_container`) rewrites the tool lists
    # and collects the evidence the trace records — the two cannot
    # disagree.  Only what changed is copied: the input body is never
    # mutated, and an untouched sibling keeps its identity.
    body, changed = _strip_container(body, [])
    if not changed:
        return body
    # A tool_choice forcing a stripped tool must not survive the strip
    # (the backend would 400 on an unknown tool name).
    _tc = body.get("tool_choice")
    if isinstance(_tc, dict) and (
            _tool_choice_name(_tc) in _DISABLED_TOOLS
            or _tool_type_disabled(_tool_type(_tc))):
        body = dict(body)
        body["tool_choice"] = "auto"
    return body


def ensure_max_output_tokens(body: Dict, cap: int) -> Dict:
    """Pin the harness's per-call output cap on a Responses request.

    The Responses protocol applies a per-call ceiling ONLY when the
    request carries ``max_output_tokens``.  codex never sends one — it
    has no config for it at all (checked in the 0.150.1 binary: the name
    survives only inside the code-mode ``exec`` pragma), so the BACKEND
    default decides, and some relays apply their own default (measured:
    32768 on ``deepseek/deepseek-v4-flash-0731`` — field absent →
    ``response.created`` echoes ``max_output_tokens: 32768``; explicit
    128000 → echoed verbatim; 1e9 → HTTP 400 "max_output_tokens must be
    less than or equal to 393216").  A quarter of the harness's
    documented per-call cap (``DEFAULT_MAX_TOKENS`` — the same value
    claude-code sends as ``max_tokens``) silently truncated long
    reasoning turns: ``status=incomplete`` / ``reason="length"`` with
    ``output_tokens`` exactly at the cap, which codex surfaces as a
    stream error ("Incomplete response returned, reason: …") — the turn
    is lost, not salvaged.

    A client-supplied ``max_output_tokens`` is NEVER overwritten (a
    custom agent may pin its own).  Returns the same ``body`` object
    when there is nothing to do, including non-dict bodies (a malformed
    client must not crash the caller — same contract as
    :func:`strip_spawn_tools`).
    """
    if not isinstance(body, dict) or "max_output_tokens" in body:
        return body
    body = dict(body)
    body["max_output_tokens"] = cap
    return body
