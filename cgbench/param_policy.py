"""Requested wire parameters for each model family and protocol.

This module constructs requests: thinking switches, requested effort, output
caps, and removal of incompatible carriers. It does not assess the backend's
effective reasoning strength. Evidence and interpretation live in analysis/.
"""

from typing import Any, Dict, Optional

from .config import (DEFAULT_MAX_TOKENS, is_deepseek_family, is_glm_family,
                     is_gpt_family, is_qwen_family)

#: The GPT routes share one benchmark effort, each in its native field.
GPT_RESPONSES_EFFORT = "max"

#: Unpinned knobs — every model runs at its vendor's DEFAULT behaviour
#: (register §7-5, §7-7).  A client-sent value would silently break
#: that declared condition, so these keys are removed on every route
#: instead of forwarded.  ``clear_thinking`` also cannot survive inside
#: ``thinking``, which every route overwrites with its pinned shape.
UNPINNED_DEFAULT_KEYS = (
    "temperature", "top_p", "do_sample", "clear_thinking", "seed",
    "stop", "stop_sequences",
    "frequency_penalty", "presence_penalty", "repetition_penalty",
)

#: Qwen server-side search switches — REMOVED from every request
#: (register §1.5, the "server-side search ghost channel"): the bridge's
#: type-aware tool strip fences the tool-declaration channel
#: (``{"type": "web_search"}``), this fences the DashScope parameter
#: channel — a client-sent value must not be able to re-open the web.
#: Both keys are non-standard OpenAI extras (``search_options`` only
#: has an effect when ``enable_search`` is true), so removing them is
#: 400-safe on every route; the vendor default (off) then applies.
#: Qwen-only by scope: GLM carries no equivalent top-level switch (its
#: search rides the tool type, already stripped).
_QWEN_SEARCH_KEYS = ("enable_search", "search_options")


def _family(model: Optional[str]) -> Optional[str]:
    if is_glm_family(model):
        return "glm"
    if is_qwen_family(model):
        return "qwen"
    if is_deepseek_family(model):
        return "deepseek"
    if is_gpt_family(model):
        return "gpt"
    return None


def _drop_keys(body: Dict[str, Any], *keys: str) -> None:
    """Remove client-sent keys the policy does not forward: foreign
    thinking/cap aliases (register §9) and the unpinned sampling keys
    (register §7-5) — a client value can neither override nor survive
    the declared condition."""
    for key in keys:
        body.pop(key, None)


def _drop_text_verbosity(body: Dict[str, Any]) -> None:
    """Remove ``text.verbosity`` while KEEPING a sibling ``text.format``
    (GPT family, 2026-10-11 — see the module docstring).

    The removal is surgical on purpose: ``text`` is a container, and
    ``text.format`` carries the response-format request (a custom
    agent's JSON mode).  Dropping the whole key would silently change
    what such an agent asked for; dropping only ``verbosity`` removes
    exactly the codex-side confound.  An emptied ``text`` is then
    removed so the body does not carry a meaningless ``{}`` — the
    "only keys PRESENT in the body are captured" audit rule in
    ``recorder.param_snapshot`` then shows the parameter as absent,
    which is the declared condition."""
    text = body.get("text")
    if not isinstance(text, dict) or "verbosity" not in text:
        return
    trimmed = {k: v for k, v in text.items() if k != "verbosity"}
    if trimmed:
        body["text"] = trimmed
    else:
        body.pop("text", None)


def _pin_anthropic(body: Dict[str, Any], fam: str) -> None:
    """Pin native Anthropic effort and remove competing budget aliases.

    GLM, Qwen3.8 and official DeepSeek accept output_config.effort=max.
    Qwen maps max to its highest tier, xhigh, and rejects effort together
    with thinking.budget_tokens. DeepSeek ignores the old top-level
    reasoning_effort on this protocol; it must not replace output_config.
    """
    # Foreign off-switch and cap aliases are removed, not merely
    # overwritten: a disabling or cap value must have no other key left
    # to ride on.
    _drop_keys(body, "enable_thinking", "reasoning_effort", "reasoning",
               "thinking_budget", "max_output_tokens", "max_completion_tokens",
               *UNPINNED_DEFAULT_KEYS)
    # Per-call cap ENFORCED (not filled): a future CLI version or a
    # custom agent must not change the harness's 128000 silently.
    body["max_tokens"] = DEFAULT_MAX_TOKENS
    if fam in ("glm", "deepseek"):
        body["thinking"] = {"type": "enabled"}
        config = body.get("output_config")
        body["output_config"] = {**(config if isinstance(config, dict) else {}),
                                 "effort": "max"}
    elif fam == "gpt":
        # Anthropic-compatible gateways can expose GPT even though OpenAI's
        # official API cannot. OFOX verified 2026-11-22: max is accepted and an
        # invalid output_config.effort is rejected. The CLI omits this carrier
        # for unrecognized prefixed model names, so pin it at the bridge.
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        config = body.get("output_config")
        body["output_config"] = {**(config if isinstance(config, dict) else {}),
                                 "effort": "max"}
    else:
        # Qwen: choose highest effort, not a second, mutually exclusive
        # thinking budget. Rebuilding thinking removes nested budgets.
        _drop_keys(body, *_QWEN_SEARCH_KEYS)
        body["thinking"] = {"type": "enabled"}
        config = body.get("output_config")
        body["output_config"] = {**(config if isinstance(config, dict) else {}),
                                 "effort": "max"}


def _pin_responses(body: Dict[str, Any], fam: str) -> None:
    """Responses route (codex).  Strength control is ``reasoning.effort``
    — ``max`` is accepted by all three families (GLM/Qwen verified, and
    DeepSeek 2026-10-06: ``{"effort": "max"}`` is echoed back; the
    merge keeps codex's ``summary: "auto"``, verified accepted
    together).  The only per-family difference is the Qwen search-key
    removal below; the per-call cap (``max_output_tokens=128000`` —
    under DeepSeek's 393216 ceiling, verified echoed) is ENFORCED
    here, where ``wire.ensure_max_output_tokens`` only fills an absent
    field."""
    _drop_keys(body, "thinking", "enable_thinking", "reasoning_effort",
               "thinking_budget", "max_tokens", "max_completion_tokens",
               *UNPINNED_DEFAULT_KEYS)
    if fam == "qwen":
        # Qwen only: the DashScope search switches never survive any
        # route (see _QWEN_SEARCH_KEYS).
        _drop_keys(body, *_QWEN_SEARCH_KEYS)
    elif fam == "deepseek":
        # DeepSeek only: ``output_config`` is the anthropic-side effort
        # carrier (a verified live strength knob on that route) —
        # removed here too so no second carrier can ride alongside the
        # pinned ``reasoning.effort``.
        _drop_keys(body, "output_config")
    elif fam == "gpt":
        # GPT only (2026-10-11): two GPT-specific removals.
        #
        # ``text.verbosity`` — codex hard-codes "low" for GPT-family
        # names ONLY (GLM/Qwen/DeepSeek get no ``text`` key at all), so
        # leaving it would make GPT runs systematically terser than
        # every other row of the matrix.  Removed surgically; a sibling
        # ``text.format`` survives (see _drop_text_verbosity).
        #
        # ``output_config`` — the anthropic-side effort carrier, absent
        # from this route by construction; dropped for the same
        # "no second carrier" reason as DeepSeek's.
        _drop_keys(body, "output_config")
        _drop_text_verbosity(body)
        # Reasoning SUMMARIES are requested explicitly.  codex sends
        # ``summary: "auto"`` for GLM/Qwen/DeepSeek but NOT for a
        # GPT-family name (captured: ``{"effort": "max", "context":
        # "all_turns"}``, no summary) — so leaving it alone would mean
        # GPT runs record NO reasoning at all, while burning 279–1034
        # reasoning tokens per turn measured in the same capture, and
        # would stream on a channel (``response.reasoning_summary_text
        # .delta``) the recorder only sees when a summary was requested.
        # Pinning it restores the cross-family parity the rest of this
        # policy exists to provide: every family's trace carries its
        # reasoning.  ``auto`` is in the measured grid
        # (``concise|detailed|auto``).
        _r = body.get("reasoning")
        _r = dict(_r) if isinstance(_r, dict) else {}
        _r["summary"] = "auto"
        body["reasoning"] = _r
        # Data retention: the harness must not leave transcripts on the
        # vendor's side.  codex already sends ``store: false``; pinning
        # it makes that a harness guarantee instead of a client habit
        # (and closes the reasoning-item round-trip question — a stored
        # item reference would 404 once retention is off).
        body["store"] = False
    # Per-call cap ENFORCED (wire.ensure_max_output_tokens only fills an
    # absent field): a client must not silently change the harness's
    # 128000 — see wire.ensure_max_output_tokens for the 32768-relay
    # incident this pins against.
    body["max_output_tokens"] = DEFAULT_MAX_TOKENS
    # The merge keeps every sibling the client sent — codex's
    # ``summary: "auto"`` (GLM/Qwen/DeepSeek) or ``context: "all_turns"``
    # (GPT, where no summary is requested in code mode) both survive.
    _effort = GPT_RESPONSES_EFFORT if fam == "gpt" else "max"
    r = body.get("reasoning")
    if isinstance(r, dict):
        body["reasoning"] = {**r, "effort": _effort}
    else:
        body["reasoning"] = {"effort": _effort}


def apply_param_policy(body: Any, *, model: Optional[str],
                       protocol: str) -> Any:
    """Pin normal generation parameters for Anthropic or Responses requests."""
    if not isinstance(body, dict):
        return body
    fam = _family(model)
    if fam is None:
        return body
    if protocol not in ("anthropic", "openai-responses"):
        raise ValueError("unsupported model protocol: " + str(protocol))
    body = dict(body)
    if protocol == "anthropic":
        _pin_anthropic(body, fam)
    else:
        _pin_responses(body, fam)
    return body
