"""Agent CLI launchers — command line + container env per framework.

Each ``build_launch()`` returns ``(cmd, env)``: the argv list and the
environment to inject into the sandbox container.  Commands mirror the
ones the earlier harness ran, so container behavior is unchanged; the
proxy env (base URL + trial token) is the only wire.

No third-party imports — pure construction, offline-testable.
"""

from typing import Any, Dict, List, Optional, Tuple

from .config import (CLAUDE_WATCHDOG_ENV, DEFAULT_MAX_TOKENS,
                     GLM_CC_TRUNCATION_RESUMES, is_glm_family)
from .claude_resume import wrap_claude_command

#: codex provider retry/timeout pins (2026-10-05) — measured defaults on
#: 0.150.1 and the alignment decision:
#:   * stream_idle_timeout_ms: default MEASURED at 300000 (a silent SSE
#:     endpoint was reconnected after 300.2 s).  ALIGNED UP to 2 h to
#:     match claude-code's stream-idle watchdog (2 h, CLAUDE_WATCHDOG_ENV)
#:     and the bridge's 7200 s upstream read timeout — at 5 min a long
#:     vendor thinking pause would kill and REPLAY the stream
#:     (store=false has no resume: every reconnect is a fresh request
#:     through the bridge).
#:   * request_max_retries / stream_max_retries: measured defaults (a
#:     500-returning endpoint produced 5 x 6 = 30 requests; a
#:     stream-closed endpoint logged "Reconnecting... 5/5").  Pinned at
#:     the measured values as CONTRACT numbers — transport-level fault
#:     handling, not a model-visible variable.  No cross-CLI alignment
#:     is attempted: claude-code's retry policy is SDK-internal
#:     (adaptive exponential backoff, ~40 s plateau) with its own knob
#:     (CLAUDE_CODE_MAX_RETRIES, measured working — the harness leaves
#:     it at the CLI default).  The two CLIs' retry shapes simply
#:     differ: on a persistent 500 claude made 11 attempts over ~187 s
#:     (exponential backoff plateauing at ~40 s) while codex gave up
#:     after 30 requests / ~28 s.
CODEX_STREAM_IDLE_TIMEOUT_MS = 7200000
CODEX_REQUEST_MAX_RETRIES = 4
CODEX_STREAM_MAX_RETRIES = 5

#: HOME pinned inside the container for codex (mirrors CLAUDE_HOME): a
#: per-trial CODEX_HOME means config/auth/session/log state lives in a
#: scratch dir we created, instead of whatever `~/.codex` the image or a
#: future base layer happens to carry.  Paired with
#: `--ignore-user-config` (see the launch command): the only config in
#: effect is codex's built-in defaults + this harness's `-c` overrides.
CODEX_HOME = "/tmp/cg-codex-home"

#: codex reasoning effort — pinned explicitly.  Left unset,
#: codex 0.150.1 resolves it PER MODEL NAME, and the three outcomes differ
#: (measured against a local echo backend, request bodies captured):
#:   * name matching a known family (``gpt-5``, ``deepseek-v4-flash``,
#:     ``glm-5.3-flash``, ``qwen3.8-flash``) → ``{"summary": "auto"}``
#:     only, NO effort → the BACKEND default decides the thinking;
#:   * name half-recognized (``gpt-5.6-luna`` matches the gpt-5 prefix
#:     but not the minor version) → codex's generic family hard-codes
#:     ``{"effort": "medium", "context": "all_turns"}`` AND
#:     ``text.verbosity=low``.
#: The medium-pinned run thought ~10x less per turn than the runs that
#: left effort to the backend (median 199 vs 1213-3903 output tokens on
#: the same tasks), which is what "codex ends early" looked like.
#: Pinning it here makes the thinking strength a harness decision instead
#: of a codex-name-parsing side effect.
#: NOTE: this also replaces "no effort field at all" for the model names
#: in the first bullet — those backends now receive an explicit ``max``.
CODEX_REASONING_EFFORT = "max"

#: codex web_search pin — DISABLED, explicitly.  Left unset, codex
#: 0.150.1 declares its provider-executed ``web_search`` tool on every
#: request (``{"type": "web_search", "external_web_access": ...}``; the
#: value is resolved from the sandbox/permission config — with this
#: harness's danger-full-access it resolves to ``true`` / live mode).
#: Measured 2026-10-05 against the real endpoints: BOTH GLM and Qwen
#: /responses EXECUTE that tool server-side (``web_search_call`` items
#: carrying sources; input tokens 63 -> ~56K on a one-line question),
#: and neither the container firewall nor the name-based tool strip
#: can stop it (the search runs on the VENDOR's servers, and the tool
#: has no name).  codex accepts ``"live" | "indexed" | "cached" |
#: "disabled"`` for the top-level ``web_search`` key (``--search`` is
#: the live switch) — pin ``disabled`` so the tool never enters the
#: request.  The bridge's type-aware strip (wire.strip_spawn_tools) is
#: the second, client-independent line of defense.
CODEX_WEB_SEARCH = "disabled"

#: HOME pinned inside the container for claude-code: a per-trial HOME
#: keeps session persistence from leaking across trials.
CLAUDE_HOME = "/tmp/cg-claude-code-home"


def _claude_cmd(model_name: str, instruction: str,
                extra_args: List[str]) -> List[str]:
    # NO ``--model`` flag: claude-code validates a --model argument
    # against an external model directory (hangs on a bridged/offline
    # container), while the ``ANTHROPIC_MODEL`` env var (set in
    # _claude_env) selects the model without any external check — the
    # same behavior as the earlier adapter (it never passed --model).
    cmd = ["claude", "--print", "--no-session-persistence",
           "--output-format", "text",
           # Batch harness: never wait for a permission prompt (the
           # earlier runner set skip_permissions=True by default).
           "--dangerously-skip-permissions"]
    cmd.extend(extra_args)
    cmd.append("--")
    cmd.append(instruction)
    return cmd


def _claude_env(bridge_base_url: str, trial_token: str,
                model_name: str) -> Dict[str, str]:
    env: Dict[str, str] = {
        # Root URL — the Anthropic SDK appends /v1/messages itself and
        # the proxy routes /anthropic/v1/messages.
        "ANTHROPIC_BASE_URL": f"{bridge_base_url}/anthropic",
        # Set both auth variants so the CLI uses whichever it prefers.
        "ANTHROPIC_API_KEY": trial_token,
        "ANTHROPIC_AUTH_TOKEN": trial_token,
        # Inspect-AI's load-bearing vars: suppress the OAuth/keychain
        # probe and telemetry/auto-update HTTPS calls that block for
        # ~60s in bridged setups.
        "IS_SANDBOX": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "HOME": CLAUDE_HOME,
    }
    if model_name:
        env["ANTHROPIC_MODEL"] = model_name
    # Normal-session parity: effort + output cap + watchdog.
    env["CLAUDE_CODE_EFFORT_LEVEL"] = "max"
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(DEFAULT_MAX_TOKENS)
    env.update(CLAUDE_WATCHDOG_ENV)
    return env


def _codex_env(trial_token: str) -> Dict[str, str]:
    return {"CG_BRIDGE_TOKEN": trial_token,
            "IS_SANDBOX": "1",
            "CODEX_HOME": CODEX_HOME}


def _custom_env(bridge_base_url: str, trial_token: str, *,
                protocol: str, model_name: str = "") -> Dict[str, str]:
    env: Dict[str, str] = {
        "IS_SANDBOX": "1",
        "DO_NOT_TRACK": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "CG_MODEL": model_name,
    }
    if protocol == "anthropic":
        env["ANTHROPIC_BASE_URL"] = f"{bridge_base_url}/anthropic"
        env["ANTHROPIC_AUTH_TOKEN"] = trial_token
    else:
        env["OPENAI_BASE_URL"] = f"{bridge_base_url}/openai/v1"
        env["OPENAI_API_KEY"] = trial_token
    return env


def build_launch(framework: str, *, bridge_base_url: str,
                 trial_token: str, instruction: str,
                 model_name: str = "",
                 custom_cmd: str = "",
                 custom_args: str = "",
                 custom_protocol: str = "openai-responses",
                 extra_args: Optional[List[str]] = None) -> Tuple[List[str], Dict[str, str]]:
    """Return ``(cmd, env)`` to run the agent CLI in the sandbox.

    ``bridge_base_url`` is the proxy URL reachable from INSIDE the
    container (e.g. ``http://host.docker.internal:<port>``).
    """
    extra = list(extra_args or [])
    if framework == "claude-code":
        cmd=_claude_cmd(model_name, instruction, extra)
        if is_glm_family(model_name):
            cmd=wrap_claude_command(cmd,GLM_CC_TRUNCATION_RESUMES)
        return cmd,_claude_env(bridge_base_url, trial_token, model_name)
    if framework == "codex":
        # codex builds its provider config with the concrete URL.
        return (_codex_cmd_with_url(bridge_base_url, model_name,
                                    instruction, extra),
                _codex_env(trial_token))
    if framework == "custom":
        cmd = []
        if custom_cmd:
            cmd.append(custom_cmd)
        if custom_args:
            cmd.extend(custom_args.split())
        cmd.extend(extra)
        cmd.append(instruction)
        return (cmd, _custom_env(bridge_base_url, trial_token,
                                 protocol=custom_protocol,
                                 model_name=model_name))
    raise ValueError(f"unknown framework: {framework!r}")


def _codex_cmd_with_url(bridge_base_url: str, model_name: str,
                        instruction: str,
                        extra_args: List[str]) -> List[str]:
    config_pairs: List[str] = [
        'model_provider="cgbench"',
        'model_providers.cgbench.name="CG Bench Bridge"',
        f'model_providers.cgbench.base_url="{bridge_base_url}/openai/v1"',
        'model_providers.cgbench.env_key="CG_BRIDGE_TOKEN"',
        'model_providers.cgbench.wire_api="responses"',
        # Explicit — see CODEX_REASONING_EFFORT: unset lets codex pick a
        # per-name default (medium for half-recognized names, backend
        # default otherwise), which is not a harness-controlled variable.
        f'model_reasoning_effort="{CODEX_REASONING_EFFORT}"',
        # See CODEX_WEB_SEARCH: without this pin codex puts its
        # provider-executed web_search tool into EVERY request, and both
        # vendors execute it server-side (measured 2026-10-05).
        f'web_search="{CODEX_WEB_SEARCH}"',
        # Provider-level pins (2026-10-05; measurements in the constants
        # above): retry/timeout contract values, and three capability
        # flags forced false — requires_openai_auth (the device-login
        # flow must never engage), supports_websockets (the bridge
        # speaks SSE only) and supports_standalone_web_search
        # (belt-and-braces next to web_search="disabled").
        f'model_providers.cgbench.stream_idle_timeout_ms={CODEX_STREAM_IDLE_TIMEOUT_MS}',
        f'model_providers.cgbench.request_max_retries={CODEX_REQUEST_MAX_RETRIES}',
        f'model_providers.cgbench.stream_max_retries={CODEX_STREAM_MAX_RETRIES}',
        'model_providers.cgbench.requires_openai_auth=false',
        'model_providers.cgbench.supports_websockets=false',
        'model_providers.cgbench.supports_standalone_web_search=false',
        # Preserve the CLI's native tool-parallelism declaration. The bridge
        # queues model API requests per trial, not local tool processes.
    ]
    if model_name:
        config_pairs.append(f'model="{model_name}"')
    cmd = ["codex", "exec"]
    for pair in config_pairs:
        cmd.extend(["-c", pair])
    # Docker IS the sandbox boundary (2026-10-05).  The bypass flag turns
    # codex's own sandbox off (banner: danger-full-access), and a
    # codex-side sandbox was measured to be the wrong tool anyway: it
    # needs bubblewrap user namespaces, which this capability-limited
    # container denies ("No permissions to create a new namespace" —
    # every command then fails), and enabling it would merely duplicate
    # what the container layer already provides (read-only task mounts,
    # the egress firewall, artifacts collected only from workdir/).  The
    # formerly decorative ``--sandbox workspace-write`` was removed: the
    # bypass overrides it (measured), so it only invited misreading.
    # ``--ignore-user-config`` keeps ~/.codex out of the picture.
    cmd.append("--dangerously-bypass-approvals-and-sandbox")
    cmd.append("--ignore-user-config")
    cmd.extend(extra_args)
    cmd.append(instruction)
    return cmd


def probe_cmd(framework: str, *, custom_cmd: str = "") -> List[str]:
    """Bare command used to probe the binary's presence in the image."""
    if framework == "custom":
        return ["bash", "-c",
                f"command -v {custom_cmd or 'agent'} || which "
                f"{custom_cmd or 'agent'} || test -f {custom_cmd or 'agent'}"]
    binary = "claude" if framework == "claude-code" else "codex"
    return ["bash", "-c", f"command -v {binary} || which {binary}"]
