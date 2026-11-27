"""Constants, paths, and shared prompt templates for the Code Golf runner."""

import os
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent
RUNS_ROOT = Path(os.environ.get("CG_RUNS_ROOT", str(SCRIPT_DIR.parent.parent / "Benchmark3_Runs"))).expanduser().resolve()
START_TEST = SCRIPT_DIR / "Start_test"
DATASET_FILE = START_TEST / "code_golf_selected.jsonl"
EXTRA_DATASET_FILE = START_TEST / "extra" / "code_golf_extra.jsonl"

# ── Model defaults (env vars with fallbacks) ──────────────────────────────
# The CG_* env contract: the retired CG_* names are gone — this project
# depends on no evaluation framework, and the CG_ prefix matches the
# existing CG_BRIDGE_MAX_BODY_MB family.
DEFAULT_API_URL = os.environ.get(
    "CG_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
DEFAULT_API_KEY = os.environ.get("CG_API_KEY", "<your-api-key>")
DEFAULT_MODEL = os.environ.get("CG_MODEL", "qwen-plus")

# ── Runtime defaults ─────────────────────────────────────────────────────
DEFAULT_IMAGE = os.environ.get("CODE_GOLF_IMAGE", "code-golf-agent:latest")
# Candidate iteration, syntax/rule checks and scoring use this interpreter
# inside the same pinned image. Host Python only orchestrates the run.
CANDIDATE_PYTHON = "/usr/local/bin/python3"
#: Per-task wall-clock cap (--timeout default).  Raised 4h→6h:
#: deepseek-v4-flash thinking tasks measured up to ~28min per request
#: and ~100min per task; hard tasks (several rounds of long thinking +
#: retries) approached 4h; 6h is "generous", not "unlimited" — real
#: runaway is still truncated by the output-token cap.
#: 6h→8h: a 66-run pilot measured p50=1.1h, p90=4.3h, p95=4.9h, and
#: one run was cut by the wall clock right at 6.0h — at that
#: point it had 1.11M output tokens and was still progressing (0/66 ever
#: hit the 3M cap).  8h protects the long runs at the tail of hard
#: tasks; the runaway backstops are unchanged (output-token cap +
#: claude-side 2h stream watchdog) — the wall clock is only "the last
#: wall".
TASK_TIMEOUT = float(os.environ.get("TASK_TIMEOUT", "28800"))  # 8 hours
CONTAINER_WORKDIR = "/workspace"

#: Max output tokens per model call — single source (the claude-code
#: ``CLAUDE_CODE_MAX_OUTPUT_TOKENS`` env-parity injection and the
#: Anthropic thinking budget clamp reference this).  The retired
#: ``--max-tokens`` CLI flag is gone (it only fed the budget
#: pre-deduction, which was itself retired); the per-call cap is
#: fixed here.
#: 128K decision: reasoning models (GLM 5.3-flash in
#: particular) routinely max out the previous 32K per-turn cap
#: (stop='max_tokens' on every step). Later 2.1.2 trials still reached
#: 128K; a requested thinking budget does not prove provider enforcement.
#: Cost side: models tend to use
#: what the cap allows — verify per-turn token burn against the task's
#: output-token cap before adopting as a default.
DEFAULT_MAX_TOKENS = 128000

# GLM thinking budgets did not enforce the requested hard limit in live
# probes. Do not read CG_GLM_THINKING_BUDGET or inject a purported limit.

# CC has three built-in output-limit retries. Continue the same saved session
# if those are exhausted; the outer agent deadline and proxy budget still own
# the whole run. Three means up to four CLI launches in total, each with CC's
# native retries. This is bounded recovery, not a guarantee of thinking resumption.
# Default three additional resumes; explicit zero disables the adapter.
GLM_CC_TRUNCATION_RESUMES = int(os.environ.get('CG_GLM_CC_TRUNCATION_RESUMES','3'))
if not 0 <= GLM_CC_TRUNCATION_RESUMES <= 100:
    raise ValueError('CG_GLM_CC_TRUNCATION_RESUMES must be between 0 and 100')

#: Per-container Docker memory limit (--docker-memory default) — single
#: source for cli.py / runner.py / environments.py.
DEFAULT_DOCKER_MEMORY = "2g"

#: verify.py's internal watchdog seconds (verify.py reads the same
#: VERIFY_TIMEOUT env var).  Harness-side exec timeouts must sit a
#: little ABOVE it so the watchdog's exit(124) is what the runner sees,
#: not an exec timeout (shared with external_judge.py / environments.py;
#: the harness passes this env at every verify exec — salvage/hook/
#: sampler).  110→180: K parallel containers × 2 CPUs each — verify
#: competes for CPU with the agent's own activity / its own verify, so a
#: slow candidate on a hard task (262 arc-gen cases) can exceed 110s →
#: exit(124) → a valid solution is misjudged as failed and the task is
#: re-run for nothing.  180s only affects pathological candidates, at
#: negligible cost (each candidate is verified once; sampling is already
#: amortized per 20K output).  Start_test/verify.py's built-in default is
#: changed to the same value.
VERIFY_TIMEOUT = float(os.environ.get("VERIFY_TIMEOUT", "180"))

#: Harness-side exec timeout for ONE verify.py run — VERIFY_TIMEOUT + a
#: small margin, so the watchdog's exit(124) is what the runner sees,
#: never an exec timeout.  Single source for the interactive verifier and external judge
#: both use this (the old duplicated "+10" literals could drift).
VERIFY_EXEC_TIMEOUT = VERIFY_TIMEOUT + 10

# Files mounted read-only into Docker containers.  Prompt.md is NOT
# here — it is mounted by environments.build_docker_volumes through a
# dedicated per-run path (the default Start_test/Prompt.md or the
# --prompt file's immutable copy, under its own name).
DOCKER_SHARED_MOUNTS = {
    "common.py": "common.py",
    "verify.py": "verify.py",
}

# ── Output-token cap + progress-sampling defaults ───────────────────────
#: Per-task cap on cumulative OUTPUT (completion) tokens — the
#: replacement for the old total-token budget: the benchmark's standard
#: is output-token spend, and prompt tokens (which simply grow with the
#: conversation) must not force an early cutoff.  The cap is a SAFETY
#: bound, not a prompt-injected scare: the harness samples the best
#: solution in workdir/ at every --sample-interval output tokens, so a
#: cap-triggered end still yields the full progress curve.
#: 3M default: the 300K default capped claude-code runs at
#: ~25 responses/task while deepseek thinking still had work left; 3M
#: output tokens lets runs reach natural completion, keeping the cap as
#: a runaway guard (scale reference: the historical 2.25M-token
#: disaster was ~2.25M TOTAL, prompt+completion).
DEFAULT_MAX_OUTPUT_TOKENS = 3000000

#: Sampling interval in OUTPUT tokens: every N output tokens the harness
#: verifies the current best (shortest passing) candidate in workdir/ →
#: the per-task curve output_tokens → best_code_bytes (progress_curve.json).
#: 20K default: mid-run samples are now VERIFIED (ascending
#: verify scan with an immutability cache — each new candidate costs one
#: verify.py run of up to VERIFY_EXEC_TIMEOUT), so the interval must be
#: wide enough to amortize that cost: 20K output tokens ≈ several agent
#: turns ≈ 1–3 new candidates per sample.  Tune with --sample-interval.
DEFAULT_SAMPLE_INTERVAL = 20000

#: Container-liveness poll interval (seconds) for the long agent exec.
#: A container removed/stopped underneath a running
#: ``docker exec`` leaves the client parked forever — the task then
#: hangs until its multi-hour exec timeout and writes NO artifacts
#: (observed: a Docker Desktop GUI bulk-delete at 23:38 left two
#: claude-code tasks hung for 20+ min and two codex tasks harvested as
#: empty).  The watchdog probes with a cheap host-side ``docker inspect``
#: (not an exec) and kills the client once the container is confirmed
#: gone.  30s bounds the waste without adding noticeable load.
AGENT_LIVENESS_POLL = float(os.environ.get("AGENT_LIVENESS_POLL", "30"))

# ── Sampling prompt template ────────────────────────────────────────────
# Replaces the retired _BUDGET_HINT: no budget scare, no
# cutoff warning — the run is NOT hard-cut mid-thought by a budget gate;
# instead the harness samples workdir/ at fixed output-token intervals,
# so the agent's job is to keep its current best measurable at all
# times.  Effort guidance nudges the agent toward writing concrete
# candidate files instead of burning long stretches on self-verification
# loops (a sampled run rewards code on disk, not chain-of-thought).
_SAMPLING_HINT = (
    "\n## 📊 Progress Sampling — CRITICAL\n"
    "The harness samples `workdir/` at fixed intervals of {interval:,} "
    "output tokens: your CURRENT BEST solution is what counts at every "
    "point of the run.\n\n"
    "**Rules to keep your progress measurable:**\n"
    "1. **Save `workdir/Final.py` early and keep it current** — it must "
    "always hold your best VERIFIED solution. An outdated Final.py hides "
    "your progress from the sampler.\n"
    "2. Each new candidate goes to its own file (`workdir/v2.py`, "
    "`workdir/v3.py`, ...) — never overwrite an earlier attempt.\n"
    "3. Verify a candidate with `/usr/local/bin/python3 verify.py <your-code>.py` BEFORE "
    "promoting it to `Final.py`.\n"
    "4. Length is measured as the byte count (utf-8) of the file.\n\n"
    "**Effort guidance:** think briefly, then WRITE CODE. The benchmark "
    "rewards concrete candidate files — every saved candidate is "
    "measurable progress. Do not burn long stretches re-verifying a "
    "passing solution: once a candidate passes, save it and move on to "
    "compressing it or trying an alternative approach."
)

#: Tool definitions STRIPPED from EVERY bridge request — subagents are
#: disabled at the architecture level (no prompt-based discouragement,
#: no CLI flag; the spawn tools simply do not exist in the model's
#: toolset).  Covers Claude Code's Agent + Workflow orchestration tools
#: (a Workflow call was the observed spawn path) and the codex
#: spawn/management tools; the codex multi-agent feature is additionally
#: never enabled in the runner config.
_SPAWN_DISABLED_TOOLS = frozenset({
    "Agent",                             # Claude Code's agent (subagent) tool
    "Workflow",                          # Claude Code's orchestration tool
    "spawn_agent", "spawn_agents_on_csv",  # Codex multi-agent
    "resume_agent", "close_agent",       # Codex session management
})

#: Web / solution-lookup tool NAMES STRIPPED from EVERY bridge request —
#: the benchmark must not be solvable by searching the web.  The
#: container keeps network access (the bridge needs it; network-off is
#: NOT required), so the enforcement is tool-level: no web tool exists
#: in the model's toolset (claude-code's WebSearch/WebFetch built-ins,
#: codex's web_search, generic web-fetch/google-search names any
#: protocol could carry).
_WEB_DISABLED_TOOLS = frozenset({
    "WebSearch", "WebFetch",                # claude-code built-ins
    "web_search", "web_fetch",              # codex / generic OpenAI
    "google_web_search", "google_search",   # generic google-style names
})

#: Work-directory escape hatches STRIPPED from every request — the
#: benchmark's task lives in ONE workspace (``/workspace``, one writable
#: ``workdir/``): a tool that creates or switches a git worktree moves
#: the work into a different directory tree, so it is closed by order of
#: the experiment design (2026-10-05).
_WORKDIR_DISABLED_TOOLS = frozenset({
    "EnterWorktree", "ExitWorktree",   # claude-code worktree family
})

#: Concurrency / cross-turn execution tools STRIPPED from every request
#: — one trial is single-agent; ordinary local tools may run concurrently.
#: Team/task-board control and time-layered execution remain excluded:
#: (``Cron*``/``ScheduleWakeup`` — work continues
#: after the turn, and after the container would be gone), and agent
#: communication/spawning (``SendMessage``/``ListAgents`` on claude-code;
#: ``multi_agent_v1`` — "Tools for spawning and managing sub-agents" —
#: on codex). TaskOutput/TaskStop are retained for native Bash background jobs.
_SERIAL_DISABLED_TOOLS = frozenset({
    "TaskCreate", "TaskGet", "TaskList",      # claude-code task board
    "TaskUpdate",
    "CronCreate", "CronDelete", "CronList",   # claude-code time layer
    "ScheduleWakeup",
    "SendMessage", "ListAgents",              # claude-code agent comms
    "multi_agent_v1",                         # codex sub-agents
})

#: Everything stripped by wire.strip_spawn_tools — the union of the
#: four sets (single strip pass covers all).
_DISABLED_TOOLS = (_SPAWN_DISABLED_TOOLS | _WEB_DISABLED_TOOLS
                   | _WORKDIR_DISABLED_TOOLS | _SERIAL_DISABLED_TOOLS)

#: Server-executed built-in tool TYPES, stripped from EVERY request —
#: the second wire shape of the same defense.  A Responses-API request
#: can declare a PROVIDER-EXECUTED built-in tool by ``type`` alone
#: (``{"type": "web_search", "external_web_access": ...}`` carries NO
#: ``name``), so the name-based lists above cannot see it.  Measured
#: 2026-10-05: codex 0.150.1 sends ``web_search`` on every request; it
#: survived the name strip; and BOTH GLM and Qwen /responses endpoints
#: EXECUTE it server-side (``web_search_call`` output items carrying
#: sources; input tokens 63 -> ~56K on a one-line question, while a
#: no-tool control answers "cannot search").  These capabilities run on
#: the VENDOR's servers — the container firewall cannot reach them —
#: so this strip is the client-independent choke point, paired with the
#: codex launch pin (``runners.CODEX_WEB_SEARCH = "disabled"``).
#: ``web_search_preview`` is the older OpenAI name for the same
#: built-in; the remaining entries are the same class of provider-side
#: capability (code execution / computer control / hosted retrieval /
#: MCP), none of which this benchmark's task needs.
#: Versioned Anthropic-style entries (``web_search_20250305`` /
#: ``web_search_20260209``): measured 2026-10-06 — DeepSeek's
#: ``/anthropic`` route enumerates exactly these as its server-executed
#: tool types and EXECUTES a valid declaration server-side (a live
#: ``web_search_tool_result`` carrying real results).  That endpoint
#: requires the ``name`` field (must be ``web_search``), so the
#: name-based strip already covers today's wire shape — these entries
#: are the client-independent type-side catch (a future/looser client
#: may drop the name; see ``_DISABLED_TOOL_TYPE_PREFIXES`` for
#: unlisted future versions).
_DISABLED_TOOL_TYPES = frozenset({
    "web_search", "web_search_preview",      # provider-executed search (verified)
    "web_search_20250305", "web_search_20260209",  # Anthropic-versioned search
    "code_interpreter",                      # provider-side code execution
    "computer_use", "computer_use_preview",  # provider-side computer control
    "file_search",                           # provider-hosted retrieval
    "image_generation",                      # changes response shape/usage
    "mcp",                                   # remote MCP capability expansion
})

#: Tool-type PREFIXES disabled in addition to the exact set above —
#: every ``web_search*`` version is the same provider-executed search
#: capability, and vendors version the type name by date
#: (``web_search_20260209``); prefix matching keeps a future date
#: variant from silently surviving the strip.  Single source: the
#: predicates in ``wire.py`` read both constants.
_DISABLED_TOOL_TYPE_PREFIXES = ("web_search",)

#: Difficulty levels accepted by --difficulty; the dataset
#: (``Start_test/code_golf_selected.jsonl``) stores the same values.
#: Single source: cli.py builds its choices from this tuple, and
#: dataset.py filters records on it.
DIFFICULTY_LEVELS = ("easy", "medium", "hard")

#: Human labels for --target-level.  Single source: reporting.py prints
#: them, cli.py help text quotes them.
TARGET_LEVEL_LABELS = {
    "easy": "Q50 (median)",
    "medium": "Q25 (quartile)",
    "hard": "Best (optimal)",
}

#: Agent frameworks that speak the Anthropic Messages protocol to the
#: bridge (vs. OpenAI-native: codex; ``custom`` follows --agent-protocol).
#: Single source of truth — cli.py / main.py / runners.py all read it
#: through :func:`is_anthropic_protocol`.  Only claude-code remains
#: (gemini protocol support removed).
_ANTHROPIC_PROTOCOL_AGENTS = frozenset({"claude-code"})


def is_anthropic_protocol(agent: str, agent_protocol: str = "") -> bool:
    """True when *agent* speaks the Anthropic Messages protocol to the
    bridge: a built-in framework from ``_ANTHROPIC_PROTOCOL_AGENTS``, or
    a ``custom`` agent with ``--agent-protocol anthropic``.

    Single source of truth — cli.py (protocol-mismatch guard) and
    param_policy (normal generation parameters) both read it
    through this function; they previously duplicated the expression
    and could drift apart.
    """
    return agent in _ANTHROPIC_PROTOCOL_AGENTS or (
        agent == "custom" and agent_protocol == "anthropic")


def is_anthropic_backend_url(api_url: str) -> bool:
    """True when *api_url* is an ANTHROPIC-format backend endpoint.

    The bridge translates every agent request into one wire format for
    the backend; Anthropic-format endpoints speak ONLY the Anthropic
    Messages protocol (the Anthropic SDK appends ``/v1/messages``):

    * DeepSeek's Claude-Code-compatible endpoint —
      ``https://api.deepseek.com/anthropic`` (path contains ``/anthropic``);
    * Anthropic's own API — ``https://api.anthropic.com`` (host).

    Detection is path-based (the host check covers Anthropic's own API,
    whose path carries no marker).  Single source of truth — cli.py
    (protocol-mismatch guard) and bridge_proxy.py (backend header /
    URL classification) both key off this; they previously duplicated
    ad-hoc ``"anthropic" in url`` checks that rejected every
    Anthropic-format URL outright.
    """
    from urllib.parse import urlsplit
    url = (api_url or "").strip().lower()
    if not url:
        return False
    parts = urlsplit(url)
    if "/anthropic" in (parts.path or ""):
        return True
    return parts.hostname == "api.anthropic.com"


#: Model-name keywords that trigger the DeepSeek-specific behaviors
#: (unified normal-generation parameter policy in
#: the explicit parameter policy's DeepSeek branch —
#: param_policy.apply_param_policy, added 2026-10-06).
#: Single source — bridge_proxy, cli.py and param_policy all read it
#: through :func:`is_deepseek_family`.  (The claude-code context window
#: is NOT keyed off this family: the model name passes through
#: untouched, so a ``[1m]`` suffix on the name decides it.)
#: NOTE (verified 2026-10-06): the official ids are ``deepseek-flash``
#: and ``deepseek-v4-pro``; the legacy ``deepseek-v4-flash`` still
#: resolves (the vendor maps it to the current V4.1 checkpoint), so
#: every name in use matches the substring below.
DEEPSEEK_KEYWORDS = ("deepseek",)


def is_deepseek_family(name: Optional[str]) -> bool:
    """True when the model name belongs to the DeepSeek family — the
    behaviors that key off it: the unified parameter policy's
    DeepSeek pin (``param_policy``: strength/cap/foreign-carrier)."""
    return bool(name) and any(
        k in name.lower() for k in DEEPSEEK_KEYWORDS)

# ── Explicit parameter-policy families (the "no defaults" control
#    layer, cgbench/param_policy.py — register §3) ─────────────────────
#: Model-name keywords for the GLM family (incl. workspace-hosted
#: ``ZHIPU/GLM-…`` names — both contain the substring).
GLM_KEYWORDS = ("glm",)
#: Model-name keywords for the Qwen family.
QWEN_KEYWORDS = ("qwen",)
#: Model-name keywords for the OpenAI GPT family (added 2026-10-11 with
#: the codex × GPT route).  Same substring convention as the families
#: above; a relay-prefixed name (``openai/gpt-5.6-luna``) matches too.
#: NOTE: the o-series (``o3``/``o4-mini``) is deliberately NOT included —
#: the effort grid and the Responses shapes were verified for gpt-5.6-luna
#: only, and the matrix's rule is that an unverified switch stays out
#: (README §6.5).
GPT_KEYWORDS = ("gpt",)


def is_glm_family(name: Optional[str]) -> bool:
    """True when the model name belongs to the GLM family — keyed off
    by the explicit parameter policy (thinking / strength / sampling
    pins, param_policy.apply_param_policy)."""
    return bool(name) and any(k in name.lower() for k in GLM_KEYWORDS)


def is_qwen_family(name: Optional[str]) -> bool:
    """True when the model name belongs to the Qwen family — keyed off
    by the explicit parameter policy."""
    return bool(name) and any(k in name.lower() for k in QWEN_KEYWORDS)


def is_gpt_family(name: Optional[str]) -> bool:
    """True when the model name belongs to the OpenAI GPT family — keyed
    off by the explicit parameter policy (the ``reasoning.effort`` /
    ``reasoning_effort`` strength pins and the ``max_completion_tokens``
    cap, param_policy.apply_param_policy).

    Both OpenAI routes pin effort to ``max`` with their native fields.
    See the ``param_policy`` module docstring for the output cap and
    the model-specific compatibility recorded by the endpoint probes.
    """
    return bool(name) and any(k in name.lower() for k in GPT_KEYWORDS)

#: Claude Code request-header and stream-event idle limits. The pinned
#: 2.1.250 binary clamps its separate BYTE watchdog to 30 minutes even
#: when its environment says 2 hours. Disable that shorter watchdog;
#: retain the 2-hour event watchdog and bridge upstream read timeout.
CLAUDE_WATCHDOG_ENV = {
    # Bun's independent fetch socket-idle default is five minutes (rounded
    # by its timer wheel). Seconds here, unlike the CLI's millisecond pins.
    "BUN_CONFIG_HTTP_IDLE_TIMEOUT": "7200",
    # Streaming SDK timeout covers receiving response headers, not the
    # entire response body. Non-streaming attempts must finish in it.
    "API_TIMEOUT_MS": "7200000",
    "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "7200000",
    "CLAUDE_ENABLE_BYTE_WATCHDOG": "0",
    # Kept explicit for launch parity; the byte watchdog is disabled.
    "CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS": "7200000",
    # Idle UI notification only; this does not stop model inference.
    "CLAUDE_CODE_IDLE_THRESHOLD_MINUTES": "120",
    "CLAUDE_ENABLE_STREAM_WATCHDOG": "1",
}
