"""Command-line interface: argparse setup + cross-flag validation."""

import argparse
import os

from .config import (DEFAULT_API_KEY, DEFAULT_API_URL, DEFAULT_DOCKER_MEMORY,
                     DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MODEL,
                     DEFAULT_SAMPLE_INTERVAL,
                     DIFFICULTY_LEVELS, TARGET_LEVEL_LABELS, TASK_TIMEOUT,
                     is_anthropic_backend_url, is_anthropic_protocol)
from .environments import parse_memory_limit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Code Golf Benchmark — Agent Bridge Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --max-output-tokens 3000000 --limit 3
  python run.py --agent codex --max-output-tokens 3000000 --all
  python run.py --max-output-tokens 3000000 --limit 3 --dry-run
  python run.py --agent codex --model deepseek-v4-pro --max-output-tokens 3000000 --all
  python run.py --max-output-tokens 3000000 --tasks 1,2,3
  python run.py --dataset extra --tasks 1,2,3 --dry-run
  python run.py --max-output-tokens 3000000 --difficulty hard --limit 10
  python run.py --max-output-tokens 3000000 --sample-interval 2000 --prompt /path/to/custom_prompt.md --all
  CG_API_KEY=sk-xxx python run.py --max-output-tokens 3000000 --all
        """,
    )

    # ── Agent ────────────────────────────────────────────────────────────
    # Docker is the ONLY mode (local was removed 2026-08-28) — no --mode flag.
    parser.add_argument(
        "--agent", type=str, default="claude-code",
        choices=["claude-code", "codex", "custom"],
        help="Agent CLI to use (default: claude-code). Use 'custom' with "
             "--agent-cmd for your own agent binary.",
    )
    parser.add_argument(
        "--agent-cmd", type=str, default=None, metavar="BINARY",
        help="(Required with --agent custom) Path or name of the custom "
             "agent CLI binary (e.g., 'my-agent').",
    )
    parser.add_argument(
        "--agent-args", type=str, default="", metavar="ARGS",
        help="(Optional with --agent custom) Extra CLI arguments passed "
             "before the prompt (space-separated).",
    )
    parser.add_argument(
        "--agent-protocol", type=str, default="openai-responses",
        choices=["openai-responses", "openai", "anthropic"],
        help="(Optional with --agent custom) API protocol the custom agent "
             "speaks. Determines bridge env vars. Default: openai-responses; openai is a deprecated alias.",
    )
    # ── Model ───────────────────────────────────────────────────────────
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"Backend model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-url", type=str, default=DEFAULT_API_URL,
        help="Backend model API URL. OpenAI-compatible by default "
             "(e.g. 'https://api.deepseek.com/v1'); an Anthropic-format "
             "endpoint (e.g. 'https://api.deepseek.com/anthropic') is "
             "supported for Anthropic-protocol agents (claude-code, or "
             "--agent custom --agent-protocol anthropic).",
    )
    parser.add_argument(
        "--api-key", type=str, default=DEFAULT_API_KEY,
        help="API key for the backend model",
    )

    # ── Task selection ──────────────────────────────────────────────────
    parser.add_argument(
        "--dataset", choices=("base", "extra"), default="base",
        help="Task set: base (96 selected tasks, default) or extra (24 random tasks)",
    )
    parser.add_argument("--all", action="store_true",
                        help="Ignore --limit for the selected dataset")
    parser.add_argument("--limit", type=int, default=None, help="Run first N tasks in the selected manifest")
    parser.add_argument(
        "--tasks", type=str, default=None,
        help="Comma-separated IDs in the selected dataset (base: 1–96; extra: 1–24). "
             "See arc_task_id in the manifest for original task IDs.",
    )
    parser.add_argument(
        "--difficulty", type=str, default=None,
        choices=list(DIFFICULTY_LEVELS),
        help="Filter by difficulty: " + "/".join(DIFFICULTY_LEVELS),
    )
    parser.add_argument(
        "--target-level", type=str, default="hard",
        choices=list(TARGET_LEVEL_LABELS),
        help="Target byte-count difficulty (scoring is BYTES, utf-8 file "
             "size): "
             + ", ".join(f"{k}={v}" for k, v in TARGET_LEVEL_LABELS.items())
             + ". Default: hard.",
    )
    parser.add_argument(
        "--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS,
        metavar="TOKENS",
        help="Per-task cap on cumulative OUTPUT (completion) tokens "
             f"(default: {DEFAULT_MAX_OUTPUT_TOKENS:,}). The benchmark's "
             "standard is output-token spend (2026-08-31: the old "
             "total-token budget is gone — prompt tokens just grow with "
             "the conversation and no longer force an early cutoff). "
             "The cap is a SAFETY bound, not a mid-run scare: the agent "
             "gets ONE synthetic \"OUTPUT TOKEN CAP REACHED — RUN "
             "TERMINATING\" turn, then requests are cut off, and the "
             "shortest valid .py file in workdir/ is salvaged. The "
             "progress curve is sampled every --sample-interval output "
             "tokens regardless, so a cap-triggered end still yields "
             "the full curve.",
    )
    parser.add_argument(
        "--sample-interval", type=int, default=DEFAULT_SAMPLE_INTERVAL,
        metavar="TOKENS",
        help="Output-token sampling interval: every N output tokens the "
             "harness records the current best (shortest) candidate in "
             "workdir/ via per-file detection inside the container → the "
             "per-task curve output_tokens → best_code_bytes "
             f"(progress_curve.json). Default: {DEFAULT_SAMPLE_INTERVAL:,} "
             "(frequent enough to resolve the early improvement phase; "
             "raise it for cheaper runs).",
    )
    # ── External prompt ──────────────────────────────────────────────
    parser.add_argument(
        "--prompt", type=str, default=None, metavar="FILE",
        help="Path to an external prompt file. When given, the file is "
             "installed as an immutable per-run copy under "
             "Start_test/.prompts/ and injected AS-IS — under its "
             "original name (e.g. Prompt2.md), single copy — into the "
             "workspace / container; its content is given to the agent "
             "as the task instruction. "
             "Without --prompt the shared Start_test/Prompt.md is used "
             "the same way. The shared Prompt.md is never modified and "
             "nothing is restored, so concurrent runs with different "
             "prompts cannot interfere and a hard kill leaves no stale "
             "state.",
    )

    # ── Runtime ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--timeout", type=float, default=TASK_TIMEOUT,
        help=f"Per-task timeout in seconds (default: {TASK_TIMEOUT})",
    )
    parser.add_argument(
        "--parallel", type=int, default=1, metavar="N",
        help="Number of tasks to run concurrently (default: 1 = sequential). "
             "Docker mode auto-caps to the VM's RAM and CPU (2026-09-01). "
             "Keep N within the backend's API concurrency quota — parallel "
             "tasks share one backend endpoint (~N concurrent requests).",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, metavar="N",
        help="Number of times to run each task (default: 1). Every run is "
             "independent (fresh Docker container) and its artifacts and "
             "results are stored separately under <task>/run_<NN>/.",
    )
    parser.add_argument(
        "--docker-memory", type=str, default=DEFAULT_DOCKER_MEMORY,
        metavar="SIZE",
        help=f"Per-container Docker memory limit (default: {DEFAULT_DOCKER_MEMORY}; accepts "
             "'2g'/'1536m'/'1.5g'). The agent CLI's real peak stays well "
             "under 1 GB for these transcripts — a modest cap keeps the "
             "sandbox VM from OOMing under parallelism. In docker mode, "
             "the effective parallelism is auto-capped to what the VM's "
             "total memory can safely support.",
    )
    parser.add_argument(
        "--no-docker-firewall", action="store_true",
        help="Disable the container egress firewall (default ON). With "
             "the firewall, each container may reach ONLY the host "
             "bridge plus DNS resolution (the agent CLI's startup needs "
             "it; DNS alone cannot fetch solution content — all other "
             "outbound traffic, incl. curl to any web host, is DROPPED "
             "by iptables), so Bash+curl solution-lookup is impossible "
             "while the bridge keeps working. Requires iptables in the "
             "image; the agent container gets only NET_ADMIN/NET_RAW "
             "(not --privileged) plus no-new-privileges, which was verified "
             "to run iptables while preventing :ro host-bind remounts.",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: external Benchmark3_Runs directory; CG_RUNS_ROOT overrides)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview what would be run without executing",
    )

    # ── Debugging ────────────────────────────────────────────────────────
    parser.add_argument(
        "--debug", action="store_true",
        help="Verbose diagnostics (patch application, bridge chatter) to "
             "stdout / --log-file",
    )
    parser.add_argument(
        "--log-file", type=str, default=None, metavar="PATH",
        help="Append diagnostic log lines to this file (UTF-8)",
    )

    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Cross-flag validation; ``parser.error`` on invalid combinations."""
    # ── Validate custom agent requirements ────────────────────────────
    if args.agent_protocol == "openai":
        print("[WARN] --agent-protocol openai now means openai-responses; Chat is unsupported")
        args.agent_protocol = "openai-responses"

    if args.agent == "custom" and not args.agent_cmd:
        parser.error("--agent-cmd BINARY is required when using --agent custom")

    # ── Validate output-token cap (must be positive; 0 would silently
    #    disable the cap gate AND the progress sampler — both keyed off
    #    usage accounting — so it is rejected outright) ───────────────
    if args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be a positive token count "
                     "per task (unlimited runs are not allowed — see "
                     "--max-output-tokens help)")

    # ── Validate sampling interval (0 disables sampling; negative is
    #    meaningless) ─────────────────────────────────────────────────
    if args.sample_interval < 0:
        parser.error("--sample-interval must be >= 0 (0 disables "
                     "progress sampling)")

    # ── Validate repeat count ─────────────────────────────────────────
    if args.limit is not None and args.limit<0:
        parser.error('--limit must be >= 0')
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")

    # ── Validate parallelism (a negative/zero value would silently
    #    degrade to sequential mode in main) ───────────────────────────
    if args.parallel < 1:
        parser.error("--parallel must be >= 1")

    # ── Validate docker memory limit ───────────────────────────────────
    if args.docker_memory:
        try:
            if parse_memory_limit(args.docker_memory) <= 0:
                parser.error("--docker-memory must be positive")
        except ValueError as e:
            parser.error(str(e))

    # ── API key placeholder guard: "<your-api-key>" is the config
    #    default, not a credential — a run with it burns requests
    #    against 401s.  Skipped for --dry-run (no requests are made).
    #    An EMPTY CG_API_KEY env var counts as unset — otherwise
    #    it slips past this check (args.api_key == "") and every request
    #    dies on a 401.
    if (not args.api_key
            or args.api_key == "<your-api-key>") \
            and not os.environ.get("CG_API_KEY") \
            and not getattr(args, "dry_run", False):
        parser.error(
            "no API key set: --api-key is the placeholder "
            "'<your-api-key>'. Pass --api-key or set CG_API_KEY."
        )

    # ── URL protocol guard: an Anthropic-format --api-url must match an
    #    Anthropic-protocol agent.  The bridge relays every agent request
    #    SAME-PROTOCOL (zero translation): OpenAI chat completions /
    #    Responses for OpenAI-protocol agents (codex / custom-openai),
    #    Anthropic Messages for Anthropic-protocol agents (claude-code /
    #    custom-anthropic).  An Anthropic-format endpoint (e.g. DeepSeek's
    #    https://api.deepseek.com/anthropic) only speaks Anthropic
    #    Messages, so the pairings are: Anthropic agent + Anthropic-format
    #    URL, or OpenAI agent + OpenAI-compatible URL (the comment once
    #    claimed the bridge "renders a translated request" — there is no
    #    translation layer, only protocol-aligned relay).
    #
    #    The mismatch is REJECTED on PROTOCOL grounds: the OpenAI wire
    #    shapes are not valid requests for an Anthropic-Messages-only
    #    endpoint, and the harness has no translation layer by design.
    #    (The original rationale additionally cited an API behavior —
    #    DeepSeek ignoring a bare ``thinking.enabled`` and a run
    #    proceeding without reasoning, verified 2026-08-29 — which
    #    re-verification on 2026-10-06 showed is NO LONGER TRUE: the
    #    bare form is honored now.  Endpoint behaviors drift; the
    #    protocol mismatch does not, which is why the guard stays.)
    #    The MIRROR direction (an Anthropic-protocol agent + a
    #    non-Anthropic URL, e.g. claude-code with
    #    https://api.deepseek.com/v1) is caught at startup by
    #    probe.probe_anthropic_support, not here.
    if is_anthropic_backend_url(args.api_url) and not is_anthropic_protocol(
            args.agent, args.agent_protocol):
        parser.error(
            f"--api-url {args.api_url!r} is an ANTHROPIC-format endpoint "
            "(Anthropic Messages only), but this agent speaks the OpenAI "
            "protocol — the endpoint cannot serve this agent's requests "
            "(the bridge relays same-protocol; there is no translation "
            "layer by design). Pair Anthropic-format endpoints with "
            "Anthropic-protocol agents: --agent claude-code (or --agent "
            "custom --agent-protocol anthropic). For this agent use the "
            "OpenAI-compatible URL instead, e.g. 'https://api.deepseek.com/v1'."
        )

    # ── Parse --tasks into ints (validated here, consumed by main) ─────
    if args.tasks:
        try:
            args.task_ids = [int(x.strip()) for x in args.tasks.split(",")
                             if x.strip()]
        except ValueError:
            parser.error(f"--tasks must be comma-separated integers, "
                         f"got {args.tasks!r}")
    else:
        args.task_ids = None
