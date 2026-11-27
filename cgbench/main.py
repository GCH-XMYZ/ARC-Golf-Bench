"""Orchestration entry for the Code Golf benchmark runner.

``python run.py`` → ``cgbench.main.main``.  Mirrors the original
monolithic ``main()`` call order exactly (patch order, dry-run behavior,
artifact layout, summary writing), plus the debuggability additions
(UTF-8 console, --debug/--log-file).

This file only SEQUENCES the steps; the helpers live in their owning
modules: dataset.py (startup prep / prompt state), reporting.py
(dry-run preview / status icons / summary),
tracing.py (per-trial bridge-log merge),
logging_utils.py (console setup).
"""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from . import batch as _batch
from .run_state import RunState
from .evidence import exception_record, public_url
from . import cli as _cli
from . import dataset as _dataset
from . import environments as _env
from . import reporting as _reporting
from . import runner as _runner
from .config import (SCRIPT_DIR, VERIFY_TIMEOUT, is_anthropic_backend_url,
                     is_anthropic_protocol, is_gpt_family, is_deepseek_family,
                     is_glm_family, is_qwen_family)
from .logging_utils import (configure_logging, log, setup_console_utf8)
from .param_policy import GPT_RESPONSES_EFFORT
from .probe import (probe_anthropic_support, probe_reasoning_effort_support,
                    probe_responses_support)


def main() -> None:
    # ── UTF-8 console + logging plumbing (before any output) ──────────
    setup_console_utf8()

    parser = _cli.build_parser()
    args = parser.parse_args()
    _cli.validate_args(parser, args)
    # Expose the effective verify watchdog in the same args object used by
    # the summary, so run_state/summary provenance cannot drift.
    args.verify_timeout = VERIFY_TIMEOUT

    configure_logging(debug=args.debug, log_file=args.log_file)
    log("info", f"started: mode=docker agent={args.agent} "
                f"model={args.model}")

    # ── Export the backend model for custom agents (they read
    #    CG_MODEL; setdefault keeps an explicit user env winning).
    os.environ.setdefault("CG_MODEL", args.model)

    # ── Startup prep (dataset.py): external prompt install (per-process
    #    copy; the shared Prompt.md is never swapped, so concurrent runs
    #    with different --prompt files can't race each other) ─────────
    _dataset._install_prompt(args)

    # ── Resolve output directory (created only when we actually run) ────
    from . import config as _config
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.dataset == "extra":
        output_dir = _config.RUNS_ROOT / "cgbench_outputs_extra"
    else:
        output_dir = _config.RUNS_ROOT / "cgbench_outputs"

    # ── Load & filter dataset ───────────────────────────────────────────
    # --tasks parsing/validation happens in cli.validate_args (args.task_ids).
    _records = _dataset.load_dataset(args.dataset)
    if args.dataset == "extra" and args.task_ids:
        invalid_ids = sorted(set(args.task_ids) - {r["task_id"] for r in _records})
        if invalid_ids:
            parser.error(f"--tasks contains IDs outside the extra dataset: {invalid_ids}")
    if args.all and args.limit:
        print("[INFO] --all overrides --limit; running every task.")

    _records = _dataset.filter_dataset(
        _records,
        task_ids=args.task_ids,
        limit=args.limit if not args.all else None,
        difficulty=args.difficulty,
    )

    if not _records:
        print("No tasks to run (check filters).")
        return

    # ── Dry run: preview WITHOUT touching Docker or the network — the
    #    printed config is pure computation from args and the dataset.
    if args.dry_run:
        _reporting._run_dry_run(args, _records)
        return

    # Persist selected tasks before Docker checks or supplier probes.
    output_dir = _batch.fresh_output(output_dir)
    state = RunState(output_dir, _batch.plans(_records, args), {
        'dataset': args.dataset, 'model': args.model, 'framework': args.agent,
        'api_url': public_url(args.api_url), 'requested_parallel': args.parallel,
        'timeout': args.timeout, 'max_output_tokens': args.max_output_tokens,
        'sample_interval': args.sample_interval,
        'native_stream_recovery': args.agent in ('codex','claude-code'),
        'glm_cc_truncation_resumes': (_config.GLM_CC_TRUNCATION_RESUMES
            if args.agent=='claude-code' and is_glm_family(args.model) else 0),
        'target_level': args.target_level, 'verify_timeout': VERIFY_TIMEOUT,
        'docker_memory': args.docker_memory, 'docker_cpu': 2.0},
        secrets=(args.api_key,))
    stop = threading.Event()
    import signal
    previous = {}
    interrupted = []
    def request_stop(signum, frame):
        interrupted.append(signum)
        stop.set()
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_stop)
    started = time.monotonic()
    try:
        _run_checked(args, _records, output_dir, state, stop, started)
    except BaseException as exc:
        stop.set()
        state.event('batch_exception', failure=exception_record(exc))
        results = state.finalize('cancelled' if interrupted else 'startup_error')
        _batch.report(results, args, time.monotonic()-started, output_dir)
        if isinstance(exc, (SystemExit, KeyboardInterrupt)):
            raise
        log('error', f'batch stopped: {type(exc).__name__}; unfinished tasks saved')
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if interrupted:
        raise SystemExit(128 + interrupted[0])


def _run_checked(args, _records, output_dir, state, stop, started):
    # ── Prerequisite checks (Docker is the only mode) ──────────────────
    _env.check_docker_prerequisites()

    # ── Startup probe: codex + OpenAI-format endpoint must speak the
    #    Responses API.  A chat-only endpoint would fail
    #    mid-task (404 relayed to the CLI, burning retries/tokens) or
    #    degrade silently — probe ONCE at startup and stop with a clear
    #    error instead.  Anthropic-format endpoints are not probed
    #    (codex + anthropic is rejected in validate_args); custom agents
    #    route their own protocol.
    if (args.agent == "codex" or (args.agent == "custom" and args.agent_protocol != "anthropic")) and not is_anthropic_backend_url(args.api_url):
        _probe = probe_responses_support(args.api_url, args.api_key,
                                         args.model)
        args.responses_probe = _probe
        if _probe == "unsupported":
            print(f"[ERROR] backend {args.api_url} does not support the "
                  f"Responses API (probe of {args.api_url}/responses "
                  f"returned 404/405/501) — codex requires it. "
                  f"Use an OpenAI-format endpoint that implements "
                  f"/responses, or an Anthropic-format endpoint with "
                  f"--agent claude-code.")
            sys.exit(1)
        if _probe == "error":
            print(f"[WARN] responses-support probe inconclusive "
                  f"(network error against {args.api_url}/responses) — "
                  f"proceeding; failures will surface per task.")

        # ── Startup probe: the GPT strength pin must be inside THIS
        #    model's effort grid (2026-10-11).  The grid is per model,
        #    not per family — gpt-5.6-luna reaches ``max`` while the
        #    older gpt-5 generation tops out at ``high`` — so a pin the
        #    model does not accept 400s on EVERY turn and the run would
        #    burn its whole output-token budget on retries.  The probe
        #    is free (validation rejects it before inference in both
        #    outcomes — see probe.probe_reasoning_effort_support).
        if any(test(args.model) for test in
               (is_gpt_family, is_deepseek_family, is_glm_family, is_qwen_family)):
            _eff = probe_reasoning_effort_support(
                args.api_url, args.api_key, args.model,
                GPT_RESPONSES_EFFORT)
            args.effort_probe = _eff
            if _eff == "unsupported":
                print(f"[ERROR] model {args.model} does not accept the "
                      f"harness's pinned reasoning effort "
                      f"{GPT_RESPONSES_EFFORT!r} on "
                      f"{args.api_url}/responses — every request would "
                      f"400. Use an endpoint supporting this model's "
                      f"pinned effort. No automatic downgrade is applied.")
                sys.exit(1)
            if _eff == "error":
                print(f"[WARN] reasoning-effort probe inconclusive "
                      f"(network error) — proceeding; a rejected pin "
                      f"will surface per task.")
        else:
            args.effort_probe = "skipped"
    else:
        args.responses_probe = "skipped"
        args.effort_probe = "skipped"

    # ── Startup probe: Anthropic-protocol agents (claude-code, or a
    #    custom agent with --agent-protocol anthropic) need an endpoint
    #    that serves /v1/messages.  Measured 2026-10-06: claude-code
    #    paired with DeepSeek's OpenAI-format URL
    #    (https://api.deepseek.com/v1) 404s on EVERY turn — the bridge
    #    joins the Anthropic path onto the given URL — and no startup
    #    check existed on this side.  Mirror of the codex/responses
    #    probe above: same semantics, same no-token minimal body.
    if is_anthropic_protocol(args.agent, args.agent_protocol):
        _probe = probe_anthropic_support(args.api_url, args.api_key,
                                         args.model)
        args.anthropic_probe = _probe
        if _probe == "unsupported":
            print(f"[ERROR] backend {args.api_url} does not serve the "
                  f"Anthropic Messages API (probe of "
                  f"{args.api_url}/v1/messages returned 404/405/501) — "
                  f"{args.agent} speaks the Anthropic protocol. Use an "
                  f"Anthropic-format endpoint (e.g. "
                  f"'https://api.deepseek.com/anthropic'), or an "
                  f"OpenAI-protocol agent for this endpoint "
                  f"(--agent codex, or --agent custom "
                  f"--agent-protocol openai).")
            sys.exit(1)
        if _probe == "error":
            print(f"[WARN] anthropic-support probe inconclusive "
                  f"(network error against {args.api_url}/v1/messages) — "
                  f"proceeding; failures will surface per task.")
    else:
        args.anthropic_probe = "skipped"

    # ── Freeze trusted task/prompt/judge inputs before any agent starts ──
    # Examples are executed once on the trusted parent; later external
    # judging uses this snapshot and refuses to score if a source changed.
    from . import trusted_assets
    snapshot = trusted_assets.prepare(_records, output_dir, args)
    args.trusted_snapshot = snapshot
    try:
        manifest_rel = str(snapshot.manifest_path.relative_to(output_dir))
    except ValueError:
        manifest_rel = str(snapshot.manifest_path)
    state.config.update(
        trusted_manifest=manifest_rel,
        prompt_sha256=snapshot.prompt_sha256,
        prompt_name=snapshot.prompt_name,
        image_id=snapshot.image_id,
    )
    state.flush()

    # ── Print header ────────────────────────────────────────────────────
    _reporting.print_header(
        framework=args.agent,
        model_name=args.model,
        api_url=args.api_url,
        n_tasks=len(_records),
        timeout=args.timeout,
        target_level=args.target_level,
        max_output_tokens=args.max_output_tokens,
        sample_interval=args.sample_interval,
        repeat=args.repeat,
    )

    if stop.is_set():
        results = state.finalize('cancelled')
    else:
        results = _batch.run_jobs(args, _records, output_dir, state, stop)
    _batch.report(results, args, time.monotonic()-started, output_dir)


if __name__ == "__main__":
    main()
