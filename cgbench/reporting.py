"""Run header / summary printing, dry-run preview, per-task status icons,
and summary JSON saving."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from . import __version__ as _version
from . import dataset as _dataset
from . import environments as _env
from .config import (DEFAULT_IMAGE, TARGET_LEVEL_LABELS, VERIFY_TIMEOUT,
                     GLM_CC_TRUNCATION_RESUMES, is_glm_family)
from .artifacts import atomic_json
from .evidence import public_url
from .run_state import unfinished_items
from .scoring import summarize
from .claude_resume import summarize_recovery_events


def _cli_resume(result):
    stored=result.get('cli_recovery') or {}
    return {**summarize_recovery_events(stored.get('events') or []),**stored} if stored else {}


def _resume_description(info):
    maximum=info.get('max_resumes')
    limit=str(maximum) if maximum is not None else '?'
    return (f"CC+GLM resume={info.get('resumes',0)}/{limit}, "
            f"{info.get('outcome','exhausted' if info.get('exhausted') else 'observed')}")


def _completed(result):
    return result.get('completion_status', 'completed' if result.get('status') == 'ok' else 'incomplete') == 'completed'


def _passed(result):
    return _completed(result) and bool(result.get('passed'))


def print_header(framework: str, model_name: str, api_url: str,
                 n_tasks: int, timeout: float,
                 target_level: str = "hard", max_output_tokens: int = 0,
                 sample_interval: int = 0, repeat: int = 1) -> None:
    """Print the run configuration header."""
    print("=" * 70)
    print("  Code Golf Benchmark — Agent Bridge Runner")
    print(f"  Start:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("  Mode:        docker")
    print(f"  Agent:       {framework}")
    if framework=='claude-code' and is_glm_family(model_name):
        print(f"  CC+GLM resume: up to {GLM_CC_TRUNCATION_RESUMES} extra CLI starts/task "
              "(output-limit recovery)")
    print(f"  Target:      {target_level} [{TARGET_LEVEL_LABELS.get(target_level, target_level)}]")
    if max_output_tokens > 0:
        print(f"  Output cap:  {max_output_tokens:,} output tokens/task")
    else:
        print("  Output cap:  none")
    if sample_interval > 0:
        print(f"  Sampling:    every {sample_interval:,} output tokens "
              f"(best code in workdir/)")
    else:
        print("  Sampling:    disabled")
    print(f"  Model:       {model_name}")
    print(f"  API:         {api_url}")
    print(f"  Image:       {DEFAULT_IMAGE}")
    print(f"  Tasks:       {n_tasks}")
    if repeat > 1:
        print(f"  Runs:        {repeat} per task ({n_tasks * repeat} executions)")
    print(f"  Timeout:     {timeout}s ({timeout / 3600:.0f}h)")
    print("=" * 70)


def _aggregate_results(results: List[Dict]) -> Dict:
    """Shared aggregation for the console summary and the JSON summary.

    Single source of truth for passed/failed/error counts, the difficulty
    breakdown, token/cost totals, and the per-run breakdown — previously
    recomputed by hand in both print_summary and save_summary.
    """
    n_passed = sum(1 for r in results if _passed(r))
    n_failed = sum(1 for r in results
                   if _completed(r) and not _passed(r))
    n_not_started = sum(r.get('completion_status') == 'not_started' for r in results)
    n_error = sum(1 for r in results if not _completed(r) and r.get('completion_status') != 'not_started')

    diff_stats: Dict[str, Dict] = {}
    for r in results:
        d = r.get("difficulty", "unknown")
        if d not in diff_stats:
            diff_stats[d] = {"total": 0, "passed": 0, "bytes": 0}
        diff_stats[d]["total"] += 1
        if _passed(r):
            diff_stats[d]["passed"] += 1
            diff_stats[d]["bytes"] += r.get("code_bytes", 0)

    total_prompt = sum(r.get("prompt_tokens", 0) for r in results)
    total_completion = sum(r.get("completion_tokens", 0) for r in results)
    total_all = sum(r.get("total_tokens", 0) for r in results)
    incomplete_output = sum(
        (r.get("usage_observation") or {}).get("output_tokens_complete") is False
        for r in results)
    unknown_output = sum(
        (r.get("usage_observation") or {}).get("output_tokens_complete") is None
        for r in results)

    # Progress-curve aggregate: how many sampled (output-token → best
    # bytes) points the whole run produced.
    total_curve_points = sum(
        len((r.get("progress_curve") or {}).get("points") or [])
        for r in results)

    n_runs = max((r.get("run_idx", 1) for r in results), default=1)
    per_run: Dict[str, Dict] = {}
    if n_runs > 1:
        for run_idx in range(1, n_runs + 1):
            rs = [r for r in results if r.get("run_idx", 1) == run_idx]
            per_run[f"run_{run_idx:03d}"] = {
                "total": len(rs),
                "passed": sum(1 for r in rs if _passed(r)),
                "failed": sum(1 for r in rs
                              if _completed(r) and not _passed(r)),
                "error": sum(1 for r in rs if not _completed(r) and r.get('completion_status') != 'not_started'),
                'not_started': sum(r.get('completion_status') == 'not_started' for r in rs),
                "bytes": sum(r.get("code_bytes", 0) for r in rs if _passed(r)),
                "total_tokens": sum(r.get("total_tokens", 0) for r in rs),
            }

    resume_infos=[info for result in results if (info:=_cli_resume(result))]
    return {
        "n_passed": n_passed, "n_failed": n_failed, "n_error": n_error,
        'n_not_started': n_not_started, 'unfinished': unfinished_items(results),
        'end_reasons': {reason: sum(r.get('end_reason', 'unknown') == reason for r in results)
                        for reason in sorted({r.get('end_reason', 'unknown') for r in results})},
        "diff_stats": diff_stats,
        "total_prompt": total_prompt, "total_completion": total_completion,
        "total_all": total_all,
        "usage_observation": {
            "incomplete_output_runs": incomplete_output,
            "unknown_output_runs": unknown_output,
            "output_tokens_complete": not (incomplete_output or unknown_output),
            "output_tokens_semantics": "reported" if not (incomplete_output or unknown_output)
                                       else "reported_lower_bound",
        },
        "n_runs": n_runs, "per_run": per_run,
        "total_curve_points": total_curve_points,
        'cli_recovery':{
            'tasks_with_recovery_records':len(resume_infos),
            'tasks_with_resume':sum(info.get('resumes',0)>0 for info in resume_infos),
            'total_resumes':sum(info.get('resumes',0) for info in resume_infos),
            'exhausted_tasks':sum(bool(info.get('exhausted')) for info in resume_infos)},
        "success_metrics": summarize(results),
    }


def print_summary(results: List[Dict], total_elapsed: float,
                 max_output_tokens: int = 0,
                 sample_interval: int = 0) -> None:
    """Print the results summary with difficulty breakdown and token usage."""
    _agg = _aggregate_results(results)
    n_passed, n_failed, n_error = _agg["n_passed"], _agg["n_failed"], _agg["n_error"]
    total_bytes = sum(r.get("code_bytes", 0) for r in results if _passed(r))

    # Token aggregate
    total_prompt, total_completion = _agg["total_prompt"], _agg["total_completion"]
    total_all = _agg["total_all"]
    n_at_cap = sum(1 for r in results if r.get("output_cap_reached", False))

    print(f"\n{'=' * 70}")
    print("  RUN FINISHED")
    print(f"  End:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Elapsed:   {total_elapsed / 3600:.1f}h")
    print(f"  Passed:    {n_passed}/{len(results)}")
    print(f"  Completed: {_agg['success_metrics']['completed']}/{len(results)}")
    print(f"  Failed:    {n_failed}/{len(results)}")
    print(f"  Error:     {n_error}/{len(results)}")
    print(f"  Not started: {_agg['n_not_started']}/{len(results)}")
    if _agg['unfinished']:
        print('  Unfinished tasks:')
        for item in _agg['unfinished']:
            print(f"    {item['dataset']} #{item['seq_num']} (task_id={item['task_id']}, "
                  f"run={item['run_idx']}): {item['end_reason']} — {item['run_label']}")
    print(f"  End reasons: {_agg['end_reasons']}")
    recovery=_agg['cli_recovery']
    if recovery['tasks_with_recovery_records']:
        print(f"  CC+GLM resume: {recovery['tasks_with_resume']} tasks, "
              f"{recovery['total_resumes']} extra resumes, {recovery['exhausted_tasks']} exhausted")
        for result in results:
            info=_cli_resume(result)
            if info.get('resumes',0)>0 or info.get('exhausted'):
                label=result.get('run_label') or f"task {result.get('seq_num',result.get('task_id','?'))}"
                print(f"    {label}: {_resume_description(info)}")
    if n_passed > 0:
        print(f"  Total bytes: {total_bytes} (avg {total_bytes / n_passed:.0f})")

    # ── Crash / salvage summary ───────────────────────────────────────
    n_crashed = sum(1 for r in results if r.get("crashes", 0) > 0)
    n_salvaged = sum(1 for r in results if r.get("salvaged", False))
    total_crashes = sum(r.get("crashes", 0) for r in results)
    if n_crashed > 0 or n_salvaged > 0:
        print("\n  ── Stability ──")
        print(f"  Tasks w/ crashes:  {n_crashed}/{len(results)}")
        print(f"  Total crashes:     {total_crashes}")
        print(f"  Salvaged results:  {n_salvaged}/{len(results)}")

    # ── Egress-firewall visibility ───────────────────────────────────
    # A container whose firewall failed/skipped is a run where the
    # second line of "no web lookup" defense is gone — the summary must
    # show it, not bury it in logs.
    _fw_counts: Dict[str, int] = {}
    for r in results:
        _k = r.get("egress_firewall", "unknown")
        _fw_counts[_k] = _fw_counts.get(_k, 0) + 1
    if _fw_counts.get("active", 0) < len(results):
        print("\n  ── Egress Firewall ──")
        for _k in ("active", "failed", "skipped", "off", "unknown"):
            if _fw_counts.get(_k):
                print(f"  {_k:8s}: {_fw_counts[_k]}/{len(results)}")

    # Token summary
    if not _agg["usage_observation"]["output_tokens_complete"]:
        _obs = _agg["usage_observation"]
        print("\n  Output usage incomplete: reported totals are lower bounds "
              f"({_obs['incomplete_output_runs']} incomplete, "
              f"{_obs['unknown_output_runs']} unknown runs)")
    if total_all > 0:
        print("\n  ── Token Usage ──")
        print(f"  Prompt:         {total_prompt:>12,} tokens")
        print(f"  Completion:     {total_completion:>12,} tokens")
        print(f"  Total:          {total_all:>12,} tokens")
        if max_output_tokens > 0:
            print(f"  Output cap:     {max_output_tokens:>12,} tokens  "
                  f"({n_at_cap} tasks at cap)")
        if sample_interval > 0:
            print(f"  Curve points:   {_agg['total_curve_points']:>12,}  "
                  f"(sampled every {sample_interval:,} output tokens)")
        if n_passed > 0:
            avg_tok = total_all / len(results)
            print(f"  Avg / task:     {avg_tok:>12,.0f} tokens")

    print(f"{'=' * 70}")

    # Difficulty breakdown
    diff_stats = _agg["diff_stats"]

    if diff_stats:
        print(f"\n{'─' * 50}")
        print("  By Difficulty")
        print(f"{'─' * 50}")
        for d, s in sorted(diff_stats.items()):
            rate = s["passed"] / s["total"] * 100 if s["total"] > 0 else 0
            avg_b = s["bytes"] / s["passed"] if s["passed"] > 0 else 0
            print(f"  {d:10s}: {s['passed']:2d}/{s['total']:2d} "
                  f"({rate:.0f}%)  avg {avg_b:.0f}B")

    # ── Per-run breakdown (when --repeat > 1) ─────────────────────────
    # Reads the per-run aggregates computed by _aggregate_results (single
    # source of truth — previously recomputed by hand here).
    n_runs = _agg["n_runs"]
    if n_runs > 1:
        print(f"\n{'─' * 50}")
        print(f"  Per-Run Breakdown ({n_runs} runs)")
        print(f"{'─' * 50}")
        for run_idx in range(1, n_runs + 1):
            rs = _agg["per_run"][f"run_{run_idx:03d}"]
            p = rs["passed"]
            e = rs["error"]
            not_started = rs['not_started']
            ok = rs["total"] - e - not_started
            avg_b = rs["bytes"] / p if p else 0
            rate = p / rs["total"] * 100 if rs["total"] else 0
            print(f"  run {run_idx:02d}: {p:2d}/{rs['total']:2d} passed "
                  f"({rate:.0f}%)  {ok - p:2d} failed  {e:2d} errors  {not_started:2d} not started  "
                  f"avg {avg_b:.0f}B")


def save_summary(results: List[Dict], args: argparse.Namespace,
                 total_elapsed: float, output_dir: Path) -> None:
    """Save results as structured JSON."""
    _agg = _aggregate_results(results)
    n_passed, n_failed, n_error = _agg["n_passed"], _agg["n_failed"], _agg["n_error"]
    diff_stats = _agg["diff_stats"]
    total_prompt, total_completion = _agg["total_prompt"], _agg["total_completion"]
    total_all = _agg["total_all"]
    per_run, n_runs = _agg["per_run"], _agg["n_runs"]

    # Prompt provenance (E-fix): record WHICH prompt file actually fed
    # the instructions (Prompt.md vs a --prompt copy) plus a content
    # hash, so runs are reproducible and prompt drift (e.g. the CLAUDE.md
    # "agent team" clause missing from the injected Prompt.md) can't go
    # unnoticed after the fact.
    _prompt_sha = _dataset.prompt_sha256()
    _prompt_sha_legacy = _prompt_sha[:12]
    _trusted = getattr(args, "trusted_snapshot", None)
    _manifest_rel = ""
    _manifest_sha = ""
    if _trusted is not None:
        _manifest_path = getattr(_trusted, "manifest_path", None)
        if _manifest_path is not None:
            try:
                _manifest_rel = str(_manifest_path.relative_to(output_dir))
            except ValueError:
                _manifest_rel = str(_manifest_path)
            try:
                import hashlib
                _manifest_sha = hashlib.sha256(
                    _manifest_path.read_bytes()).hexdigest()
            except OSError:
                _manifest_sha = ""

    summary = {
        "mode": "docker",
        "summary_schema": 2,
        "version": _version,
        "dataset": args.dataset,
        "prompt_file": _dataset.prompt_file().name,
        "prompt_name": _dataset.prompt_name(),
        # Keep the historical 12-hex prefix for existing consumers; the
        # full digest is the new provenance field.
        "prompt_sha256": _prompt_sha_legacy,
        "prompt_sha256_full": _prompt_sha,
        "trusted_manifest": _manifest_rel,
        "trusted_manifest_sha256": _manifest_sha,
        "framework": args.agent,
        "model": args.model,
        'request_identity_policy':{'wire_model_pinned':True,'model':args.model,
            'client_executable_authenticated':False,'credential_scope':'trial container',
            'server_model_identity_verified':False},
        "api_url": public_url(args.api_url),
        "timeout": args.timeout,
        "target_level": getattr(args, "target_level", None),
        "verify_timeout": getattr(args, "verify_timeout", VERIFY_TIMEOUT),
        "docker_memory": getattr(args, "docker_memory", None),
        "docker_cpu": 2.0,
        "max_output_tokens": getattr(args, "max_output_tokens", 0),
        "sample_interval": getattr(args, "sample_interval", 0),
        'native_stream_recovery': args.agent in ('codex','claude-code'),
        'glm_cc_truncation_resumes': (GLM_CC_TRUNCATION_RESUMES
            if args.agent=='claude-code' and is_glm_family(args.model) else 0),
        "repeat": n_runs,
        "per_run": per_run,
        "total": len(results),
        "passed": n_passed,
        "failed": n_failed,
        "error": n_error,
        'not_started': _agg['n_not_started'], 'unfinished': _agg['unfinished'],
        'end_reasons': _agg['end_reasons'], 'planned_denominator': len(results),
        'effective_parallel': getattr(args, 'effective_parallel', args.parallel),
        'startup_interval_s': getattr(args, 'startup_interval_s', 0),
        "total_elapsed_s": total_elapsed,
        "token_usage": {
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_all,
        },
        "usage_observation": _agg["usage_observation"],
        "progress_curve_points": _agg["total_curve_points"],
        'cli_recovery': _agg['cli_recovery'],
        "by_difficulty": diff_stats,
        "success_metrics": _agg['success_metrics'],
        "egress_firewall": {
            _k: sum(1 for r in results
                    if r.get("egress_firewall") == _k)
            for _k in ("active", "failed", "skipped", "off", "unknown")
        },
        "responses_probe": getattr(args, "responses_probe", "skipped"),
        "anthropic_probe": getattr(args, "anthropic_probe", "skipped"),
        # GPT strength-pin capability (2026-10-11) — rolled into the
        # summary like the two protocol probes, so a recorded run says
        # whether the model's effort grid was verified at startup.
        "effort_probe": getattr(args, "effort_probe", "skipped"),
        "results": results,
    }
    summary["image"] = DEFAULT_IMAGE
    if _trusted is not None and getattr(_trusted, "image_id", None):
        summary["image_id"] = _trusted.image_id

    # ── Custom-agent metadata (routing verification in analysis scripts) ──
    if getattr(args, "agent", "") == "custom":
        summary["agent_cmd"] = getattr(args, "agent_cmd", "") or ""
        summary["agent_protocol"] = getattr(args, "agent_protocol", "") or "openai"

    summary_path = output_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(summary_path, summary)
    print(f"\nSummary: {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Dry-run preview / per-task status icon
# ═══════════════════════════════════════════════════════════════════════════

def _run_dry_run(args, records: List[Dict]) -> None:
    """Preview what a real run would execute (no adapter, no patches)."""
    print(f"\n[Dry run] Dataset: {args.dataset} ({len(records)} tasks)")
    print("Task mounts:")
    for r in records[:10]:
        label = _dataset.task_label(r["seq_num"], r["task_id"])
        vols = _env.build_docker_volumes(r)
        print(f"\n  {label} (original {r['arc_task_id']}, {r['difficulty']}):")
        for host, spec in vols.items():
            print(f"    {host} → {spec['bind']} ({spec['mode']})")
    if len(records) > 10:
        print(f"  ... and {len(records) - 10} more tasks")
    print("\n[Policy] DISABLED at the architecture level (any protocol): "
          "spawn tools (Agent / Workflow / codex multi-agent) and web "
          "tools (WebSearch / WebFetch / web_search) are stripped from "
          "every bridge request — the model never sees them; the prompt "
          "states no subagents and no web lookups.")


def _result_icon(result: Dict) -> str:
    core=_base_result_icon(result)
    info=_cli_resume(result)
    return f'{core} [{_resume_description(info)}]' if info else core


def _base_result_icon(result: Dict) -> str:
    """One-line status icon for a task result.

    PASS/FAIL/ERR + the crash/salvage decorations, in a single
    place — the three branches used to be inlined in the run loop.
    """
    status = result.get("status", "unknown")
    if result.get('completion_status') == 'not_started':
        return f"NOT STARTED ({result.get('end_reason')})"
    if result.get('completion_status') == 'incomplete':
        return f"INCOMPLETE ({result.get('end_reason')})"
    error = result.get("error", "")
    crashes = result.get("crashes", 0)
    if status == "ok" and result.get("passed", False):
        _core = f"PASS ({result.get('code_bytes', 0)}B)"
        if result.get("salvaged", False) and crashes > 0:
            return f"{_core} ♻salvaged 💥crash={crashes}x"
        if result.get("salvaged", False):
            return f"{_core} ♻salvaged"
        if crashes > 0:
            return f"{_core} 💥crash={crashes}x"
        return _core
    if status == "ok":
        _core = f"FAIL ({error[:50] if error else 'verify failed'})"
        return f"{_core} 💥crash={crashes}x" if crashes > 0 else _core
    _core = f"ERR  ({error[:50] if error else 'exception'})"
    return f"{_core} 💥crash={crashes}x" if crashes > 0 else _core
