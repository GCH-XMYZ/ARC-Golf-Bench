"""Single-task runner: thin proxy + DockerEnv + agent CLI.

Each task runs exactly ONE attempt: start the thin bridge proxy, run the
agent CLI inside a Docker container pointed at the proxy, let the
post-run hook verify / salvage ``workdir/Final.py``, then tear down.
Every non-zero exit is converted into a partial result so the hook still
runs — crash tolerance lives here, with no adapter to patch.
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from . import environments as _env
from . import progress as _progress
from .artifacts import atomic_json, file_record
from .evidence import clean, exception_record
from .termination import Termination, NORMAL_ENDS, completion
from .bridge_proxy import BridgeProxy
from .config import (AGENT_LIVENESS_POLL, CONTAINER_WORKDIR,
                     DEFAULT_DOCKER_MEMORY)
from .dataset import task_label
from .scoring import score_result
from .logging_utils import log
from .recorder import TrialRecorder
from .runners import CLAUDE_HOME, CODEX_HOME, build_launch, probe_cmd
from .tracing import (_merge_trial_log, _save_task_artifacts)
from .claude_resume import recovery_summary
from .worker_archive import WORKER_ARCHIVE


@dataclass(frozen=True)
class TaskConfig:
    """Everything a single task run needs beyond the record itself.

    Built once per (task, repeat-index) pair by main — collapses the old
    21-parameter ``_run_one_task_impl`` signature into one object.
    """
    framework: str
    model_name: str
    api_url: str
    api_key: str
    timeout: float
    output_dir: Path
    target_level: str = "hard"
    max_output_tokens: int = 0
    sample_interval: int = 0
    custom_agent_cmd: str = ""
    custom_agent_args: str = ""
    custom_agent_protocol: str = "openai-responses"
    run_subdir: str = ""
    docker_memory_limit: str = DEFAULT_DOCKER_MEMORY
    docker_firewall: bool = True
    backend_health: Any = None
    cancel_event: Any = None
    trusted_snapshot: Any = None


def _crash_count(agent_crashed: bool, output_cap_reached: bool) -> int:
    """1 when the CLI crashed with the output-token cap untouched; 0
    otherwise.

    A non-zero exit CAUSED BY the cap gate is the designed end-of-run
    (the gate 429s the CLI's post-cutoff requests and it gives up) — it
    must not pollute the crash stat.  Only exits with the cap untouched
    count as real crashes.
    """
    return 1 if agent_crashed and not output_cap_reached else 0


def _cap_reached(gate, max_output_tokens: int) -> bool:
    """True when the output-token cap was reached: the gate TRIPPED, or
    cumulative completion is already at/over the cap.

    ``gate.exceeded`` only trips when a request ARRIVES after the
    cumulative crossed the cap — a run whose final response crosses the
    cap and then ends naturally (no further request) would otherwise
    report ``output_cap_reached=False`` with ``completion_tokens >=
    cap``, misclassifying a cap-exhausted exit as a real crash.  Single
    source of truth for the ok path and the exception path.
    """
    return bool(gate and (gate.exceeded
                          or gate.completion_tokens >= max_output_tokens))


class _RunOutcome:
    """Minimal result carrier for the post-run hook (replaces the
    earlier adapter's ``AgentRunResult`` shape the hook reads)."""

    __slots__ = ("output", "metrics")

    def __init__(self, output: str, metrics: Dict[str, Any]) -> None:
        self.output = output
        self.metrics = metrics


def _error_result(record: Dict, error: str, *, elapsed_seconds: float = 0,
                  **extra: Any) -> Dict:
    """A uniform task-error result (single shape for every failure path)."""
    return {
        "task_id": record.get("task_id", "?"),
        "seq_num": record.get("seq_num", 0),
        "difficulty": record.get("difficulty", ""),
        "status": "error",
        'completion_status': 'incomplete', 'end_reason': 'host_exception',
        'solution_status': 'not_evaluated',
        "passed": False,
        "code_bytes": 0,
        "error": error[:500],
        "elapsed_seconds": elapsed_seconds,
        "trace_available": False,
        "crashes": 0,
        **extra,
    }


def _ok_result(record: Dict, *, elapsed: float,
               trace: Any, messages: Any,
               prompt_tokens: int, completion_tokens: int, total_tokens: int,
               max_output_tokens: int, output_cap_reached: bool,
               crashes: int, trial_ids: List[str],
               note: str = "", **extra: Any) -> Dict:
    """Uniform "ok" result shape — mirror of ``_error_result``.

    Both ok paths (clean completion and crash-salvage) assemble the
    SAME ~20-key dict; one constructor keeps them from drifting apart.
    ``extra`` carries the attempt's own fields (passed / code_bytes /
    error / salvaged / progress_curve) where present.
    """
    return {
        "task_id": record.get("task_id", "?"),
        "seq_num": record.get("seq_num", 0),
        "difficulty": record.get("difficulty", ""),
        "status": "ok",
        'completion_status': 'completed', 'end_reason': 'agent_finished',
        "elapsed_seconds": elapsed,
        "trace_available": trace is not None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "max_output_tokens": max_output_tokens,
        "output_cap_reached": output_cap_reached,
        "crashes": crashes,
        "note": note,
        "trial_ids": list(trial_ids),
        "_trace": trace,
        "_messages": messages,
        **extra,
    }


def _collect_partial_records(recorder: Any, sampler: Any) -> Dict[str, Any]:
    """Best-effort ``(_trace, _messages, progress_curve)`` for an ERROR exit.

    All three live HOST-side and outlive any in-container failure, so a
    task that ends on an error path loses nothing by not writing them —
    losing them is pure information loss (30 timed-out tasks shipped no
    trace, no transcript and no curve, which is why their progress
    curves are unrecoverable).

    Guarded per field: artifact capture must never be the reason an error
    result fails to be produced.  Returns only the keys it could fill.
    """
    out: Dict[str, Any] = {}
    for key, getter in (("_trace", lambda: recorder.trace()),
                        ("_messages", lambda: recorder.artifact_messages()),
                        ("progress_curve", lambda: sampler.summary())):
        try:
            out[key] = getter()
        except Exception:
            pass
    return out


# Compatibility name for offline callers; this never selects solution files.
_salvage_artifacts = _collect_partial_records


def post_process_task(result: Dict, run_label: str, output_dir: Path) -> None:
    """Per-task artifact saving, bridge-log merge, and trial-state cleanup.

    The second half of the run pipeline (``run_one_task`` is the first):
    keeps all per-task post-processing in the runner module so main stays
    a thin scheduler.  Every step is guarded — a post-processing failure
    must never turn a finished task into an error result.
    """
    # ── Save per-task trace & messages ─────────────────────────────────
    try:
        saves = _save_task_artifacts(result, run_label, output_dir)
    except Exception as e:
        saves = {'trace.json': {'status': 'error', 'error': str(e)},
                 'messages.json': {'status': 'error', 'error': str(e)}}
        log("warn", f"artifact saving failed for {run_label}: {e!r}")

    # ── Save the progress curve (output tokens → best code bytes) ─────
    # The per-task curve is the benchmark's core artifact:
    # every sampled point + the verified end point, as JSON.
    try:
        _curve = result.get("progress_curve")
        if _curve:
            _task_dir = output_dir / run_label
            _task_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(_task_dir / "progress_curve.json", _curve)
            saves['progress_curve.json'] = {'status': 'saved'}
        else:
            saves['progress_curve.json'] = {'status': 'missing'}
    except Exception as e:
        saves['progress_curve.json'] = {'status': 'error', 'error': str(e)}
        log("warn", f"progress-curve saving failed for {run_label}: {e!r}")

    # ── Merge per-trial upstream-error logs into the task dir ─────────
    _tids = result.get("trial_ids") or []
    _merge_trial_log(output_dir, run_label, _tids,
                     "errors.jsonl", "upstream_errors.jsonl")
    _merge_trial_log(output_dir, run_label, _tids,
                     'failures.jsonl', 'failures.jsonl')

    task_dir = output_dir / run_label
    # A v2 messages.json is a manifest; its database is equally mandatory.
    transcript = result.get('_messages')
    if isinstance(transcript, dict) and transcript.get('format') == 'cgbench.messages.v2':
        name = transcript.get('store', '')
        try:
            if Path(name).name != name or not name.endswith('.sqlite'):
                raise ValueError('Invalid transcript store path')
            from .message_store import load_messages
            reader = load_messages(task_dir)
            if len(reader):
                reader[-1]  # detect a missing store or incomplete final commit
            saves[name] = {'status':'saved', **file_record(task_dir / name)}
        except Exception as exc:
            saves[name or 'message_store'] = {'status':'error', 'error':str(exc)}
    for name in ('trace.json', 'messages.json', 'progress_curve.json', 'workdir.tar.gz',
                 'Final.py', 'hook_result.json', 'agent_stdout.txt'):
        try:
            record = file_record(task_dir / name)
            entry = saves.setdefault(name, {'status': 'saved'})
            entry.update(record)
        except Exception as exc:
            if saves.get(name, {}).get('status') != 'error':
                saves.setdefault(name, {}).update(status='error' if (task_dir / name).exists() else 'missing', error=str(exc))
    try:
        saves['agent_stderr.txt'] = {'status': 'saved', **file_record(task_dir / 'agent_stderr.txt')}
    except Exception as exc:
        saves['agent_stderr.txt'] = {'status': 'missing', 'error': str(exc)}
    # Include all frozen sources and their boundary/judge records, not only
    # the selected valid solution. Agent code cannot write these host paths.
    extra_paths=list((task_dir/'candidates').glob('*.py'))+list((task_dir/'samples').glob('*.json'))
    extra_paths+=list((task_dir/'worker_outputs').glob('*.jsonl'))
    extra_paths += [task_dir/name for name in ('candidate_manifest.json','selection_manifest.json',
                    'external_verification.json', WORKER_ARCHIVE) if (task_dir/name).exists()]
    for path in extra_paths:
        name=path.relative_to(task_dir).as_posix()
        try:saves[name]={'status':'saved',**file_record(path)}
        except Exception as exc:saves[name]={'status':'error','error':str(exc)}
    verification = task_dir / 'external_verification.json'
    if verification.exists():
        try:
            checks = json.loads(verification.read_text(encoding='utf-8'))['results']
            if any(check.get('stdout_save_status') == 'error' for check in checks):
                saves[WORKER_ARCHIVE] = {'status':'error','error':'worker stdout was not fully archived'}
            elif WORKER_ARCHIVE not in saves and any(check.get('stdout_archive') for check in checks):
                saves[WORKER_ARCHIVE] = {'status':'error','error':'referenced worker stdout archive is missing'}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            saves[verification.name] = {'status':'error','error':str(exc)}
    sampled = (result.get('progress_curve') or {}).get('points') or []
    for point in sampled:
        relative = point.get('best_artifact')
        if not relative:
            continue
        try:
            saved = file_record(task_dir / relative)
            if saved['sha256'] != point.get('best_sha256') or saved['bytes'] != point.get('best_bytes'):
                raise ValueError('saved candidate does not match curve point')
            saves[relative] = {'status': 'saved', **saved}
        except Exception as exc:
            saves[relative] = {'status': 'error', 'error': str(exc)}
    try:
        hook_artifacts_lossless = json.loads((task_dir / 'hook_result.json').read_text(encoding='utf-8')).get('final_artifact_lossless')
    except Exception:
        hook_artifacts_lossless = None
    result['artifact_save'] = {'complete': all(
        saves[name]['status'] == 'saved' for name in
        ('trace.json', 'messages.json', 'progress_curve.json', 'workdir.tar.gz', 'hook_result.json', 'agent_stdout.txt', 'agent_stderr.txt'))
        and (not result.get('passed') or saves['Final.py']['status'] == 'saved')
        and hook_artifacts_lossless is not False
        and not any(entry['status'] == 'error' for entry in saves.values())
        and not any(p.get('artifact_status') == 'save_error' for p in sampled),
        'final_artifact_lossless': hook_artifacts_lossless, 'files': saves}
    recording_failures = (result.get('_trace') or {}).get('recording_failures', 0)
    result['artifact_save'].update(recording_failures=recording_failures,
        evidence_write_failures=result.get('evidence_write_failures', 0))
    if recording_failures or result.get('evidence_write_failures') or result.get('evidence_available') is False:
        result['artifact_save']['complete'] = False
    if any((entry.get('exit_record') or {}).get('logs_unavailable') or any(
           (entry.get('exit_record') or {}).get(name+'_recovered') is False for name in ('stdout','stderr'))
           for entry in result.get('docker_exec_observations', [])):
        result['artifact_save']['complete'] = False
    try:
        atomic_json(task_dir / 'artifact_manifest.json', result['artifact_save'])
    except Exception as exc:
        result['artifact_save'].update(complete=False, manifest_error=str(exc))
        log('warn', f'artifact manifest save failed for {run_label}: {exc!r}')
    # Keep failed payloads available for the batch summary / retry.
    for key, name in (('_trace', 'trace.json'), ('_messages', 'messages.json')):
        if saves.get(name, {}).get('status') == 'saved':
            result.pop(key, None)
    try:
        atomic_json(task_dir / 'result.json', result)
        if result.get('completion_status') != 'completed':
            atomic_json(task_dir / 'failure.json', result)
    except Exception as exc:
        result['artifact_save'].update(complete=False, result_save_error=str(exc))


def run_one_task(record: Dict, cfg: TaskConfig) -> Dict:
    """Run a single task; never lets an exception escape to the batch loop.

    Any unexpected failure (environment build, Docker daemon hiccup, a
    proxy bug, malformed record) is converted into an error result so
    the benchmark continues with the remaining tasks instead of the whole
    run dying mid-batch — an upstream API outage or a crash inside the
    harness must cost exactly one task, not the entire run.
    """
    _t0 = time.time()
    try:
        return score_result(asyncio.run(_run_task_async(record, cfg)),record,cfg.target_level)
    except Exception as exc:
        task_id = record.get("task_id", "?")
        log("error", f"Task {task_id} aborted by unhandled exception: "
                     f"{exc!r}")
        return score_result(_error_result(record, clean(f"Unhandled runner exception: {exc!r}", (cfg.api_key,)),
            failure=clean(exception_record(exc), (cfg.api_key,)), elapsed_seconds=time.time() - _t0),record,cfg.target_level)


async def _execute_agent(env, cmd, env_vars, cfg, control, proxy, trial_id, sampler):
    if cfg.cancel_event is not None and cfg.cancel_event.is_set():
        control.set('cancelled')
        return _env.ExecResult(-1, '', 'cancelled before CLI launch'), None
    task = asyncio.create_task(env.exec(cmd, env=env_vars, timeout=cfg.timeout,
        cwd=CONTAINER_WORKDIR, liveness_poll=AGENT_LIVENESS_POLL))
    cleanup = None
    try:
        while not task.done():
            if cfg.cancel_event is not None and cfg.cancel_event.is_set():
                control.set('cancelled')
            if control.event.is_set():
                proxy.stop_trial(trial_id)
                sampler.request_stop()
                getattr(env, 'abort_agent', lambda: None)()
                try:
                    cleanup = await _env.quiesce_task_processes(env)
                finally:
                    getattr(env, 'complete_agent_abort', lambda: None)()
                try:
                    # Two bounded metadata reads plus two log reads can take
                    # 20s. Let diagnostics finish after process cleanup.
                    return await asyncio.wait_for(asyncio.shield(task), 30), cleanup
                except asyncio.TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    return _env.ExecResult(-1, '', 'agent transport did not stop'), cleanup
            await asyncio.wait({task}, timeout=.1)
        return await task, cleanup
    except BaseException:
        getattr(env, 'abort_agent', lambda: None)()
        getattr(env, 'complete_agent_abort', lambda: None)()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise


async def _run_task_async(record: Dict, cfg: TaskConfig) -> Dict:
    """Async core of one task: proxy → container → agent CLI → hook."""
    framework = cfg.framework
    model_name = cfg.model_name
    api_url = cfg.api_url
    api_key = cfg.api_key
    timeout = cfg.timeout
    output_dir = cfg.output_dir
    target_level = cfg.target_level
    max_output_tokens = cfg.max_output_tokens
    sample_interval = cfg.sample_interval
    run_subdir = cfg.run_subdir

    task_id = record["task_id"]
    seq_num = record["seq_num"]
    target_chars = record.get(f"target_{target_level}", 0)
    trial_id = uuid.uuid4().hex[:24]
    trial_ids: List[str] = []
    t_start = time.time()

    # ── Build environment + instruction ────────────────────────────────
    _volumes = _env.build_docker_volumes(record)
    env = _env.build_docker_environment(
        _volumes, timeout,
        memory_limit=cfg.docker_memory_limit,
        firewall=cfg.docker_firewall,
    )
    instruction = _env.build_docker_instruction(
        seq_num,
        target_level=target_level, target_chars=target_chars,
        sample_interval=sample_interval,
    )

    trusted_task = None
    if cfg.trusted_snapshot is not None:
        trusted_task = cfg.trusted_snapshot.get(record)
        if trusted_task is None:
            raise RuntimeError('trusted snapshot does not contain this task')

    from .external_judge import ExternalJudge
    import tempfile
    # Keep historical versions for runtime sampling/salvage, without publishing
    # thousands of candidate files in the collected results.
    task_artifacts=_env._task_host_out(output_dir,task_label(seq_num,task_id),run_subdir)
    task_artifacts.parent.mkdir(parents=True,exist_ok=True)
    candidate_temporary=tempfile.TemporaryDirectory(prefix='.cgbm-candidates-',dir=task_artifacts.parent)
    env.candidate_store_dir=Path(candidate_temporary.name)
    env.external_judge=ExternalJudge(
        record,
        _env._task_host_out(output_dir,task_label(seq_num,task_id),run_subdir),
        trusted=trusted_task,source_folder=env.candidate_store_dir)

    # ── Progress sampler (output-token intervals → best code bytes) ───
    # One per task; the bridge proxy calls sample_if_due() after every
    # response stream, and the runner finalizes the curve from the
    # post-run hook's verified result.  interval=0 → no sampling.
    sampler = _progress.ProgressSampler(
        env, CONTAINER_WORKDIR, interval=sample_interval,
        usage_complete=lambda: recorder.trace()["usage_observation"]["output_tokens_complete"],
        artifact_dir=_env._task_host_out(output_dir, task_label(seq_num, task_id), run_subdir))

    # ── Thin proxy (one per task: isolated port, no shared state) ──────
    # The sampler's sample_if_due() no-ops when interval <= 0, so it is
    # always wired (single source of truth for the disable logic).
    control = Termination()
    proxy = BridgeProxy(
        backend_url=api_url, api_key=api_key, model_name=model_name,
        max_output_tokens=max_output_tokens,
        sample_cb=sampler.verify_snapshot,
        sample_capture_cb=sampler.capture_if_due,
        backend_health=cfg.backend_health,
    )
    recorder = TrialRecorder(framework=framework, trial_id=trial_id,
                             model_name=model_name,
                             artifact_dir=_env._task_host_out(output_dir, task_label(seq_num, task_id), run_subdir))
    # Per-trial bridge-log directory travels with the trial (never a
    # process-global; the parallel runner threads share one
    # output_dir/bridge_logs, merged by post_process_task).
    _log_dir = cfg.output_dir / "bridge_logs"
    try:
        _log_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        _log_dir = None
    proxy.new_trial(trial_id, max_output_tokens=max_output_tokens,
                    recorder=recorder, log_dir=_log_dir, control=control,
                    allow_native_stream_recovery=framework in ('codex','claude-code'))

    agent_rc = 0
    agent_timed_out = False
    agent_stdout = ""
    agent_stderr = ""
    firewall_state = "unknown"
    container_started = False
    hook_attempted = False

    try:
        await proxy.start()
        trial_ids.append(trial_id)

        # ── Container up ───────────────────────────────────────────────
        await env.start()
        container_started = True
        await env.exec(["mkdir","-p",CONTAINER_WORKDIR+"/workdir"],timeout=15)

        # ── Egress firewall (bridge-only whitelist), applied explicitly
        #    before the agent launch — no adapter wrapper in between.
        #    The whitelist must match the CONTAINER-reachable proxy URL
        #    (host.docker.internal) — the same URL injected into the
        #    agent env below.  Fail-open.
        if cfg.docker_firewall:
            _url = proxy.endpoint_url()
            firewall_state = await _env._apply_container_firewall(
                env.exec, _url, log=lambda _m: log("warn", _m))
        else:
            firewall_state = "off"

        # ── Probe the CLI binary exists in the image ───────────────────
        _probe = await env.exec(probe_cmd(framework,
                                          custom_cmd=cfg.custom_agent_cmd),
                                timeout=30)
        if _probe.returncode != 0:
            raise RuntimeError(
                f"agent binary not found in image: "
                f"{_probe.stderr or _probe.stdout or 'probe failed'}")

        # ── Launch the agent CLI ───────────────────────────────────────
        # claude-code / codex need their pinned HOME dirs to exist
        # (session persistence / auth state / config isolation); the
        # container-side paths are created here.
        if framework == "claude-code":
            try:
                await env.exec(["mkdir", "-p", CLAUDE_HOME], timeout=15)
            except Exception:
                pass
        elif framework == "codex":
            try:
                await env.exec(["mkdir", "-p", CODEX_HOME], timeout=15)
            except Exception:
                pass
        cmd, env_vars = build_launch(
            framework,
            bridge_base_url=proxy.endpoint_url(),
            trial_token=f"trial-{trial_id}",
            instruction=instruction,
            model_name=model_name,
            custom_cmd=cfg.custom_agent_cmd,
            custom_args=cfg.custom_agent_args,
            custom_protocol=cfg.custom_agent_protocol,
        )
        activity_start = time.monotonic()
        _result, early_cleanup = await _execute_agent(env, cmd, env_vars, cfg, control, proxy, trial_id, sampler)
        activity_finished = time.monotonic()
        agent_rc = _result.returncode
        agent_timed_out = _result.timed_out
        agent_stdout = _result.stdout or ""
        agent_stderr = _result.stderr or ""
        # A container deleted/stopped mid-run leaves the exec client
        # parked; the liveness watchdog kills it so we get here at all.
        # The agent's exit code is then the killed client's, NOT an
        # agent crash — say so, because the post-run hook will find an
        # empty (or absent) workdir and report "no .py files to
        # salvage" either way.
        agent_container_gone = bool(
            getattr(_result, "container_gone", False))
        exit_observation = getattr(_result, 'exit_observation', 'docker_client')
        if agent_container_gone:
            control.set('container_lost')
        elif exit_observation == 'transport_observation_unknown':
            control.set('transport_observation_unknown', exit_observation=exit_observation)
        elif agent_timed_out:
            control.set('task_timeout', exit_observation=exit_observation)
        if agent_container_gone:
            log("warn", f"task {task_id}: container vanished mid-run — "
                        f"agent exec aborted by the liveness watchdog; "
                        f"the hook can only report what is still on disk")

        # Freeze the end-of-activity boundary for normal exits too: detached
        # Python/shell processes must not keep improving files during scoring.
        proxy.stop_trial(trial_id)
        sampler.request_stop()
        internal_cleanup = early_cleanup or await _env.quiesce_task_processes(env)
        await sampler.stop()
        background_cleanup = await env.freeze()
        background_cleanup['internal_cleanup'] = internal_cleanup

        # A CLI can exit after reading the terminal event while the bridge is
        # still draining/recording that successful retry. Settle admitted
        # traffic before deciding that a zero exit left recovery unresolved.
        if control.get() is None and agent_rc == 0:
            await proxy.drain_trial(trial_id)
        proxy.finish_stream_recovery(trial_id,agent_exit_code=agent_rc)
        if agent_rc != 0:
            control.set('agent_exit_nonzero', returncode=agent_rc)

        if control.get() is not None:
            # The activity deadline aborts traffic; partial observations keep
            # an explicit unknown-usage flag rather than reporting a free call.
            try:
                await proxy.close()
            except Exception:
                pass
        else:
            await proxy.drain_trial(trial_id)
            await proxy.close()

        control.set('agent_finished')
        activity_reason = control.get()['reason']
        reason = activity_reason if background_cleanup.get('ok') else 'cleanup_failed'
        agent_timed_out = activity_reason == 'task_timeout'

        # ── Post-run hook (verify / salvage / artifacts) ───────────────
        outcome = _RunOutcome(agent_stdout, {
            "returncode": agent_rc,
            "agent_timed_out": agent_timed_out,
            "agent_stderr": agent_stderr,
            "egress_firewall": firewall_state,
            'end_reason': reason, 'scoring_allowed': reason in NORMAL_ENDS,
        })
        # The hook reads sample.metadata.{task_id,seq_num,difficulty} —
        # hand it a metadata-bearing carrier (record itself is a dict).
        # The hook must not raise (it never does: the container is
        # destroyed in our finally, so an escaping hook exception would
        # lose the agent's workdir unharvested); its return value is
        # unused — hook_result.json is authoritative.  SimpleNamespace
        # (not an anonymous type).
        _sample = SimpleNamespace(metadata=record)
        hook_attempted = True
        await _env.docker_post_run_hook(
            env, outcome, _sample, output_dir, run_subdir=run_subdir)

        # ── Hook result: prefer the on-disk hook_result.json ───────────
        _label = task_label(seq_num, task_id)
        _host_out = _env._task_host_out(output_dir, _label, run_subdir)
        hook_result: Dict[str, Any] = {}
        try:
            _hr_path = _host_out / "hook_result.json"
            if _hr_path.exists():
                hook_result = json.loads(
                    _hr_path.read_text(encoding="utf-8"))
        except Exception:
            hook_result = {}
        if not hook_result:
            hook_result = {
                "passed": False,
                "error": "hook_result.json missing or unparseable",
                'evaluation_error': 'hook_result.json missing or unparseable',
            }
        if hook_result.get('evaluation_error'):
            reason = 'verification_error'
        if reason not in NORMAL_ENDS:
            hook_result.update(passed=False, code_bytes=0, salvaged=False, solution_status='not_evaluated',
                error=hook_result.get('evaluation_error') or control.get().get('message') or reason)
        hook_result.update(end_reason=reason, activity_end_reason=activity_reason,
                           completion_status=completion(reason))
        atomic_json(_host_out / 'hook_result.json', clean(hook_result, (api_key,)))

        # ── Assemble the result ────────────────────────────────────────
        elapsed = time.time() - t_start
        _trial = proxy._trials.get(trial_id)
        gate = _trial.gate if _trial is not None else None
        if gate is not None:
            _tokens_p, _tokens_c = gate.prompt_tokens, gate.completion_tokens
        else:
            # No gate (a direct caller bypassing the CLI's cap>0 rule):
            # fall back to the recorder's own usage totals.
            _u = (recorder.trace().get("total_usage") or {})
            _tokens_p = int(_u.get("input_tokens") or 0)
            _tokens_c = int(_u.get("output_tokens") or 0)
        output_cap_reached = _cap_reached(gate, max_output_tokens)

        # Append the curve's authoritative end point from the verified
        # hook result (Final.py or the salvaged winner).
        try:
            sampler.finalize(_tokens_c, hook_result)
        except Exception:
            pass

        crashes = int(activity_reason == 'agent_exit_nonzero')

        _note_parts = []
        if hook_result.get("salvaged"):
            _note_parts.append("salvaged")
        if agent_container_gone:
            # NOT an agent crash: the sandbox was destroyed underneath
            # the agent (external docker action), so the non-zero exit
            # code says nothing about the agent itself.
            _note_parts.append("container-gone")
        elif activity_reason == 'output_cap':
            _note_parts.append("output-cap")
        elif crashes:
            _note_parts.append("crashed")
        # A reported zero is valid; any unquantified response makes even a
        # nonzero accumulated total a lower bound, with no certified cap.
        usage_observation = recorder.trace().get("usage_observation") or {}
        if not usage_observation.get("output_tokens_complete", False):
            log("warn", f"task {task_id}: output usage is incomplete; "
                        f"the reported {_tokens_c} tokens are a lower bound, "
                        f"and the output-token cap cannot be certified")
            _note_parts.append("incomplete-output-usage")
        _note = ", ".join(_note_parts)

        return _ok_result(
            record, elapsed=elapsed, trace=recorder.trace(),
            messages=recorder.artifact_messages(),
            prompt_tokens=_tokens_p, completion_tokens=_tokens_c,
            total_tokens=_tokens_p + _tokens_c,
            max_output_tokens=max_output_tokens,
            output_cap_reached=output_cap_reached,
            crashes=crashes, trial_ids=trial_ids,
            note=_note,
            passed=hook_result.get("passed", False),
            code_bytes=hook_result.get("code_bytes", 0),
            candidate_sha256=hook_result.get('candidate_sha256'),selected_artifact=hook_result.get('selected_artifact'),
            selection_origin=hook_result.get('selection_origin'),selection_policy=hook_result.get('selection_policy'),
            error=hook_result.get("error", ""),
            salvaged=hook_result.get("salvaged", False),
            egress_firewall=hook_result.get("egress_firewall", firewall_state),
            progress_curve=sampler.summary(),
            usage_observation=usage_observation,
            stream_recovery=proxy.stream_recovery_status(trial_id),
            background_cleanup=background_cleanup,
            final_observation_stable=bool(background_cleanup.get("ok")),
            status='ok' if reason in NORMAL_ENDS else 'error',
            completion_status=completion(reason), end_reason=reason,
            activity_end_reason=activity_reason,
            solution_status=hook_result.get('solution_status') or ('valid' if hook_result.get('passed') else
                'missing' if 'No .py files' in hook_result.get('error', '') else 'invalid'),
            termination=control.get(), failure=clean(hook_result.get('failure') or
                (control.get() if reason not in NORMAL_ENDS else {}), (api_key,)),
            agent_exit_code=agent_rc, exit_observation=exit_observation,
            agent_exec_wall_s=activity_finished-activity_start,
            post_run_wall_s=time.monotonic()-activity_finished,
            transport_client_stalled=getattr(_result, 'client_stalled', False),
            agent_exit_record=getattr(_result, 'exit_record', None),
            evidence_write_failures=_trial.sink.failures if _trial is not None else 0,
            evidence_available=_trial.sink.path is not None if _trial is not None else False,
            docker_exec_observations=list(getattr(env, 'exec_observations', [])),
            cli_recovery=recovery_summary(agent_stderr),
        )

    except Exception as exc:
        control.set('host_exception', **clean(exception_record(exc), (api_key,)))
        proxy.stop_trial(trial_id)
        sampler.request_stop()
        background_cleanup = (await _env.quiesce_task_processes(env) if container_started
                              else {'ok': False, 'reason': 'container_not_started'})
        await sampler.stop()
        await proxy.close()
        _p = 0
        _c = 0
        _trial = (proxy._trials.get(trial_id)
                  if hasattr(proxy, "_trials") else None)
        _gate = _trial.gate if _trial is not None else None
        if _gate is not None:
            _p, _c = _gate.prompt_tokens, _gate.completion_tokens
        _cap = _cap_reached(_gate, max_output_tokens)
        exception_artifact_hook = {'attempted': False}
        if container_started and not hook_attempted:
            try:
                exception_artifact_hook['attempted'] = True
                await _env.docker_post_run_hook(env, _RunOutcome(agent_stdout, {
                    'returncode': agent_rc or -1, 'agent_timed_out': agent_timed_out,
                    'agent_stderr': agent_stderr or str(exc), 'egress_firewall': firewall_state,
                    'end_reason': control.get()['reason'], 'scoring_allowed': False}),
                    SimpleNamespace(metadata=record), output_dir, run_subdir=run_subdir)
                host_out = _env._task_host_out(output_dir, task_label(seq_num, task_id), run_subdir)
                hook = json.loads((host_out / 'hook_result.json').read_text(encoding='utf-8'))
                hook.update(passed=False, code_bytes=0, salvaged=False, solution_status='not_evaluated',
                            end_reason=control.get()['reason'], completion_status='incomplete')
                atomic_json(host_out / 'hook_result.json', clean(hook, (api_key,)))
                sampler.finalize(_c, hook)
                exception_artifact_hook['hook_available'] = True
            except Exception as hook_exc:
                exception_artifact_hook['error'] = str(hook_exc)
        elapsed = time.time() - t_start
        # An unhandled exception must not cost the run its forensics:
        # trace / transcript / progress curve are host-side and current,
        # so hand them to the error result the same way _ok_result does.
        _arts = _collect_partial_records(recorder, sampler)
        return _error_result(
            record, clean(str(exc), (api_key,)), elapsed_seconds=elapsed,
            prompt_tokens=_p, completion_tokens=_c, total_tokens=_p + _c,
            max_output_tokens=max_output_tokens,
            output_cap_reached=_cap,
            # Same semantics as the ok path: an exit CAUSED BY the cap
            # gate is the designed end-of-run, not a crash.
            crashes=_crash_count(True, _cap),
            trial_ids=list(trial_ids),
            trace_available=_arts.get("_trace") is not None,
            background_cleanup=background_cleanup,
            final_observation_stable=bool(background_cleanup.get('ok')),
            exception_artifact_hook=exception_artifact_hook,
            usage_observation=recorder.trace().get('usage_observation'),
            stream_recovery=proxy.stream_recovery_status(trial_id),
            cli_recovery=recovery_summary(agent_stderr),
            end_reason=control.get()['reason'], termination=control.get(),
            failure=clean(exception_record(exc), (api_key,)),
            docker_exec_observations=list(getattr(env, 'exec_observations', [])),
            **_arts,
        )
    finally:
        try:
            await sampler.stop()
            await proxy.close()
        except Exception:
            pass
        try:
            await env.close()
        except Exception:
            pass
        try:
            candidate_temporary.cleanup()
        except Exception as cleanup_exc:
            # A Windows mount/file lock must not replace the collected result
            # with a cleanup exception. Surface the leftover private directory.
            log('warn',f'temporary candidate cleanup failed ({candidate_temporary.name}): {cleanup_exc}')
