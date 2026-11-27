"""Batch isolation: start staggering, immediate results and independent reporting."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
import uuid

from . import environments, reporting, runner
from .dataset import task_label
from .evidence import clean, exception_record, public_url
from .logging_utils import log
from .retry_policy import BackendHealth
from .run_state import StartupGate, identity
from .scoring import score_result


def plans(records, args):
    return [identity(record, args.dataset, index,
        f'{task_label(record["seq_num"], record["task_id"])}/run_{index:03d}' if args.repeat > 1
        else task_label(record['seq_num'], record['task_id']))
        for record in records for index in range(1, args.repeat + 1)]


def fresh_output(path):
    path = Path(path).expanduser()
    if path.exists() and any(path.iterdir()):
        path = path / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=True)
    # Docker bind mounts require absolute host paths; resolving here also
    # keeps the documented relative --output-dir examples (e.g.
    # step2/codex-dsf) working for trusted_judge and external judging.
    return path.resolve()


def say(message):
    try:
        print(message, flush=True)
    except Exception:
        pass


def run_jobs(args, records, output_dir, state, stop):
    workers = environments.cap_docker_parallel(args.parallel, args.docker_memory) if args.parallel > 1 else 1
    gate = StartupGate(workers)
    args.effective_parallel = workers
    args.startup_interval_s = gate.interval
    state.config.update(effective_parallel=workers, startup_interval_s=gate.interval,
                        api_queue_scope='trial', backend_health_scope='experiment', judge_queue_scope='experiment')
    state.flush()
    print_lock = threading.Lock()
    rows = plans(records, args)
    jobs = [(record, row) for record in records for row in rows
            if row['seq_num'] == record['seq_num'] and row['task_id'] == record['task_id']]
    say(f'Running {len(jobs)} execution(s), parallel={workers}, startup interval={gate.interval:g}s')

    def not_started(record, row, reason):
        result = {**row, 'status': 'not_started', 'completion_status': 'not_started',
                  'end_reason': reason, 'solution_status': 'not_evaluated', 'passed': False, 'code_bytes': 0}
        result['usage_observation'] = {'output_tokens_complete': True, 'output_tokens_semantics': 'reported'}
        score_result(result,record,args.target_level)
        state.finish(result)
        return result

    def worker(record, row):
        label = row['run_label']
        try:
            scheduling = gate.enter(stop)
            if scheduling is None:
                return not_started(record,row, 'cancelled')
            state.start(label, scheduling)
            with print_lock:
                say(f'{label} starting...')
            result = runner.run_one_task(record, runner.TaskConfig(
                framework=args.agent, model_name=args.model, api_url=args.api_url, api_key=args.api_key,
                timeout=args.timeout, output_dir=output_dir, target_level=args.target_level,
                max_output_tokens=args.max_output_tokens, sample_interval=args.sample_interval,
                custom_agent_cmd=args.agent_cmd or '', custom_agent_args=args.agent_args or '',
                custom_agent_protocol=args.agent_protocol,
                run_subdir=f'run_{row["run_idx"]:03d}' if args.repeat > 1 else '',
                docker_memory_limit=args.docker_memory, docker_firewall=not args.no_docker_firewall,
                backend_health=BackendHealth(), cancel_event=stop,
                trusted_snapshot=getattr(args, 'trusted_snapshot', None)))
            result.update(row, **scheduling)
            score_result(result,record,args.target_level)
            runner.post_process_task(result, label, output_dir)
            state.finish(result)
            with print_lock:
                say(f'{label}: {reporting._result_icon(result)} ({result.get("end_reason")})')
            return result
        except BaseException as exc:
            result = runner._error_result(record, clean(str(exc), (args.api_key,)),
                **row, failure=clean(exception_record(exc), (args.api_key,)))
            score_result(result,record,args.target_level)
            state.event('task_exception', **row, failure=exception_record(exc))
            try:
                runner.post_process_task(result, label, output_dir)
            except Exception:
                pass
            state.finish(result)
            return result

    if workers > 1:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = {}
        try:
            futures = {executor.submit(worker, record, row): (record, row) for record, row in jobs}
            for future in as_completed(futures):
                record, row = futures[future]
                try:
                    future.result()
                except BaseException as exc:
                    state.event('future_exception', **row, failure=exception_record(exc))
                    state.finish(runner._error_result(record, clean(str(exc), (args.api_key,)), **row,
                        failure=clean(exception_record(exc), (args.api_key,))))
        finally:
            # A coordinator exception must stop running workers before joining.
            if any(not f.done() for f in futures):
                stop.set()
            executor.shutdown(wait=True, cancel_futures=True)
    else:
        for record, row in jobs:
            worker(record, row)
    return state.finalize('cancelled' if stop.is_set() else 'not_started')


def report(results, args, elapsed, output_dir):
    # A broken console cannot prevent the machine-readable summary.
    for name, call in (
        ('summary save', lambda: reporting.save_summary(results, args, elapsed, output_dir)),
        ('summary print', lambda: reporting.print_summary(results, elapsed,
            max_output_tokens=args.max_output_tokens, sample_interval=args.sample_interval))):
        try:
            call()
        except Exception as exc:
            log('error', f'{name} failed: {type(exc).__name__}')
