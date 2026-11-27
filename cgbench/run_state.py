"""Durable batch ledger and cancellable task-start staggering."""
import threading
import time
import uuid
from pathlib import Path

from .artifacts import atomic_json
from .evidence import EventSink, clean, exception_record
from .logging_utils import log

STARTUP_INTERVAL = 3.


def identity(record, dataset, run_idx, run_label):
    return {k: record.get(k) for k in ('seq_num', 'task_id', 'arc_task_id')} | {
        'dataset': dataset, 'run_idx': run_idx, 'run_label': run_label}


def unfinished_items(results):
    return [{k: r.get(k) for k in ('dataset', 'seq_num', 'task_id', 'arc_task_id',
             'run_idx', 'run_label', 'completion_status', 'end_reason', 'error')}
            for r in results if r.get('completion_status',
                'completed' if r.get('status') == 'ok' else 'incomplete') != 'completed']


class StartupGate:
    def __init__(self, parallel, *, interval=STARTUP_INTERVAL, clock=time.monotonic):
        self.interval = interval if parallel > 1 else 0.
        self.clock = clock
        self.lock = threading.Lock()
        self.last = None

    def enter(self, stop):
        start = self.clock()
        while not stop.is_set():
            with self.lock:
                now = self.clock()
                delay = 0. if self.last is None else max(0., self.last + self.interval - now)
                if not delay:
                    self.last = now
                    return {'startup_wait_s': now - start, 'startup_admitted_monotonic': now,
                            'startup_interval_s': self.interval}
            stop.wait(min(delay, .1))
        return None


class RunState:
    def __init__(self, output_dir, plans, config, *, secrets=()):
        self.output_dir = Path(output_dir)
        self.secrets = secrets
        self.lock = threading.RLock()
        self.run_id = uuid.uuid4().hex
        self.config = clean(config, secrets)
        self.results = {p['run_label']: {**p, 'status': 'not_started',
            'completion_status': 'not_started', 'end_reason': 'pending',
            'usage_observation': {'output_tokens_complete': True, 'output_tokens_semantics': 'reported'},
            'passed': False, 'code_bytes': 0} for p in plans}
        self.started_at = time.time()
        self.write_errors = 0
        self.sink = EventSink(self.output_dir / 'failures.jsonl',
            identity={'run_id': self.run_id}, secrets=secrets)
        self.flush()

    def _write(self, path, value):
        try:
            atomic_json(path, clean(value, self.secrets))
            return True
        except Exception as exc:
            self.write_errors += 1
            log('warn', f'run record save failed: {type(exc).__name__}')
            return False

    def flush(self):
        with self.lock:
            rows = list(self.results.values())
            self._write(self.output_dir / 'run_state.json', {'run_id': self.run_id,
                'started_at': self.started_at, 'updated_at': time.time(), 'config': self.config,
                'state_write_errors': self.write_errors, 'event_write_errors': self.sink.failures, 'tasks': rows})
            self._write(self.output_dir / 'unfinished.json', {'run_id': self.run_id,
                'updated_at': time.time(), 'tasks': unfinished_items(rows)})

    def start(self, label, scheduling):
        with self.lock:
            self.results[label].update(status='running', completion_status='incomplete',
                end_reason='running_without_terminal_record', started_at=time.time(), **scheduling)
            self.flush()

    def finish(self, result):
        with self.lock:
            label = result['run_label']
            # Large transcript payloads remain in per-task artifacts, not the ledger.
            small = clean({k: v for k, v in result.items() if k not in ('_trace', '_messages')}, self.secrets)
            merged = {**self.results[label], **small, 'finished_at': time.time()}
            if not self._write(self.output_dir / label / 'result.json', result):
                result.setdefault('artifact_save', {})['complete'] = False
                merged['artifact_save'] = clean(result['artifact_save'], self.secrets)
                merged['result_save_failed'] = True
            if merged.get('completion_status') != 'completed':
                self._write(self.output_dir / label / 'failure.json', merged)
            self.results[label] = merged
            self.flush()

    def event(self, event, **fields):
        return self.sink.emit(event, **fields)

    def finalize(self, reason='not_started'):
        with self.lock:
            for result in self.results.values():
                if result.get('end_reason') == 'pending':
                    result['end_reason'] = reason
                elif result.get('status') == 'running':
                    result.update(status='error', completion_status='incomplete', end_reason='interrupted_without_result')
            self.flush()
            return sorted(self.results.values(), key=lambda r: (r.get('seq_num', 0), r['run_idx']))
