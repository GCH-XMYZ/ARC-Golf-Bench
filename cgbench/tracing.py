"""Per-task artifact saving (trace/messages) and per-trial bridge-log
merging.

The human-readable ``cot.txt`` renderer was removed 2026-08-28: its
verify guesses were a heuristic duplicate of the post-run hook's
authoritative result (and could disagree with it), and its token/step
data duplicated ``trace.json``.  ``trace.json`` + ``messages.json`` are
the single source of truth for reasoning, tokens, and steps.
"""

import json
import shutil
from pathlib import Path
from typing import Dict

from .logging_utils import safe, log
from .artifacts import atomic_json


def _save_task_artifacts(result: Dict, label: str, output_dir: Path) -> Dict:
    """Save per-task AgentTrace and messages to disk.

    Writes per task:
      - ``<label>/trace.json``    — structured AgentTrace (step-by-step events)
      - ``<label>/messages.json`` — transcript manifest (legacy: JSON array)
      - ``<label>/messages-*.sqlite`` — incrementally committed unique content
    """
    trace = result.get("_trace")
    messages = result.get("_messages")

    task_dir = output_dir / label
    task_dir.mkdir(parents=True, exist_ok=True)

    saves = {}
    for name, payload in (('trace.json', trace), ('messages.json', messages)):
        if payload is None:
            saves[name] = {'status': 'missing'}
            continue
        try:
            atomic_json(task_dir / name, payload)
            saves[name] = {'status': 'saved'}
        except Exception as exc:
            saves[name] = {'status': 'error', 'error': str(exc)}
            log('warn', f'{name} artifact save failed: {exc!r}')
    return saves


# ═══════════════════════════════════════════════════════════════════════════
# Per-trial bridge-log merging (used by runner.post_process_task)
# ═══════════════════════════════════════════════════════════════════════════

def _merge_trial_log(output_dir: Path, run_label: str, trial_ids, suffix: str,
                     dst_name: str) -> int:
    """Merge one per-trial bridge log kind into the task dir.

    Each attempt's recorder wrote ``<output_dir>/bridge_logs/<trial_id>.<suffix>``;
    concatenate into ``<run_label>/<dst_name>`` in trial order, then remove
    the originals.  Returns the number of trials merged; never raises.
    Crash attempts leave orphan files in bridge_logs/ — the analysis
    scripts report those.
    """
    merged = 0
    for _tid in trial_ids or []:
        _src = output_dir / "bridge_logs" / f"{_tid}.{suffix}"
        if not _src.exists():
            continue
        if safe(lambda: _merge_one_trial_log(output_dir, run_label, _src,
                                             dst_name),
                what=f"trial log merge {_src.name}"):
            merged += 1
    return merged


def _merge_one_trial_log(output_dir: Path, run_label: str, _src: Path,
                         dst_name: str) -> None:
    """The single-file merge body wrapped by ``safe`` in _merge_trial_log."""
    _dst = output_dir / run_label / dst_name
    _dst.parent.mkdir(parents=True, exist_ok=True)
    with open(_src, 'rb') as source, open(_dst, 'ab') as destination:
        shutil.copyfileobj(source, destination, length=1024 * 1024)
    _src.unlink()
