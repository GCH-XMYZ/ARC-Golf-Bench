"""Per-trial bridge error-log writing.

This module owns the per-trial bridge-log directory resolution and the
JSONL append primitives.  The former per-turn request log and its
schema-discovery dedup state were removed 2026-08-28 — trace.json is the
single turn-log source; only the error records remain here.

The log directory travels with the CALL (``log_dir`` parameter), never
as module-level state (2026-09-01): the old ``set_log_dir`` global was
written by every parallel task thread and could drift — a module-global
pointer + multi-threaded writers is a race waiting for a directory
change.  The bridge passes the per-trial directory (from the runner,
via ``BridgeProxy.new_trial``) down to every record site.

The writers never raise — the bridge must not go down because logging
failed; a dropped evidence record is surfaced once via ``safe``.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .logging_utils import safe
from .evidence import clean


def _append_jsonl(_path: Path, _obj: Dict) -> None:
    """Append one JSON record to a JSONL file (pure write).

    Error policy is the CALLER's: the record call sites wrap it in
    ``safe`` so a dropped evidence record stays visible for the first
    few failures (postmortem).
    """
    with open(_path, "a", encoding="utf-8") as _f:
        _f.write(json.dumps(_obj, ensure_ascii=False) + "\n")


def _append_trial_log(trial_id: str, entry: Dict, kind: str,
                      log_dir: Optional[Path]) -> None:
    """Append one JSON record to ``<log_dir>/<trial_id>.<kind>.jsonl``.

    ``log_dir`` is None when no per-trial directory was wired (e.g. an
    unregistered trial) — the record is dropped silently, matching the
    old "directory not set" behavior.  Never raises — the bridge must
    not go down because logging failed; the failure is surfaced once
    via ``logging_utils.safe`` instead of being silent (a dropped
    record hides evidence at postmortem time).
    """
    if log_dir is None:
        return
    safe(lambda: _append_jsonl(
             log_dir / f"{trial_id}.{kind}.jsonl", entry),
         what=f"trial log {trial_id}.{kind}")


def record_upstream_error(trial_id: str, *, exc: BaseException = None,
                          status: Any = None, message: str = "",
                          mode: str = "", log_dir: Optional[Path] = None,
                          secrets=(),
                          **extra) -> None:
    """Record one upstream/bridge error — single entry constructor.

    Shared by the translated-path failure logger and the body-parse
    guard, so every error record carries the SAME shape:
    ``{ts, status, exc(module.class), message, mode}`` + any
    path-specific ``extra`` keys (e.g. url/body).  ``log_dir`` is the
    per-trial bridge-log directory (see module docstring).  Never
    raises — the bridge must not go down because logging failed.
    """
    _entry = {
        "ts": time.time(),
        "status": status,
        "exc": (f"{type(exc).__module__}.{type(exc).__name__}"
                if exc is not None else None),
        "message": message,
        "mode": mode,
    }
    _entry.update(extra)
    _append_trial_log(trial_id, clean(_entry, secrets), "errors", log_dir)
