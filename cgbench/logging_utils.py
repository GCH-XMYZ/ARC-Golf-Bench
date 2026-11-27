"""Console / log-file plumbing: UTF-8 startup, leveled log helpers.

Chinese Windows consoles and pipes default to GBK (cp936), which cannot
encode the emoji / box-drawing / CJK chars used across the runner — a
``print()`` would crash or render mojibake (``��``).  Reconfigure the
streams once at startup; everything downstream then survives.

Report surfaces (``print_header`` / ``print_summary`` / per-task status
lines) stay plain ``print`` — only diagnostic chatter goes through
:func:`log`.
"""

import sys
from typing import Callable, Dict, Optional

#: Level string → prefix used by :func:`log`.
_LEVEL_TAG = {"debug": "DEBUG", "info": "INFO", "warn": "WARN", "error": "ERROR"}

#: Effective level; ``debug`` gates DEBUG output.
_level = "info"
_log_file: Optional[object] = None

#: Per-``what`` failure counters for :func:`safe` — a broken trace sink
#: (disk full, permissions) must not generate one warning per call;
#: the first few failures are surfaced, the rest stay silent.
_safe_warns: Dict[str, int] = {}


def safe(fn: Callable[[], object], *, what: str = "operation",
         level: str = "warn", max_warns: int = 3) -> bool:
    """Run ``fn()``; a raised exception is logged at ``level`` and swallowed.

    The single-task-must-not-escape rule makes bare ``try/except: pass``
    the norm across cgbench — ``safe()`` is the variant for TRACE-WRITE
    paths (trial logs, merged postmortem files), where a silently
    dropped write hides missing evidence at postmortem time.  The first
    ``max_warns`` failures per distinct ``what`` are logged, later ones
    stay silent.  Returns True on success, False on failure.  Never
    raises.
    """
    try:
        fn()
        return True
    except Exception as exc:
        _n = _safe_warns.get(what, 0) + 1
        _safe_warns[what] = _n
        if _n <= max_warns:
            log(level, f"{what} failed: {exc!r}"
                + ("" if _n < max_warns else " — further failures silent"))
        return False


def setup_console_utf8() -> None:
    """Force UTF-8 on stdout/stderr (win32 only; harmless elsewhere)."""
    if sys.platform != "win32":
        return
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def configure_logging(debug: bool = False, log_file: Optional[str] = None) -> None:
    """Set the effective level and (optionally) tee diagnostics to a file."""
    global _level, _log_file
    _level = "debug" if debug else "info"
    if log_file:
        try:
            _log_file = open(log_file, "a", encoding="utf-8")
        except Exception as e:
            log("warn", f"cannot open --log-file {log_file!r}: {e}")
            _log_file = None


def log(level: str, msg: str) -> None:
    """Emit one diagnostic line (stdout + optional log file).

    ``level`` ∈ {debug, info, warn, error}.  DEBUG lines are suppressed
    unless ``--debug`` was passed.  Never raises — logging must not take
    the runner down.
    """
    if level == "debug" and _level != "debug":
        return
    line = f"[{_LEVEL_TAG.get(level, level.upper())}] {msg}"
    try:
        print(line)
        sys.stdout.flush()
    except Exception:
        pass
    if _log_file is not None:
        try:
            _log_file.write(line + "\n")
            _log_file.flush()
        except Exception:
            pass
