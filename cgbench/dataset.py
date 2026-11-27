"""Task dataset loading, the --prompt install, and
the startup-prep helpers that used to live in main.py (bundled-agent
resolution, stale-prompt healing, external prompt install)."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .config import DATASET_FILE, EXTRA_DATASET_FILE, START_TEST


def load_dataset(dataset: str = "base") -> List[Dict]:
    """Load the task manifest for the requested dataset."""
    manifest = {"base": DATASET_FILE, "extra": EXTRA_DATASET_FILE}[dataset]
    if not manifest.is_file():
        print(f"[ERROR] Dataset file not found: {manifest}")
        sys.exit(1)
    records = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def filter_dataset(
    records: List[Dict],
    task_ids: Optional[List[int]] = None,
    limit: Optional[int] = None,
    difficulty: Optional[str] = None,
) -> List[Dict]:
    """Filter dataset records by various criteria."""
    if task_ids:
        ids_set = set(task_ids)
        records = [r for r in records if r["task_id"] in ids_set]
    if difficulty:
        records = [r for r in records if r.get("difficulty") == difficulty]
    if limit is not None:
        if limit<0:raise ValueError('limit must be nonnegative')
        records=records[:limit]
    return records


def task_label(seq_num: int, task_id: int = 0) -> str:
    """Canonical per-task directory label ``task<seq:03d>``.

    The sequence number is the ID within the selected dataset.
    See ``arc_task_id`` in its manifest for the original task ID.

    Single source of truth for the output-directory naming convention —
    main / environments / tracing / reporting must all go through here.
    """
    return f"task{seq_num:03d}"


#: This process's external prompt source — an immutable, content-addressed
#: copy under Start_test/.prompts/ (see install_external_prompt).  The key
#: property: it is PER-PROCESS state, never the shared Start_test/Prompt.md.
#: Concurrent runs (each with its own --prompt) therefore install and read
#: their OWN file and can never overwrite or restore each other's prompt.
_active_prompt_source: Optional[Path] = None

#: The ORIGINAL filename of the --prompt file (e.g. "Prompt2.md"), kept so
#: the prompt is injected into the container under its own name.
_active_prompt_name: str = ""


def prompt_file() -> Path:
    """THIS process's prompt source file.

    The shared Start_test/Prompt.md by default, or the immutable per-run
    copy installed by install_external_prompt when --prompt is given.
    """
    return _active_prompt_source or START_TEST / "Prompt.md"


def prompt_name() -> str:
    """The filename the prompt is injected under (workspace / container).

    "Prompt.md" by default; with --prompt it keeps the given file's
    ORIGINAL name (e.g. Prompt2.md) — the prompt is injected as-is,
    never renamed to Prompt.md / CLAUDE.md.
    """
    return _active_prompt_name or "Prompt.md"


#: Immutable per-run prompt snapshot.  The instruction must not be
#: rebuilt from the shared Prompt.md after the agent starts: the default
#: prompt is a normal host file and a privileged/legacy container could
#: otherwise change later tasks' instructions.  main() calls
#: snapshot_prompt() before any agent container exists; build_docker_instruction
#: and the summary use the cached text/hash.
_prompt_snapshot_text: Optional[str] = None
_prompt_snapshot_sha256: Optional[str] = None


def snapshot_prompt() -> str:
    """Read the current prompt source once and freeze it for this process."""
    global _prompt_snapshot_text, _prompt_snapshot_sha256
    path = prompt_file()
    try:
        data = path.read_bytes()
        text = data.decode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
    except OSError:
        text = ""
        digest = ""
    _prompt_snapshot_text = text
    _prompt_snapshot_sha256 = digest
    return text


def prompt_text() -> str:
    """The frozen prompt content (fallback: read the source now)."""
    if _prompt_snapshot_text is not None:
        return _prompt_snapshot_text
    try:
        return prompt_file().read_text(encoding="utf-8")
    except OSError:
        return ""


def prompt_sha256() -> str:
    """Full SHA-256 of the frozen prompt source (empty when unreadable)."""
    if _prompt_snapshot_sha256 is not None:
        return _prompt_snapshot_sha256
    try:
        return hashlib.sha256(prompt_file().read_bytes()).hexdigest()
    except OSError:
        return ""


def install_external_prompt(prompt_file: str) -> Optional[Path]:
    """Install an external prompt for this run — race-free.

    The old implementation copied ``prompt_file`` OVER the benchmark's
    shared Start_test/Prompt.md and restored it via an atexit hook
    (backup: Prompt.md.default).  With two runs in parallel the
    swap/restore raced across processes: run B's swap overwrote run A's
    live Prompt.md (agents mid-run picked up the wrong instructions),
    and whichever run exited first deleted Prompt.md.default while the
    other still needed it — its restore then removed Prompt.md entirely.

    Now the prompt is copied to an immutable, content-addressed file
    (Start_test/.prompts/prompt_<sha8>.md) recorded as THIS process's
    prompt source.  Nothing shared is ever written and nothing is ever
    restored: consumers (Docker volume mounts)
    read this process's copy, so concurrent runs are fully independent.
    Same content reuses the same file; different content never collides;
    no file a live run reads is ever modified or deleted.

    Returns the installed path, or None when ``prompt_file`` already IS
    the default Prompt.md itself.
    """
    src = Path(prompt_file)
    target = START_TEST / "Prompt.md"
    if src.resolve() == target.resolve():
        print("[INFO] --prompt points at the default Prompt.md itself; "
              "nothing to do.")
        return None
    if not src.is_file():
        raise SystemExit(f"--prompt file not found: {prompt_file}")

    _dir = START_TEST / ".prompts"
    try:
        _dir.mkdir(exist_ok=True)
        _digest = hashlib.sha256(src.read_bytes()).hexdigest()[:8]
        _installed = _dir / f"prompt_{_digest}.md"
        if not _installed.exists():
            shutil.copy2(src, _installed)
    except OSError as e:
        raise SystemExit(f"Failed to install external prompt: {e}")

    global _active_prompt_source, _active_prompt_name
    _active_prompt_source = _installed
    _active_prompt_name = src.name
    print(f"[INFO] External prompt installed for this run "
          f"(per-process copy, shared Prompt.md untouched): "
          f"{src} → {_installed}")
    return _installed


# ═══════════════════════════════════════════════════════════════════════════
# Startup prep (called by main.main before the run starts)
# ═══════════════════════════════════════════════════════════════════════════

def _install_prompt(args) -> None:
    """Install external prompt (if given)."""
    if args.prompt:
        install_external_prompt(args.prompt)
        # Docker mode mounts the prompt from this process's source at
        # container start — no workspace refresh needed.
