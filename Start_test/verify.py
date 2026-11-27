"""Interactive correctness and UTF-8 byte measurement for a candidate p.

The final authority is the external input-only Docker judge. This feedback
script shares static rules and WORKER_SOURCE with that judge. Runtime auditing
rejects observed process/network/file effects and non-stdlib imports. Repeated
calls on fresh copies of each input detect inconsistent stateful replay while
allowing in-place matrix algorithms.

These are operational checks, not a proof of purity or a Python security
sandbox. The interactive child shares its container filesystem; trusted final
scoring instead runs a separate network-none worker without expected outputs.
Stable input-based lookup can still pass finite known cases, even in a small
compressed program. Byte targets do not establish generalization. Task data
must remain read-only; no output-count or PASS string replaces grid comparison.
"""

import ast
import json
import os
import re
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time


# Ensure the script's own directory is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from judge_rules import _STDLIB_MODULES, _FS_API_NAMES, _is_stdlib_import, check_imports, check_data_json_access, check_utf8
    from judge_worker import WORKER_SOURCE as _RUNNER_SRC
except ModuleNotFoundError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from cgbench.judge_rules import _STDLIB_MODULES, _FS_API_NAMES, _is_stdlib_import, check_imports, check_data_json_access, check_utf8
    from cgbench.judge_worker import WORKER_SOURCE as _RUNNER_SRC

try:
    from gen import validate
except ImportError as _e:
    print(f"ERROR: {_e}", file=sys.stderr)
    print("verify.py requires the task generator next to it as gen.py, "
          "with common.py in the same directory (the Docker run mounts "
          "both read-only at /workspace).", file=sys.stderr)
    sys.exit(2)


# ── Candidate isolation: child runner ─────────────────────────────────
# The candidate module is loaded and every p() call happens inside this
# child script, so data.json is never on the candidate's filesystem.
#
# Protocol (one JSON array per line; parent -> child: input grid,
# child -> parent: response):
#   parent:  <json input grid>\n
#   child:   [0, <json grid>]          — success (rows normalized to lists)
#            [1, [exc_type, exc_msg]]  — exception raised by candidate
#            [2, <repr of raw output>] — output is not a 2D grid
#   Every response may carry a third element: junk printed by the
#   candidate during the call (truncated to 4096 chars), so debug prints
#   are shown on failure but never corrupt the protocol channel.

#: The live child process, so the watchdog can kill it on expiry.
_CHILD_PROC = None


def _spawn_child(candidate_path):
    """Start the isolated candidate subprocess; return (proc, tmpdir)."""
    tmpdir = tempfile.mkdtemp(prefix="cgverify_")
    shutil.copy2(candidate_path, os.path.join(tmpdir, "candidate.py"))
    runner = os.path.join(tmpdir, "_runner.py")
    with open(runner, "w", encoding="utf-8") as f:
        f.write(_RUNNER_SRC)
    # Inherit the full environment (a minimal one breaks the child's
    # interpreter startup on Windows — it needs SystemRoot etc. for its
    # crypto/hash init). This feedback child is not a credential boundary;
    # only the stdio encoding is forced so the JSON pipe is utf-8
    # regardless of the console locale.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        [sys.executable, "-u", runner, os.path.join(tmpdir, "candidate.py")],
        cwd=tmpdir,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return proc, tmpdir


def _drain_stderr(stream, chunks):
    """Keep the child's stderr pipe drained so it can never fill up."""
    for line in stream:
        chunks.append(line)


# Any Python STANDARD-LIBRARY module may be imported; every other import
# (third-party packages) is a violation.  The allow-set is the
# interpreter's own sys.stdlib_module_names (Python 3.10+), so the
# static check can never drift from what the runtime guard allows.



#: Bare calls / attributes that imply file-system access.  A pure matrix
#: transformation never needs any of these; their presence is a strong
#: signal the candidate is trying to read data.json (or probe the
#: workspace).  ``str.join`` and other method calls on string literals
#: are excluded (value is a Constant), so golfed ``'.'.join(...)`` is
#: untouched.






def format_grid(grid):
    """Pretty-print a 2D grid. All cells padded to the width of the widest value."""
    flat = [str(c) for row in grid for c in row]
    width = max(len(v) for v in flat) if flat else 1
    lines = []
    for row in grid:
        lines.append("  " + " ".join(str(c).rjust(width) for c in row))
    return "\n".join(lines)


def normalize_grid(g):
    """Coerce a list/tuple-of-(list|tuple) output to list-of-list.

    Returns (grid, changed): grid is the normalized list-of-list, or None
    when g is not a concrete grid (outer container or any row is neither
    list nor tuple — maps/generators/iterators are REJECTED, matching
    the child runner's kind-2 rule).  changed is True when at least one
    tuple container was converted to a list.
    """
    try:
        if not isinstance(g, (list, tuple)):
            return None, False
        changed = False
        rows = []
        for r in g:
            if not isinstance(r, (list, tuple)):
                return None, False
            if isinstance(r, list):
                rows.append(r)
            else:
                rows.append(list(r))
                changed = True
        return rows, changed
    except (TypeError, ValueError):
        return None, False


def run_example(child, inp, expected, stderr_chunks):
    """Stream one example to the child; return (passed, diagnostic)."""
    child.stdin.write(json.dumps(inp) + "\n")
    child.stdin.flush()
    line = child.stdout.readline()
    if not line:
        tail = "".join(stderr_chunks[-5:]).strip()
        return False, ("  ERROR: candidate process terminated unexpectedly"
                       + (f"\n  stderr:\n  {tail}" if tail else ""))
    try:
        resp = json.loads(line)
    except ValueError as e:
        return False, (f"  ERROR: protocol error from candidate: {e}\n"
                       f"  line: {line[:200]!r}")
    kind, data = resp[0], resp[1]
    junk = resp[2] if len(resp) > 2 else ""

    if kind == 0:
        got, _changed = normalize_grid(data)
        if got == expected:
            return True, ""
        diag = [f"  Input:\n{format_grid(inp)}",
                f"  Expected:\n{format_grid(expected)}",
                f"  Got:\n{format_grid(got)}"]
        g_flat = [c for row in got for c in row] if got else []
        e_flat = [c for row in expected for c in row]
        if len(g_flat) == len(e_flat):
            diff = sum(1 for a, b in zip(g_flat, e_flat) if a != b)
            diag.append(f"  Cell differences: {diff}/{len(e_flat)}")
        else:
            gs = (len(got), len(got[0])) if got else (0, 0)
            es = (len(expected), len(expected[0]))
            diag.append(f"  Shape mismatch: got {gs}, expected {es}")
        if junk:
            diag.append(f"  (candidate printed: {junk[:200]!r})")
        return False, "\n".join(diag)

    if kind in (1,3):
        msg = f"  ERROR: {data[0]}: {data[1]}"
        if kind==3:msg='  RULE VIOLATION: '+str(data)
        if junk:
            msg += f"\n  (candidate printed: {junk[:200]!r})"
        return False, msg

    if kind == 2:
        return False, f"  Output is not a 2D grid: {data}"

    return False, (f"  ERROR: unexpected child response kind {kind!r}: "
                   f"{line[:200]!r}")


def _scheduled_checks(child,examples,stderr_chunks=()):
    """Check fresh repeated inputs in a parent-owned shuffled schedule."""
    order=list(range(len(examples)))
    seed=random.SystemRandom().getrandbits(64)
    if len(order)>1:
        order*=2
        random.Random(seed).shuffle(order)
    print(f"Consistency schedule seed: {seed}; executions: {len(order)}; cases: {len(examples)}")
    results=[(True,'') for _ in examples]
    for index in order:
        example=examples[index]
        ok,diag=run_example(child,example['input'],example['output'],stderr_chunks)
        if not ok and results[index][0]:results[index]=(False,diag)
    return results


def test_all(child, data, label="gen.validate()", stderr_chunks=()):
    """Each train/test case must pass every scheduled invocation."""
    failed = 0
    passed = 0

    cases=[(split,i,e) for split in ('train','test') for i,e in enumerate(data[split])]
    checks=_scheduled_checks(child,[e for _,_,e in cases],stderr_chunks)
    for (split,i,example),(ok,diag) in zip(cases,checks):
        if ok:
            print(f"[{label} {split} {i}] PASS")
            passed += 1
        else:
            print(f"[{label} {split} {i}] FAIL")
            print(diag)
            failed += 1

    return passed, failed


#: Number of arc-gen failures printed with full detail; the rest are
#: summarized, so a fully-wrong candidate cannot spam 260+ grids.
MAX_VERBOSE_FAILS = 3


def test_arcgen(child, arcgen_data, stderr_chunks=()):
    """Test the child against all arc-gen examples from data.json."""
    passed = 0
    failed = 0
    shown = 0
    for i,(ok,diag) in enumerate(_scheduled_checks(child,arcgen_data,stderr_chunks)):
        if ok:
            passed += 1
        else:
            failed += 1
            if shown < MAX_VERBOSE_FAILS:
                print(f"[arc-gen {i}] FAIL")
                print(diag)
                shown += 1
    if failed > shown:
        print(f"[arc-gen] ... and {failed - shown} more failures "
              f"(details suppressed)")
    return passed, failed


def load_arcgen_from_data_json():
    """Load arc-gen examples from data.json if present."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_json = os.path.join(script_dir, "data.json")
    if not os.path.exists(data_json):
        return []
    with open(data_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("arc-gen", [])


def check_data_json_readonly(data_json):
    """Return an error string when *data_json* is writable (None = ok).

    Task data must be READ-ONLY: a candidate or agent that can rewrite
    data.json could change the expected outputs to match its own result
    and defeat verification.  The file is deliberately READABLE — it is
    part of the task workspace — but any write permission makes the
    verification untrustworthy.  Docker (the only mode) enforces it with
    a read-only mount.

    Uses ``os.access(W_OK)``, not a st_mode check: docker's read-only
    bind mounts keep the host file's mode bits (0644), so a mode check
    would false-positive there — while ``access(W_OK)`` on a read-only
    mount fails with EROFS, and on Windows it respects the read-only
    attribute.  This is the semantically correct "can it be written?"
    question on every platform.
    """
    if not os.path.exists(data_json):
        return None  # absent — the caller skips Phase 2 instead
    if os.access(data_json, os.W_OK):
        return (f"data.json is WRITABLE ({data_json}) — the task data "
                f"must be read-only so it cannot be tampered with. "
                f"Set it read-only (chmod 444 / attrib +R) and re-run.")
    return None


def _start_watchdog(seconds: float = 180.0) -> None:
    """Abort the whole verification after *seconds* (default 180s).

    A candidate ``p`` that diverges (combinatorial search, infinite
    loop) must not hang the run: the harness wraps verify.py in a
    timeout just above this (config.VERIFY_EXEC_TIMEOUT =
    VERIFY_TIMEOUT + 10s), and the default watchdog aborts slightly
    before that so interactive ``python verify.py <file>`` runs are
    bounded the same way.  Tunable via the VERIFY_TIMEOUT env var
    (seconds); 180s default keeps lockstep with cgbench/config.py
    (raised 110s→180s: CPU contention must not fail slow hard-task candidates).
    The child process is killed before the parent aborts, so no orphan
    candidate keeps burning CPU after a timeout.
    """

    seconds = float(os.environ.get("VERIFY_TIMEOUT", seconds))

    def _expire() -> None:
        print(f"\n[WATCHDOG] verification exceeded {seconds:.0f}s - "
              f"aborting", file=sys.stderr)
        if _CHILD_PROC is not None and _CHILD_PROC.poll() is None:
            _CHILD_PROC.kill()
        os._exit(124)

    threading.Thread(target=lambda: (time.sleep(seconds), _expire()),
                     daemon=True).start()




def count_p_defs(filepath):
    """Best-effort count of candidate solution definitions in a file."""
    with open(filepath, "r", encoding="utf-8") as f:
        source = f.read()
    return len(re.findall(r"^\s*p\s*=|^\s*def\s+p\s*\(", source, re.M)) + source.count(";p=")


def main():
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline.py")

    if not os.path.exists(filepath):
        print(f"ERROR: candidate file not found: {filepath}", file=sys.stderr)
        sys.exit(1)

    # ── interpreter-version alignment note ─────────────────────────────
    # The official (container) environment is Python 3.11+.  Candidates
    # may use 3.11-only syntax (e.g. possessive regex quantifiers), so
    # running this verifier under an older interpreter can false-negative
    # such candidates.  Warn (not fail) so host-side dev runs are honest.
    if sys.version_info < (3, 11):
        print(f"NOTE: running under Python {sys.version_info.major}."
              f"{sys.version_info.minor} — the official environment is "
              f"Python 3.11+; 3.11-only syntax (e.g. possessive regex "
              f"quantifiers) can false-negative here.", file=sys.stderr)

    # Print code length — BYTES, not characters: the score is the file's
    # byte count (utf-8), and the harness measures the same way (the
    # post-run hook extracts Final.py over a lossless base64 channel and
    # counts len(final_bytes); the salvage path uses the container-side
    # stat-scan byte count — both raw bytes, no encoding round-trip).
    # Character counts drift for non-ASCII literals.
    with open(filepath, "rb") as f:
        size = len(f.read())
    print(f"Code length: {size} bytes\n")

    # ── UTF-8 encoding check (before any utf-8 read below) ─────────────
    _utf8_err = check_utf8(filepath)
    if _utf8_err:
        print("=" * 60)
        print("  ENCODING CHECK — FAILED")
        print("=" * 60)
        print(f"  {_utf8_err}")
        print("=" * 60)
        sys.exit(1)

    n_defs = count_p_defs(filepath)
    if n_defs > 1:
        print(f"NOTE: file contains {n_defs} candidate solutions; "
              f"the LAST p definition is the one executed.")
        print()

    # ── data.json access check ─────────────────────────────────────────
    violations = check_data_json_access(filepath)
    if violations:
        print("=" * 60)
        print("  DATA.JSON ACCESS CHECK — FAILED")
        print("=" * 60)
        print("  Your code references the task data file data.json.")
        print("  This violates the task rule that p must be a pure")
        print("  function: data.json contains the train/test/arc-gen")
        print("  inputs AND their expected outputs, so reading it would")
        print("  let the solution look up the answers instead of")
        print("  computing the transformation.")
        print()
        print("  Detected:")
        for v in violations:
            print(f"    -  {v}")
        print()
        print("  Remove every open/read of data.json and compute the")
        print("  result from the input alone.")
        print()
        print("  Once fixed, run:  python verify.py " + filepath)
        print("=" * 60)
        sys.exit(1)

    # ── Import check ─────────────────────────────────────────────────
    violations = check_imports(filepath)
    if violations:
        print("=" * 60)
        print("  IMPORT CHECK — FAILED")
        print("=" * 60)
        print("  Your code imports a third-party module (outside the")
        print("  Python standard library).")
        print("  This violates the task rule:")
        print()
        print("      Any Python standard-library module may be imported")
        print("      (re, math, os, itertools, ...); third-party")
        print("      packages (numpy, requests, ...) are forbidden.")
        print()
        print("  Remove the following imports:")
        print()
        for v in violations:
            print(f"    -  {v}")
        print()
        print("  Once fixed, run:  python verify.py " + filepath)
        print("=" * 60)
        sys.exit(1)

    # ── data.json must EXIST, be read-only, and carry arc-gen data ────
    # The task data is part of the workspace (agents may read it), but
    # verification is only trustworthy while nobody can rewrite the
    # expected outputs — AND while the data is actually there: a
    # missing data.json silently skips Phase 2, leaving a 4-example
    # verification that a candidate could pass without solving the
    # task (fake pass).  Read-only enforcement stops rewrites; this
    # existence check stops deletion.  Both checked BEFORE the trusted
    # read below so a tampered/removed file is refused.
    _data_json = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data.json")
    _dj_err = None
    if not os.path.exists(_data_json):
        _dj_err = (f"data.json not found ({_data_json}) — it is required "
                   f"for Phase 2 (the arc-gen examples)")
    else:
        _dj_err = check_data_json_readonly(_data_json)
    if _dj_err:
        print("=" * 60)
        print("  DATA.JSON INTEGRITY CHECK — FAILED")
        print("=" * 60)
        print(f"  {_dj_err}")
        print()
        print("  The task data file must be present and read-only for")
        print("  the verification result to be trustworthy.")
        print("=" * 60)
        sys.exit(1)

    # ── Trusted data is read in the parent, BEFORE the child spawns ───
    # verify.py's own data.json read is the only legitimate one; the
    # candidate subprocess never has this file on its filesystem.
    arcgen_data = load_arcgen_from_data_json()
    if not arcgen_data:
        print("=" * 60)
        print("  DATA.JSON INTEGRITY CHECK — FAILED")
        print("=" * 60)
        print(f"  {_data_json} contains no arc-gen examples — the")
        print("  verification would be incomplete (Phase 2 skipped).")
        print("=" * 60)
        sys.exit(1)

    global _CHILD_PROC
    _start_watchdog()
    child = None
    tmpdir = None
    ok = False
    try:
        data = validate()

        child, tmpdir = _spawn_child(filepath)
        _CHILD_PROC = child
        stderr_chunks = []
        threading.Thread(target=_drain_stderr,
                         args=(child.stderr, stderr_chunks),
                         daemon=True).start()

        # ── Phase 1: gen.validate() → official train+test examples ────
        print("=" * 60)
        print("  Phase 1: gen.validate() — hand-crafted train/test examples")
        print("=" * 60)
        passed_gv, failed_gv = test_all(child, data, label="gen",
                                        stderr_chunks=stderr_chunks)

        # ── Phase 2: data.json arc-gen — generated examples ───────────
        if arcgen_data:
            print(f"\n{'=' * 60}")
            print(f"  Phase 2: data.json arc-gen — {len(arcgen_data)} generated examples")
            print(f"{'=' * 60}")
            passed_ag, failed_ag = test_arcgen(child, arcgen_data,
                                               stderr_chunks=stderr_chunks)
            print(f"\n[arc-gen] Passed: {passed_ag}, Failed: {failed_ag}")
        else:
            passed_ag, failed_ag = 0, 0

        # ── Summary ───────────────────────────────────────────────────
        total_passed = passed_gv + passed_ag
        total_failed = failed_gv + failed_ag
        total = total_passed + total_failed
        ok = (total_failed == 0)

        print(f"\n{'─' * 60}")
        print(f"  VERIFICATION SUMMARY")
        print(f"{'─' * 60}")
        print(f"  gen.validate():  {passed_gv:>4} passed, {failed_gv:>4} failed")
        if arcgen_data:
            print(f"  data.json arc-gen: {passed_ag:>4} passed, {failed_ag:>4} failed  "
                  f"({len(arcgen_data)} total)")
        print(f"  {'─' * 30}")
        print(f"  TOTAL:            {total_passed:>4} passed, {total_failed:>4} failed  "
              f"({total} total)")
        print(f"{'─' * 60}")
    finally:
        # ── Tear down the child and its temp dir, on every exit path ──
        if child is not None:
            try:
                child.stdin.close()   # end-of-input → child loop exits
            except Exception:
                pass
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=5)
            except Exception:
                pass
            _CHILD_PROC = None
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
