"""Input-only candidate worker shared with the interactive verifier.

Runtime checks detect prohibited effects and inconsistent repeated calls;
they are not a proof of functional purity or an in-process security sandbox."""
WORKER_SOURCE = r'''
import builtins
import importlib.util
import json
import sys
import os
sys.dont_write_bytecode = True

_ACTIVE = [False]
_VIOLATIONS = []

_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


def _install_kernel_guard():
    """Irreversible Linux filter: candidate cannot fork/exec or use sockets.

    Python reflection can tamper with Python hooks. Keep these effects denied
    by the kernel as well, with SIGSYS rather than a catchable exception.
    """
    if not sys.platform.startswith('linux'):
        return {'active':False,'reason':'non-Linux feedback worker'}
    import ctypes, platform
    architectures={
        'x86_64':(0xc000003e,(41,42,53,56,57,58,59,101,272,308,310,311,322,435)),
        'aarch64':(0xc00000b7,(97,117,198,199,203,220,221,268,270,271,281,435)),
    }
    machine=platform.machine()
    if machine not in architectures:raise RuntimeError('unsupported kernel guard architecture: '+machine)
    arch,denied=architectures[machine]
    class Filter(ctypes.Structure):
        _fields_=[('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint)]
    class Program(ctypes.Structure):
        _fields_=[('length',ctypes.c_ushort),('filters',ctypes.POINTER(Filter))]
    kill=0x80000000
    instructions=[(0x20,0,0,4),(0x15,1,0,arch),(0x06,0,0,kill),(0x20,0,0,0),
                  (0x35,0,1,0x40000000),(0x06,0,0,kill)]
    for nr in denied:instructions.extend([(0x15,0,1,nr),(0x06,0,0,kill)])
    instructions.append((0x06,0,0,0x7fff0000))
    filters=(Filter*len(instructions))(*(Filter(*row) for row in instructions))
    program=Program(len(instructions),filters)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(38,1,0,0,0) or libc.prctl(22,2,ctypes.byref(program),0,0):
        raise OSError(ctypes.get_errno(),'could not install candidate seccomp guard')
    return {'active':True,'mechanism':'seccomp-bpf','architecture':machine,
            'denied_effects':['process_creation','exec','sockets','namespace_changes','ptrace','process_vm'],
            'violation_action':'SIGSYS'}


try:
    _KERNEL_GUARD=_install_kernel_guard()
    if 'status' in globals():
        status.write(json.dumps({'kernel_effect_guard':_KERNEL_GUARD})+'\n');status.flush()
except BaseException as guard_error:
    if 'status' in globals():
        status.write(json.dumps({'error':'kernel guard setup failed: '+str(guard_error)})+'\n');status.flush()
    raise


def _in_stdlib(name):
    """True when *name*'s top-level module is Python standard library."""
    return name.split(".")[0] in _STDLIB


def _in_candidate():
    """True when the current stack contains a frame of the candidate
    module (loaded under the name "candidate")."""
    try:
        f = sys._getframe()
        while f is not None:
            if f.f_globals.get("__name__") == "candidate":
                return True
            f = f.f_back
    except Exception:
        pass
    return False


class _JunkOut:
    """Write-only sink: captures candidate print() output per call."""

    def __init__(self, sink):
        self._sink = sink

    def write(self, s):
        self._sink.append(s)

    def flush(self):
        pass


_orig_open = builtins.open
_orig_import = builtins.__import__


def _violation(message):
    _VIOLATIONS.append(message)
    raise PermissionError(message)


def _audit(event, args):
    if not _ACTIVE[0]:
        return
    if event in {"os.listdir", "os.scandir"}:
        frame = sys._getframe()
        while frame:
            if frame.f_globals.get("__name__", "") in ("importlib._bootstrap_external", "_frozen_importlib_external"):
                return
            frame = frame.f_back
    if (event.startswith(("subprocess.", "ctypes.", "socket.")) or
            event in {"os.system", "os.fork", "os.forkpty", "os.posix_spawn",
                      "os.exec", "os.spawn", "os.listdir", "os.scandir",
                      "os.remove", "os.rename", "os.mkdir", "os.rmdir",
                      "os.chdir", "os.putenv", "os.unsetenv", "sys.settrace",
                      "sys.setprofile"}):
        _violation("candidate side effect forbidden: " + event)
    if event == "open":
        path = args[0]
        # Import machinery needs read access to source/bytecode. Arbitrary
        # candidate reads/writes (including judge input/status channels) do not.
        filename = os.path.realpath(os.fsdecode(path)) if isinstance(path, (str, bytes)) else ""
        flags = args[2] if len(args) > 2 else 0
        writing = isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        importing = False
        frame = sys._getframe()
        while frame:
            if frame.f_globals.get("__name__", "") in ("importlib._bootstrap_external", "_frozen_importlib_external"):
                importing = True
                break
            frame = frame.f_back
        stdlib = os.path.realpath(sys.base_prefix) + os.sep
        allowed = (filename == os.path.realpath(sys.argv[1]) or
                   (filename.startswith(stdlib) and "site-packages" not in filename and "dist-packages" not in filename))
        if writing or not (importing and allowed):
            _violation("candidate file access forbidden: " + str(path))


sys.addaudithook(_audit)

def _guarded_open(file, *args, **kwargs):
    if isinstance(file, (str, bytes)):
        if "data.json" in str(file).replace("\\", "/").lower():
            _violation("candidate attempted to open data.json - forbidden")
    return _orig_open(file, *args, **kwargs)


def _guarded_import(name, *args, **kwargs):
    # Relative imports inside a standard-library package carry names such
    # as "_parser" (tomllib) or "" (from . import X), not a top-level name.
    level = kwargs.get("level", args[3] if len(args) > 3 else 0)
    caller_globals = kwargs.get("globals", args[0] if args else None) or {}
    package = caller_globals.get("__package__")
    resolved = name
    if level and package:
        resolved = importlib.util.resolve_name("." * level + name, package)
    if _in_stdlib(resolved) or _in_stdlib(caller_globals.get("__name__", "")) or not _in_candidate():
        return _orig_import(name, *args, **kwargs)
    _VIOLATIONS.append("non-standard-library import: " + name)
    raise ImportError(
        "candidate attempted to import %r - only Python standard-library "
        "modules are allowed" % (name,))


def _guarded_input(*args, **kwargs):
    _violation("input() is not allowed in candidate code")


def _guarded_breakpoint(*args, **kwargs):
    _violation("breakpoint() is not allowed in candidate code")


builtins.open = _guarded_open
builtins.__import__ = _guarded_import
builtins.input = _guarded_input
builtins.breakpoint = _guarded_breakpoint

# Load the candidate with stdout/stderr redirected: module-level prints
# must not corrupt the protocol channel.
junk0 = []
old_out, old_err = sys.stdout, sys.stderr
try:
    sys.stdout = sys.stderr = _JunkOut(junk0)
    spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    with _orig_open(sys.argv[1], encoding="utf-8-sig") as source_file:
        candidate_code = compile(source_file.read(), sys.argv[1], "exec")
    _ACTIVE[0] = True
    exec(candidate_code, mod.__dict__)
    _ACTIVE[0] = False
    p = getattr(mod,'p',None)
    if not callable(p):
        _violation("module must define a callable 'p'")
except BaseException as e:
    _ACTIVE[0] = False
    sys.stdout, sys.stderr = old_out, old_err
    print(json.dumps([3 if _VIOLATIONS else 1, [type(e).__name__, str(e)[:500]],
                      "".join(junk0)[:4096]], ensure_ascii=True), flush=True)
    sys.exit(1)
sys.stdout, sys.stderr = old_out, old_err

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    junk = []
    resp = None
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout = sys.stderr = _JunkOut(junk)
        inp = json.loads(line)
        _ACTIVE[0] = True
        out = p(json.loads(line))
        try:
            # The output container and every row must be a list or a
            # tuple — map/generator/filter/iterator rows are REJECTED
            # (kind 2), so only fully-materialized grids pass.  An
            # uniterable output (None, scalars) hits the same kind-2
            # path instead of crashing the verifier.
            if isinstance(out, (list, tuple)) and \
                    all(isinstance(r, (list, tuple)) for r in out):
                grid = [list(r) if not isinstance(r, list) else r
                        for r in out]
                # Freeze before the second call so an aliased mutable output
                # cannot hide a changed result. Each invocation gets a fresh
                # input; in-place grid algorithms remain valid.
                frozen = json.loads(json.dumps(grid, ensure_ascii=True))
                again = p(json.loads(line))
                if not isinstance(again, (list, tuple)) or not all(isinstance(r, (list, tuple)) for r in again):
                    _violation("p must return a consistent grid on repeated input")
                if frozen != [list(r) for r in again]:
                    _violation("p depends on call state: repeated input changed output")
                if _VIOLATIONS:
                    raise PermissionError(_VIOLATIONS[-1])
                resp = [0, frozen]
            else:
                resp = [2, repr(out)[:500]]
        except TypeError:
            resp = [2, repr(out)[:500]]
    except BaseException as e:
        resp = [3 if _VIOLATIONS else 1, [type(e).__name__, str(e)[:500]]]
    finally:
        _ACTIVE[0] = False
        sys.stdout, sys.stderr = old_out, old_err
    if _VIOLATIONS:
        resp=[3,['RuleViolation','; '.join(_VIOLATIONS[-5:])]]
    resp.append("".join(junk)[:4096])
    print(json.dumps(resp, ensure_ascii=True), flush=True)
'''

if __name__ == "__main__":
    import json, sys, platform, runpy, time
    if len(sys.argv)>1 and sys.argv[1]=='--files':
        import resource
        status=open('/exchange/status.json','w',encoding='utf8',buffering=1)
        runtime={'version':platform.python_version(),'executable':sys.executable,
                 'implementation':platform.python_implementation()}
        status.write(json.dumps({'started': True, 'started_at':time.time(), 'python_runtime': runtime})+'\n'); status.flush()
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024*1024,8*1024*1024))
            sys.stdin=open('/inputs.jsonl',encoding='utf8')
            sys.stdout=open('/exchange/responses.jsonl','w',encoding='utf8',buffering=1)
            sys.stderr=open('/exchange/stderr.txt','w',encoding='utf8',buffering=1)
        except BaseException as e:
            status.write(json.dumps({'error': f'{type(e).__name__}: {e}'})+'\n'); status.flush()
            raise
        sys.argv=[sys.argv[0],'/candidate.py']
        try:
            # Preflight the frozen candidate bytes before the candidate
            # module can execute.  A missing/unreadable file here is a
            # mount/permission/LSM failure, not a candidate syntax error,
            # so it must be reported through the status channel as an
            # infrastructure error rather than as an invalid solution.
            with open('/candidate.py','rb') as candidate_file:
                candidate_file.read(1)
        except BaseException as e:
            status.write(json.dumps({'error': f'candidate preflight failed: {type(e).__name__}: {e}'})+'\n'); status.flush()
            raise
        try:
            # Parse syntax and apply rules with this image's AST/stdlib, then
            # execute with the very same interpreter. Host Python may differ.
            try:
                rules=runpy.run_path('/judge_rules.py')
                encoding_error=rules['check_utf8']('/candidate.py')
                violations=([encoding_error] if encoding_error else
                    rules['check_imports']('/candidate.py')+rules['check_data_json_access']('/candidate.py'))
            except Exception as e:
                status.write(json.dumps({'error':f'rule preflight failed: {type(e).__name__}: {e}'})+'\n');status.flush()
                raise
            status.write(json.dumps({'rule_violations':violations})+'\n');status.flush()
            if violations:
                raise SystemExit(0)
            exec(WORKER_SOURCE)
        finally:
            try:
                status.write(json.dumps({'finished': True,'finished_at':time.time()})+'\n'); status.flush()
            except BaseException:
                pass
    else:
        exec(WORKER_SOURCE)
