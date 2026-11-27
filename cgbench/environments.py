"""Docker enclave environment: builder, instruction, post-run hook.

Builds the environment, per-task instruction, and post-run hook for a
single task.  The hook verifies the agent's ``workdir/Final.py`` (or
salvages the best candidate from ``workdir/`` when the agent crashed or
hit the output-token cap) and returns a JSON summary string.  Docker
mode is the ONLY mode.
"""

import json
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import (
    CONTAINER_WORKDIR,
    DEFAULT_DOCKER_MEMORY,
    DEFAULT_IMAGE,
    CANDIDATE_PYTHON,
    DOCKER_SHARED_MOUNTS,
    START_TEST,
    VERIFY_EXEC_TIMEOUT,
    VERIFY_TIMEOUT,
    _SAMPLING_HINT,
)
from .dataset import prompt_file, prompt_name, prompt_text, task_label
from .logging_utils import log
from .artifacts import atomic_bytes, atomic_json, container_bytes
from .evidence import exception_record
from .termination import NORMAL_ENDS


_QUIESCE_SCRIPT = r'''# cgbench-quiesce
import json,os,pathlib,signal,time
if not pathlib.Path('/.dockerenv').exists() or os.getpid()==1:
    raise RuntimeError('quiesce is only allowed inside a task Docker container')
protected={1,os.getpid()}
pid=os.getppid()
while pid>1 and pid not in protected:
    protected.add(pid)
    try:
        status=pathlib.Path('/proc/%d/status'%pid).read_text()
        pid=int(next(line.split()[1] for line in status.splitlines() if line.startswith('PPid:')))
    except (OSError,StopIteration): break
def live():
    found=[]
    for path in pathlib.Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name) in protected: continue
        try:
            state=next(line.split()[1] for line in (path/'status').read_text().splitlines() if line.startswith('State:'))
            if state!='Z': found.append(int(path.name))
        except (OSError,StopIteration): pass
    return found
stopped=set()
for repeat in range(3):
    candidates=live()
    for pid in candidates:
        try: os.kill(pid,signal.SIGSTOP);stopped.add(pid)
        except ProcessLookupError: pass
    for pid in candidates:
        try: os.kill(pid,signal.SIGKILL)
        except ProcessLookupError: pass
    time.sleep(.03)
remaining=live()
print(json.dumps({'ok':not remaining,'terminated_processes':len(stopped),'remaining':remaining,'finished_at':time.time()}))
'''


async def quiesce_task_processes(env):
    """Stop residual agent/tool processes before final verification, on all exits."""
    try:
        result = await env.exec(['python', '-c', _QUIESCE_SCRIPT], timeout=15)
        if result.returncode:
            raise RuntimeError('task process cleanup failed: '+(result.stderr or '')[-200:])
        return json.loads(result.stdout)
    except Exception as exc:
        return {'ok': False, 'error': str(exc)}

# Candidate count is bounded during extraction. After an absent/invalid Final,
# salvage visits size-ordered candidates until a pass or complete exhaustion.


def _agent_crash_info(run_result: Any) -> tuple:
    """(returncode, crashed, timed_out) from a runner result's metrics."""
    rc = 0
    timed_out = False
    if hasattr(run_result, "metrics") and isinstance(run_result.metrics, dict):
        rc = run_result.metrics.get("returncode", 0)
        timed_out = bool(run_result.metrics.get("agent_timed_out", False))
    budget_end = timed_out or (getattr(run_result, 'metrics', {}) or {}).get('end_reason') == 'output_cap'
    return rc, rc != 0 and not budget_end, timed_out


def _agent_firewall_info(run_result: Any) -> str:
    """The egress-firewall state recorded by the runner on the result
    metrics (applied explicitly in runner._run_task_async).

    'active' (iptables whitelist applied) / 'failed' (iptables errored,
    fail-open) / 'skipped' (bridge URL unparseable or port-less) / 'off'
    (--no-docker-firewall) / 'unknown' (never recorded).
    """
    try:
        _m = getattr(run_result, "metrics", None)
        if isinstance(_m, dict):
            return str(_m.get("egress_firewall", "unknown"))
    except Exception:
        pass
    return "unknown"


def _hook_json(result: Dict, agent_rc: int, agent_crashed: bool,
               host_out: Optional[Path] = None,
               agent_timed_out: bool = False,
               egress_firewall: str = "unknown") -> str:
    """JSON-serialize a hook result with the shared tail fields.

    Every return site in the docker post-run hook used to repeat the
    same ``agent_crashed`` / ``agent_exit_code`` / ``host_output_dir``
    tail — a new field would need many edits.  Callers fill their
    fields (passed / salvaged / error / stdout / agent_stdout_bytes)
    BEFORE calling this.

    When ``host_out`` is given, the JSON is ALSO written to
    ``<host_out>/hook_result.json`` — the runner prefers this file over
    parsing the hook text out of the model-output channel, so a change
    in how the runner consumes the hook return value can never turn a
    finished task into "Unparseable output".
    """
    result["agent_crashed"] = agent_crashed
    result["agent_exit_code"] = agent_rc
    result["agent_timed_out"] = agent_timed_out
    result["egress_firewall"] = egress_firewall
    if host_out is not None:
        result["host_output_dir"] = str(host_out)
    # Internal fields must not leak into the serialized hook result: the
    # salvage helper returns ``_code`` (the full candidate source — a
    # duplicate of Final.py, which is already written to disk) — dropped;
    # ``_fname`` is promoted to the public ``best_file`` field (the
    # progress-curve end point reads it).
    result.pop("_code", None)
    _fn = result.pop("_fname", None)
    if _fn:
        result["best_file"] = _fn
    _json = json.dumps(result)
    if host_out is not None:
        try:
            atomic_json(host_out / "hook_result.json", result)
        except Exception:
            pass  # a lost side-file must never lose the task result
    return _json


# ═══════════════════════════════════════════════════════════════════════════
# Docker mode
# ═══════════════════════════════════════════════════════════════════════════

def check_docker_prerequisites() -> None:
    """Verify Docker daemon is running and the agent image exists.

    The image is the repo-fixed ``DEFAULT_IMAGE`` (built from
    ``Dockerfile.agent``) — the ``--image`` CLI knob was retired because
    varying it required authoring a custom image anyway (and that image
    would be tagged with the standard tag).
    """
    # Check Docker daemon
    try:
        result = subprocess.run(
            ["docker", "info"], capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            print("[ERROR] Docker daemon not running or not accessible.")
            print(f"  docker info returned: {result.stderr[:200]}")
            sys.exit(1)
    except FileNotFoundError:
        print("[ERROR] docker command not found. Is Docker installed?")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print("[ERROR] docker info timed out. Is Docker daemon running?")
        sys.exit(1)

    # Check image
    result = subprocess.run(
        ["docker", "image", "inspect", DEFAULT_IMAGE],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode != 0:
        print(f"[ERROR] Docker image '{DEFAULT_IMAGE}' not found.")
        print(f"  Build it: docker build -f Dockerfile.agent "
              f"-t {DEFAULT_IMAGE} .")
        sys.exit(1)


def build_docker_volumes(record: Dict) -> Dict[str, Dict[str, str]]:
    """
    Build Docker volumes dict for a single task.

    Shared files (common.py, verify.py) are mounted read-only from
    Start_test/. Task-specific gen.py and data.json are mounted
    read-only from their respective paths.

    The prompt is mounted exactly ONCE, under its own name and as-is:
    Start_test/Prompt.md → /workspace/Prompt.md by default, or the
    --prompt file's immutable per-run copy → /workspace/<original-name>
    (e.g. Prompt2.md).  No CLAUDE.md twin is mounted — the prompt
    content is given to the model directly as the instruction (see
    build_docker_instruction), so the container carries exactly one
    prompt file.
    """
    volumes: Dict[str, Dict[str, str]] = {}
    _missing: List[str] = []

    # Shared files (the prompt is mounted below via the per-run source).
    for fname, mount_name in DOCKER_SHARED_MOUNTS.items():
        host_path = START_TEST / fname
        if host_path.exists():
            volumes[str(host_path.resolve())] = {
                "bind": f"{CONTAINER_WORKDIR}/{mount_name}",
                "mode": "ro",
            }
        else:
            _missing.append(f"Start_test/{fname}")

    # The prompt, as-is: default Prompt.md, or the --prompt file under
    # its original name.  Concurrent runs each mount their own immutable
    # copy (read-only) — containers never read another run's prompt, and
    # nothing is ever modified or deleted, so no restore is needed.
    # A missing prompt source must not pass silently: the instruction
    # (see build_docker_instruction) would degrade to a bare task banner.
    _prompt = prompt_file()
    if _prompt.exists():
        volumes[str(_prompt.resolve())] = {
            "bind": f"{CONTAINER_WORKDIR}/{prompt_name()}",
            "mode": "ro",
        }
    else:
        print(f"[WARN] prompt source missing: {_prompt} — the agent "
              f"instruction will be only the task banner (no task guide)")

    for module in ('judge_rules.py','judge_worker.py'):
        source=Path(__file__).with_name(module).resolve()
        volumes[str(source)]={'bind':f'{CONTAINER_WORKDIR}/{module}','mode':'ro'}

    # Task-specific gen.py
    gen_host = START_TEST / record["gen_file"]
    if gen_host.exists():
        volumes[str(gen_host.resolve())] = {
            "bind": f"{CONTAINER_WORKDIR}/gen.py",
            "mode": "ro",
        }
    else:
        _missing.append(f"gen.py ({record['gen_file']})")

    # Task-specific data.json
    data_host = START_TEST / record["data_file"]
    if data_host.exists():
        volumes[str(data_host.resolve())] = {
            "bind": f"{CONTAINER_WORKDIR}/data.json",
            "mode": "ro",
        }
    else:
        _missing.append(f"data.json ({record['data_file']})")

    if _missing:
        # Fail loudly: verify.py HARD-FAILS when data.json is missing or
        # carries no arc-gen data (it refuses to run a Phase-2-less
        # verification), so a missing mount turns every task into an
        # automatic FAIL — the run would be silently useless.
        print(
            "[WARN] docker mount source(s) missing — every task verify "
            f"will hard-fail (invalid results): {', '.join(_missing)}"
        )

    return volumes


def parse_memory_limit(size: str) -> float:
    """Parse a Docker memory size into GB (float).

    Accepts ``"2g"``, ``"1536m"``, ``"1.5g"``, ``"512k"``, or a bare
    number (GB).  Raises ``ValueError`` on anything else — callers turn
    that into a clear user error.
    """
    text = str(size).strip().lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([kmg]?)$", text)
    if not m:
        raise ValueError(
            f"invalid memory size {size!r} (expected e.g. '2g', '1536m', '1.5g')"
        )
    value, unit = float(m.group(1)), m.group(2)
    _scale = {"": 1.0, "k": 1 / (1024 * 1024), "m": 1 / 1024, "g": 1.0}
    return value * _scale[unit]


def cap_docker_parallel(parallel: int, memory_limit: str) -> int:
    """Cap docker-mode parallelism to what the sandbox VM can safely hold.

    Two resource dimensions, both ~70% utilization ceilings:

    * RAM: each experiment can run its agent plus a 2 GiB judge together.
      The agent reserves up to ``memory_limit`` of the VM's
      total memory.  Beyond ~70% of VM RAM in container limits, the
      kernel OOM killer starts SIGKILLing processes under load (exit 137
      → salvage → full task restart).
    * CPU (parallel audit): each container reserves
      ``--cpus 2.0``, plus 2 CPUs for its concurrent judge. Beyond ~70%
      of VM cores in container limits, the
      agent's CPU-starved verify.py runs can exceed the watchdog
      (VERIFY_TIMEOUT — default 180s, raised from 110) → exit(124)
      → VALID solutions misjudged as
      failed (wrong curve points, wasted re-runs).

    Returns the effective worker count (never 0); leaves ``parallel``
    untouched when the VM cannot be sized (fail-open, logged).
    """
    if parallel <= 1:
        return parallel
    try:
        limit_gb = parse_memory_limit(memory_limit)
        _info = subprocess.run(
            ["docker", "info", "--format", "{{.MemTotal}}"],
            capture_output=True, text=True, timeout=10,
        )
        if _info.returncode != 0 or not _info.stdout.strip():
            raise ValueError("docker info unavailable")
        vm_bytes = int(_info.stdout.strip())
        _cpus = subprocess.run(
            ["docker", "info", "--format", "{{.NCPU}}"],
            capture_output=True, text=True, timeout=10,
        )
        if _cpus.returncode != 0 or not _cpus.stdout.strip():
            raise ValueError("docker info unavailable")
        cpu_count = int(_cpus.stdout.strip())
    except Exception as exc:
        print(f"[WARN] docker resource guard skipped "
              f"(cannot size the VM): {exc}")
        return parallel
    vm_gb = vm_bytes / (1024 ** 3)
    safe = min(
        max(1, int(0.7 * vm_gb / (limit_gb + 2.0))),
        max(1, int(0.7 * cpu_count / 4.0)),  # agent + per-experiment judge
    )
    if safe < parallel:
        print(f"[INFO] docker resource guard: VM has {vm_gb:.1f}GiB RAM "
              f"and {cpu_count} CPUs; each experiment reserves agent {memory_limit}/2 CPUs "
              f"plus judge 2GiB/2 CPUs — parallelism capped {parallel} → "
              f"{safe} (prevents OOM restarts and verify-watchdog "
              f"timeouts under CPU contention). Raise the Docker VM "
              f"resources or adjust --docker-memory.")
    return min(parallel, safe)


# ═══════════════════════════════════════════════════════════════════════════
# Container egress firewall (bridge-only whitelist)
# ═══════════════════════════════════════════════════════════════════════════
#
# The agent container keeps network access (the bridge needs it), but
# looking up the solution online must be impossible: the harness applies
# an iptables whitelist BEFORE the agent launch (runner._run_task_async
# applies it explicitly with the bridge URL), allowing the host bridge
# destination plus DNS (the CLI's startup resolves api.anthropic.com —
# blocking DNS hangs the CLI before its first bridge request; DNS alone
# cannot fetch solution content) and dropping everything else (curl and
# every other web egress).  Pure helpers below are offline-testable.

def _url_host_port(url: str) -> Optional[tuple]:
    """(host, port) parsed from an http(s) URL.  None when unparsable or
    port-less — a port-less URL cannot be whitelisted precisely, so the
    caller skips the firewall (fail-open, logged) instead of blocking
    the agent."""
    _m = re.match(r"^https?://([^:/]+)(?::(\d+))?", url)
    if not _m or not _m.group(2):
        return None
    return _m.group(1), int(_m.group(2))


def _firewall_script(host: str, port: int) -> str:
    """One bash script applying the bridge-only egress whitelist.

    Resolves the hostname inside the container (``host.docker.internal``
    is in /etc/hosts via the enclave's extra_hosts → host-gateway, so
    no DNS round-trip is needed for the bridge itself), then:
      ACCEPT lo → ACCEPT established/related → ACCEPT <bridge-ip>:<port>
      → ACCEPT DNS (udp+tcp 53) → DROP everything else.

    DNS is whitelisted because the agent CLI's STARTUP resolves hosts
    like api.anthropic.com even with nonessential traffic disabled —
    dropping DNS made claude-code block forever before its first bridge
    request ("Request timed out", no traffic ever reached the bridge).

    Honest boundary: the DNS channel CAN technically carry content
    (DNS tunneling via TXT records — the agent is not limited to the
    candidate's stdlib-only import rule), so "no web lookup" rests on
    the threat model
    (non-adversarial candidates; cheating self-destructs under byte
    scoring, see README §8), NOT on DNS being content-free.  Rules are
    IPv4-only (iptables, not ip6tables).
    """
    return (
        "set -e; "
        f"ip=$(python -c \"import socket;print(socket.gethostbyname('{host}'))\") && "
        "iptables -A OUTPUT -o lo -j ACCEPT && "
        "iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT && "
        f"iptables -A OUTPUT -d \"$ip\" -p tcp --dport {port} -j ACCEPT && "
        "iptables -A OUTPUT -p udp --dport 53 -j ACCEPT && "
        "iptables -A OUTPUT -p tcp --dport 53 -j ACCEPT && "
        "iptables -A OUTPUT -j DROP"
    )


async def _apply_container_firewall(exec_fn, url: str, *, log=None) -> str:
    """Install the bridge-only egress whitelist in a running container.

    Returns the resulting state: ``'active'`` (iptables applied),
    ``'failed'`` (iptables errored — fail-open by contract: the agent
    must never be blocked by firewall plumbing), or ``'skipped'``
    (bridge URL unparseable / port-less — cannot whitelist precisely).
    Every non-active outcome is LOGGED, so a silently-lost second line
    of defense is visible in the task artifacts (``egress_firewall`` in
    the hook result / summary) instead of passing unnoticed.

    The whitelist keeps DNS (udp/tcp 53) reachable — the agent CLI's
    startup resolves api.anthropic.com etc. and blocks before its first
    bridge request when resolution hangs (see _firewall_script); all
    other outbound stays DROPPED (IPv4 — see the honest-boundary note
    in _firewall_script), so web solution-lookup remains impossible
    under the non-adversarial threat model.
    """
    _log = log or (lambda _m: None)
    _hp = _url_host_port(url)
    if not _hp:
        _log(f"egress firewall SKIPPED: bridge URL {url!r} has no port — "
             f"cannot whitelist precisely (fail-open)")
        return "skipped"
    try:
        _fw = await exec_fn(["bash", "-c", _firewall_script(*_hp)],
                            timeout=30)
        if getattr(_fw, "returncode", None) == 0:
            _log(f"egress firewall active: bridge-only ({_hp[0]}:{_hp[1]}) "
                 f"— all other outbound DROPPED")
            return "active"
        _log(f"egress firewall NOT applied: "
             f"{getattr(_fw, 'stderr', '')[:200]}")
        return "failed"
    except Exception as _fw_e:
        _log(f"egress firewall error: {_fw_e!r}")
        return "failed"


class ExecResult:
    """Result of a sandbox ``exec`` — keeps the ``ExecResult`` shape the
    post-run hook / salvage code reads."""

    __slots__ = ("returncode", "stdout", "stderr", "timed_out", "duration",
                 "container_gone", "exit_observation", "client_stalled", "exit_record")

    def __init__(self, returncode: int, stdout: str, stderr: str,
                 timed_out: bool = False, duration: float = 0.0,
                 container_gone: bool = False, exit_observation='docker_client', client_stalled=False, exit_record=None) -> None:
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.timed_out = timed_out
        self.duration = duration
        #: True when the liveness watchdog ABORTED this exec because the
        #: container had been removed / stopped underneath it.
        #: ``returncode`` is then the killed docker-client's code and the
        #: captured output is truncated — callers must not read it as an
        #: agent exit status.
        self.container_gone = container_gone
        self.exit_observation = exit_observation
        self.client_stalled = client_stalled
        self.exit_record = exit_record


_AGENT_WRAPPER = r'''# cgbench-command-exit
import json,os,pathlib,shutil,subprocess,sys,time
path=pathlib.Path(sys.argv[1]);started=time.monotonic()
def write(record):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record));os.replace(tmp,path)
out=path.with_suffix('.stdout').open('wb');err=path.with_suffix('.stderr').open('wb')
child=subprocess.Popen(sys.argv[2:],stdout=out,stderr=err)
try: tick=pathlib.Path('/proc/%s/stat'%child.pid).read_text().split(') ',1)[1].split()[19]
except OSError: tick=None
base={'child_pid':child.pid,'child_start_tick':tick,'started_monotonic':started}
write(dict(base,state='running'))
code=child.wait()
out.close();err.close()
write(dict(base,state='finished',returncode=code,elapsed=time.monotonic()-started))
with path.with_suffix('.stdout').open('rb') as stream:shutil.copyfileobj(stream,sys.stdout.buffer)
with path.with_suffix('.stderr').open('rb') as stream:shutil.copyfileobj(stream,sys.stderr.buffer)
sys.stdout.flush();sys.stderr.flush()
sys.exit(code if code>=0 else 128-code)
'''

_READ_AGENT_EXIT = r'''# cgbench-read-command-exit
import base64,hashlib,json,pathlib,sys
try:
    path=pathlib.Path(sys.argv[1]);value=json.loads(path.read_text())
    if value['state']=='running':
        try:
            stat=pathlib.Path('/proc/%s/stat'%value['child_pid']).read_text().split(') ',1)[1].split()
            value['child_still_running']=stat[0]!='Z' and stat[19]==value['child_start_tick']
        except OSError:value['child_still_running']=False
    if len(sys.argv)>2 and sys.argv[2]=='output':
        for name in ('stdout','stderr'):
            data=path.with_suffix('.'+name).read_bytes()
            value[name+'_base64']=base64.b64encode(data).decode()
            value[name+'_bytes']=len(data);value[name+'_sha256']=hashlib.sha256(data).hexdigest()
    print(json.dumps(value))
except (OSError,ValueError,KeyError):print('{}')
'''


class DockerEnv:
    """Self-contained Docker sandbox — one container per task.

    ``start()`` runs it detached (kept alive via ``sleep infinity``),
    ``exec()`` runs commands inside via ``docker exec`` with the
    ``bash -c`` rendering ``export <env>; cd <cwd> && <cmd>``,
    ``close()`` removes it.
    """

    def __init__(self, *, image: str, working_dir: str,
                 volumes: Dict[str, Dict[str, str]],
                 memory_limit: str = DEFAULT_DOCKER_MEMORY,
                 cpu_limit: float = 2.0, privileged: bool = False,
                 cap_add=(), security_opt=(),
                 timeout: float = 3600.0, pin_image=False) -> None:
        self._image = image
        self._pin_image = pin_image
        self._working_dir = working_dir
        self._volumes = dict(volumes or {})
        self._memory_limit = memory_limit
        self._cpu_limit = cpu_limit
        #: ``privileged`` is retained only for direct/legacy callers and
        #: tests; build_docker_environment never enables it.  Normal agent
        #: containers get NET_ADMIN/NET_RAW for the bridge firewall and
        #: no-new-privileges, which was measured to run iptables while
        #: keeping CAP_SYS_ADMIN absent (so :ro host binds cannot be
        #: remounted by the agent).
        self._privileged = privileged
        self._cap_add = tuple(cap_add or ())
        self._security_opt = tuple(security_opt or ())
        self._timeout = timeout
        self._container_name = f"cgbm-{uuid.uuid4().hex[:8]}"
        self._started = False
        self.name = "docker-cgbm"
        self._active_agent = None
        self.exec_observations = []
        #: Per-task exec pool: every docker exec runs
        #: here, decoupled from the process-global default executor —
        #: under --parallel the long agent CLI execs used to hold the
        #: default pool's threads (min(32, cpu+4)), so sampler/hook
        #: execs of every other task queued behind them (samples stalled,
        #: hooks delayed).  max_workers=3 covers the observed concurrent
        #: peak (agent CLI exec + sampler exec + hook exec); the threads
        #: are mostly I/O-waiting on subprocess.
        self._executor = ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="cgbm-exec")

    # ── Lifecycle ───────────────────────────────────────────────────
    async def start(self) -> None:
        if self._pin_image:
            import asyncio
            from .external_judge import image_facts
            self._image=(await asyncio.to_thread(image_facts))[0]
        cmd = ["docker", "run", "-d", "--name", self._container_name,
               "--memory", self._memory_limit,
               "--cpus", str(self._cpu_limit),
               "-w", self._working_dir,
               # The agent image's ENTRYPOINT is /bin/bash — without
               # clearing it, our `bash -c "sleep infinity"` command
               # becomes `bash bash -c ...` (bash executing an ELF as a
               # script → "cannot execute binary file").
               "--entrypoint", "",
               # Docker Desktop's host.docker.internal resolves to an
               # IPv6 address that cannot reach the IPv4-bound proxy —
               # pin it to the host gateway (IPv4) explicitly.
               "--add-host", "host.docker.internal:host-gateway"]
        if self._privileged:
            cmd.append("--privileged")
        else:
            for cap in self._cap_add:
                cmd.extend(["--cap-add", str(cap)])
        for opt in self._security_opt:
            cmd.extend(["--security-opt", str(opt)])
        for host_path, spec in self._volumes.items():
            bind = spec.get("bind", "")
            mode = spec.get("mode", "ro")
            cmd.extend(["-v", f"{host_path}:{bind}:{mode}"])
        cmd.extend([self._image, "bash", "-c", "sleep infinity"])
        proc = await _run_subprocess(cmd, timeout=60,
                                     executor=self._executor)
        identity=proc.stdout.strip()
        if proc.returncode != 0 or not re.fullmatch('[0-9a-f]{64}',identity):
            import asyncio
            from .candidate_store import bounded_command
            observed=None
            for attempt in range(3):
                try:
                    code,out,error=await asyncio.to_thread(bounded_command,
                        ['docker','inspect',self._container_name],timeout=5,limit=1024*1024)
                    if code==0:
                        value=json.loads(out)[0]
                        if value['State'].get('Running'):observed=value;break
                except Exception:pass
            if observed is None:
                # A timed-out client may have created a container; clean only
                # this unique owned name, without replaying docker run.
                try:await asyncio.to_thread(bounded_command,['docker','rm','-f',self._container_name],timeout=15,limit=65536)
                except Exception:pass
                raise RuntimeError(f'docker run failed: {proc.stderr.strip()[:300]}')
            identity=observed['Id']
            self.exec_observations.append({'kind':'container_start','exit_observation':'engine_confirmed_running',
                'client_returncode':proc.returncode,'client_timed_out':proc.timed_out,'container_id':identity})
        self._started = True
        self._container_id = identity
        return None

    async def freeze(self):
        """Engine-side activity barrier, independent of agent-owned utilities."""
        from .candidate_store import bounded_command
        import asyncio
        try:
            code,out,error=await asyncio.to_thread(bounded_command,
                ['docker','inspect',self._container_id],timeout=15,limit=1024*1024)
            if code:raise RuntimeError('container inspect failed')
            state=json.loads(out)[0]['State']
            if state.get('Running'):
                if state.get('Paused'):
                    code,out,error=await asyncio.to_thread(bounded_command,
                        ['docker','unpause',self._container_id],timeout=15,limit=65536)
                    if code:raise RuntimeError('container unpause before stop failed')
                code,out,error=await asyncio.to_thread(bounded_command,
                    ['docker','kill',self._container_id],timeout=15,limit=65536)
                if code:raise RuntimeError('container stop failed')
            return {'ok':True,'method':'docker_engine_stop','finished_at':time.time()}
        except Exception as exc:
            return {'ok':False,'method':'docker_engine_stop','error':str(exc)}

    async def close(self) -> None:
        if self._started:
            try:
                await _run_subprocess(
                    ["docker", "rm", "-f", self._container_name],
                    timeout=30, executor=self._executor)
            except Exception:
                pass
            self._started = False
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    # ── Command execution ───────────────────────────────────────────
    async def is_running(self) -> Optional[bool]:
        """Container liveness via ``docker inspect`` (host-side, cheap).

        Returns ``True``/``False`` when the state is known, ``None`` when
        the probe itself failed (daemon unreachable) — callers must NOT
        read ``None`` as "gone", or a Docker restart would abort every
        healthy task.
        """
        try:
            r = await _run_subprocess(
                ["docker", "inspect", "-f", "{{.State.Running}}",
                 self._container_name], timeout=20)
        except Exception:
            return None
        if r.returncode == 0:
            return (r.stdout or "").strip().lower() == "true"
        _err = ((r.stderr or "") + (r.stdout or "")).lower()
        if "no such" in _err or "not found" in _err:
            return False
        return None

    async def _watch_container(self, holder: Dict[str, Any],
                               poll: float) -> None:
        """Abort the in-flight exec once the container is gone.

        The ``docker exec`` client does not return when its container is
        deleted underneath it (observed: a Docker Desktop GUI
        bulk-delete left two clients parked and the whole run hung until
        the 8h exec timeout).  Polling ``docker inspect`` is host-side and
        cannot itself hang on a dead container; on a confirmed "gone" the
        client process is killed so ``exec`` returns and the runner can
        finish the task (hook → salvage → artifacts) instead of hanging.
        """
        import asyncio
        while True:
            await asyncio.sleep(poll)
            if await self.is_running() is False:
                holder["gone"] = True
                _p = holder.get("proc")
                if _p is not None:
                    try:
                        _p.kill()
                    except Exception:
                        pass
                log("warn", f"container {self._container_name} disappeared "
                            f"mid-exec — aborting the in-flight command")
                return
            if holder.get('exit_path'):
                observed = await self._read_agent_exit(holder['exit_path'])
                if observed.get('state') == 'finished':
                    holder['exit_record'] = observed
                    holder['client_stalled'] = True
                    proc = holder.get('proc')
                    if proc is not None:
                        try: proc.kill()
                        except OSError: pass
                    return

    async def _read_agent_exit(self, path, include_output=False):
        # Reading a benchmark-owned status/log file is idempotent. Retrying
        # this read never reruns an agent, tool command or model request.
        import asyncio
        for attempt in range(2):
            try:
                result = await _run_subprocess(['docker', 'exec', self._container_name,
                    'python', '-c', _READ_AGENT_EXIT, path, 'output' if include_output else 'status'],
                    timeout=5, executor=self._executor)
                if result.returncode != 0:
                    raise RuntimeError('status command failed (returncode=%s, timed_out=%s): %s' % (
                        result.returncode, getattr(result, 'timed_out', False),
                        (result.stderr or '')[-500:]))
                observed = json.loads(result.stdout)
                if not isinstance(observed, dict) or observed.get('state') not in ('running', 'finished'):
                    raise ValueError('missing or invalid command status')
                if observed['state'] == 'finished' and type(observed.get('returncode')) is not int:
                    raise ValueError('finished command status has no integer returncode')
                observed['observed_at'] = time.time()
                return observed
            except Exception as exc:
                self.exec_observations.append({'kind': 'command_status_read', 'status_path': path,
                    'include_output': include_output, 'attempt': attempt + 1,
                    'observed_at': time.time(), 'error': str(exc)[:600]})
                if attempt == 0:
                    await asyncio.sleep(.1)
        return {}

    def abort_agent(self):
        holder = self._active_agent
        if holder is not None:
            import asyncio
            holder.setdefault('abort_cleanup_done', asyncio.Event())
            holder['abort_requested'] = True
            proc = holder.get('proc')
            if proc is not None:
                try: proc.kill()
                except OSError: pass

    def complete_agent_abort(self):
        holder = self._active_agent
        if holder is not None and holder.get('abort_cleanup_done') is not None:
            holder['abort_cleanup_done'].set()

    async def exec(self, cmd: List[str], *, cwd: Optional[str] = None,
                   input: Optional[str] = None,
                   timeout: Optional[float] = None,
                   env: Optional[Dict[str, str]] = None,
                   liveness_poll: float = 0.0) -> ExecResult:
        """Run ``cmd`` inside the container (``bash -c`` rendering,
        ``export <env>; cd <cwd>; <cmd>`` — the parts are
        joined with ``;``, so a failed ``cd`` does not abort the
        command; cwd always exists, so this is only a doc-level
        distinction).

        ``liveness_poll > 0`` arms the container-liveness watchdog: every
        ``liveness_poll`` seconds the container is inspected, and a
        confirmed "gone" kills the exec client so the call returns
        promptly (``ExecResult.container_gone``).  Long-running agent
        execs should pass it; short utility execs need not.
        """
        import asyncio
        import shlex

        if not self._started:
            raise RuntimeError("DockerEnv not started")

        parts: List[str] = []
        for k, v in (env or {}).items():
            parts.append(f"export {k}={shlex.quote(str(v))}")
        if cwd:
            parts.append(f"cd {shlex.quote(cwd)}")
        if isinstance(cmd, str):
            cmd = ['bash', '-c', cmd]
        is_agent = bool(liveness_poll)
        exit_path = '/tmp/cg-command-exit-' + uuid.uuid4().hex + '.json'
        if exit_path and not isinstance(cmd, str):
            cmd = ['python', '-c', _AGENT_WRAPPER, exit_path, *cmd]
        parts.append(" ".join(shlex.quote(p) for p in cmd)
                     if not isinstance(cmd, str) else cmd)
        script = "; ".join(parts)
        _t0 = time.monotonic()
        # No ``-i`` when there is no stdin payload: an attached stdin can
        # make interactive CLIs (claude-code) wait for input forever.
        _exec_argv = ["docker", "exec"]
        if input is not None:
            _exec_argv.append("-i")
        _holder: Dict[str, Any] = {}
        if exit_path:
            _holder['exit_path'] = exit_path
            if is_agent:
                self._active_agent = _holder
        _watch = None
        _watch = asyncio.ensure_future(
            self._watch_container(_holder, float(liveness_poll) if is_agent else 1.))
        def started(process):
            _holder['proc'] = process
            if _holder.get('abort_requested'):
                try: process.kill()
                except OSError: pass
        try:
            proc = await _run_subprocess(
                _exec_argv + [self._container_name, "bash", "-c", script],
                input=input, timeout=timeout or self._timeout,
                executor=self._executor,
                on_start=started)
        finally:
            if _watch is not None:
                _watch.cancel()
                await asyncio.gather(_watch, return_exceptions=True)
        _dur = time.monotonic() - _t0
        observation = 'docker_client'
        stalled = bool(_holder.get('client_stalled'))
        record = None
        if exit_path and (proc.timed_out or stalled or _holder.get('abort_requested')):
            # Process cleanup deliberately kills other execs. Read the backup
            # only after it ends, so it cannot kill this diagnostic read too.
            if _holder.get('abort_cleanup_done') is not None:
                try:
                    await asyncio.wait_for(_holder['abort_cleanup_done'].wait(), 20)
                except asyncio.TimeoutError:
                    pass
            # Liveness/exit metadata is small and must not depend on transferring
            # potentially large CLI logs within the diagnostic timeout.
            record = _holder.get('exit_record') or await self._read_agent_exit(exit_path)
            deadline_confirmed = bool(is_agent and proc.timed_out and
                not _holder.get('abort_requested') and record.get('child_still_running'))
            deadline_cleanup = None
            if is_agent and proc.timed_out and not _holder.get('abort_requested') and record.get('state') != 'finished':
                # Stop the activity before transferring logs. Otherwise a slow
                # log read gives the timed-out agent extra time to edit files.
                # Preserve the pre-cleanup liveness proof for classification.
                deadline_cleanup = await quiesce_task_processes(self)
            if record.get('state'):
                output_record = await self._read_agent_exit(exit_path, include_output=True)
                if output_record:
                    record = output_record
                else:
                    record = dict(record, logs_unavailable=True)
            if deadline_cleanup is not None:
                record = dict(record, activity_deadline_confirmed=deadline_confirmed,
                              deadline_cleanup=deadline_cleanup)
            if record:
                import base64, hashlib
                for name in ('stdout', 'stderr'):
                    encoded = record.pop(name + '_base64', None)
                    if encoded is not None:
                        try:
                            data = base64.b64decode(encoded, validate=True)
                            if len(data) != record.get(name+'_bytes') or hashlib.sha256(data).hexdigest() != record.get(name+'_sha256'):
                                raise ValueError('command log integrity mismatch')
                            setattr(proc, name, data.decode('utf-8', 'replace'))
                            record[name+'_recovered'] = True
                        except (ValueError, TypeError):
                            record[name+'_recovered'] = False
            corrupt_logs = any(record.get(name+'_recovered') is False for name in ('stdout', 'stderr'))
            if corrupt_logs:
                proc.returncode = -1
                observation = 'transport_observation_unknown'
            elif record.get('state') == 'finished':
                proc.returncode = record['returncode']
                proc.timed_out = False
                observation = 'container_exit_record'
                stalled = not _holder.get('abort_requested', False)
            elif _holder.get('abort_requested'):
                observation = 'controlled_abort'
                if not record:
                    record = {'logs_unavailable': True}
            elif record.get('activity_deadline_confirmed') or record.get('child_still_running'):
                observation = 'agent_activity_deadline'
            else:
                observation = 'transport_observation_unknown'
        if is_agent:
            self._active_agent = None
        if observation != 'docker_client' or _holder.get('gone'):
            self.exec_observations.append({'kind': 'agent' if is_agent else 'benchmark_utility',
                'status_path': exit_path, 'observed_at': time.time(), 'returncode': proc.returncode,
                'timed_out': proc.timed_out, 'exit_observation': observation,
                'client_stalled': stalled, 'exit_record': record, 'duration_s': _dur})
        return ExecResult(proc.returncode, proc.stdout, proc.stderr,
            timed_out=proc.timed_out, duration=_dur, container_gone=bool(_holder.get('gone')),
            exit_observation=observation, client_stalled=stalled, exit_record=record)


def _timeout_text(value: Any) -> str:
    """Coerce a ``TimeoutExpired`` payload to ``str``.

    ``Popen.communicate`` raises ``TimeoutExpired`` carrying BYTES even
    under ``text=True`` on POSIX — only the ``_mswindows`` branch of
    ``subprocess.run`` re-communicates and re-assigns str.  Concatenating
    that bytes with a str raised ``TypeError: can't concat str to bytes``
    from INSIDE the timeout handler, so the ``timed_out=True`` result was
    never constructed: the exception escaped ``env.exec``, skipped BOTH
    the orphan-kill cleanup and the post-run hook, and the task returned
    ``_error_result`` over an empty artifact dir — no trace, no messages,
    no progress curve, container already destroyed (30 runs, all at the
    8h cap, all five artifacts lost; invisible on Windows, where the
    ``_mswindows`` branch hands back str).
    """
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return "" if value is None else str(value)


async def _run_subprocess(cmd: List[str], *, input: Optional[str] = None,
                          timeout: Optional[float] = None,
                          executor: Optional[ThreadPoolExecutor] = None,
                          on_start: Optional[Callable] = None):
    """subprocess with a timeout → ``timed_out`` flag instead of raising.

    The ``timed_out`` result MUST stay reachable on every platform: it is
    what lets the runner close the proxy, kill the orphaned in-container
    agent, and still harvest the workdir.  See :func:`_timeout_text` for
    the POSIX bytes trap that broke exactly that.

    On Windows/git-bash the MSYS path mangling rewrites container-side
    paths (``/bin/bash`` → a Windows path) in docker arguments — disable
    it via ``MSYS_NO_PATHCONV`` so container paths reach docker verbatim.

    ``executor`` is the per-task DockerEnv pool.  The old path ran every
    exec on the process-global default ``asyncio.to_thread`` pool — under
    --parallel each task's long agent CLI exec held one of those threads,
    so sampler/hook execs of other tasks queued behind them.  None →
    default pool (test-time default).

    The worker builds a ``Popen`` and calls ``on_start`` with it, so a
    caller can terminate the process from OUTSIDE (the container-liveness
    watchdog).  ``subprocess.run`` exposed no handle: when the container
    was deleted mid-exec the docker client never returned, the executor
    thread stayed parked, and the whole run hung until the 8h exec
    timeout — observed when a Docker Desktop GUI bulk-delete removed
    four containers at once.
    """
    import asyncio

    _proc_env = None
    if sys.platform == "win32":
        import os as _os
        _proc_env = dict(_os.environ)
        _proc_env["MSYS_NO_PATHCONV"] = "1"

    holder = {}
    cancelled = __import__('threading').Event()

    def _target():
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.PIPE if input is not None else None,
            text=True, encoding="utf-8", errors="replace", env=_proc_env)
        holder['proc'] = proc
        if cancelled.is_set():
            proc.kill()
        if on_start is not None:
            try:
                on_start(proc)
            except Exception:
                pass
        try:
            out, err = proc.communicate(input=input, timeout=timeout)
            return subprocess.CompletedProcess(cmd, proc.returncode,
                                               out, err)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            try:
                out, err = proc.communicate(timeout=10)
            except Exception:
                out, err = "", ""
            raise subprocess.TimeoutExpired(
                cmd, timeout, output=_timeout_text(out or exc.output),
                stderr=_timeout_text(err or exc.stderr))

    async def _run():
        if executor is not None:
            _loop = asyncio.get_running_loop()
            return await _loop.run_in_executor(executor, _target)
        return await asyncio.to_thread(_target)

    try:
        proc = await asyncio.wait_for(_run(), timeout=(timeout or 3600) + 30)
        proc.timed_out = False
        return proc
    except subprocess.TimeoutExpired as exc:
        return type("P", (), {
            "returncode": -1,
            "stdout": _timeout_text(exc.stdout),
            "stderr": _timeout_text(exc.stderr) + "\n[timed out]",
            "timed_out": True,
        })()
    except BaseException:
        cancelled.set()
        proc = holder.get('proc')
        if proc is not None:
            try: proc.kill()
            except OSError: pass
        raise


def build_docker_environment(
    volumes: Dict[str, Dict[str, str]], timeout: float,
    memory_limit: str = DEFAULT_DOCKER_MEMORY,
    firewall: bool = True,
) -> DockerEnv:
    """Create a :class:`DockerEnv` with the repo-fixed sandbox image.

    The image is built from ``Dockerfile.agent`` (repo-fixed; the
    ``--image`` knob was retired).

    ``memory_limit`` caps each container's memory (Docker ``--memory``,
    e.g. ``"2g"``).  Keep it modest: the agent CLI's real peak is well
    under 1 GB for these transcripts, and the sandbox VM's total memory
    (not the per-container cap) is what actually OOMs under parallelism.

    ``firewall`` (default True) grants only ``NET_ADMIN`` / ``NET_RAW``
    (plus default Docker caps and ``no-new-privileges``), not
    ``--privileged``: measured on Linux containers, iptables still works
    while the agent has no CAP_SYS_ADMIN and therefore cannot remount a
    ``:ro`` host bind.  ``--no-docker-firewall`` skips the caps too.

    Network is always enabled — the agent CLI must reach the host
    bridge, so it cannot simply be off (Docker is the only mode).
    """
    return DockerEnv(
        image=DEFAULT_IMAGE,
        working_dir=CONTAINER_WORKDIR,
        volumes=volumes,
        memory_limit=memory_limit,
        cpu_limit=2.0,
        privileged=False,
        cap_add=("NET_ADMIN", "NET_RAW") if firewall else (),
        security_opt=("no-new-privileges",),
        pin_image=True,
        timeout=timeout + 300,
    )


def build_instruction_hints(target_level: str = "hard",
                            target_chars: int = 0,
                            sample_interval: int = 0) -> str:
    """The target-level / progress-sampling hint block appended to the
    task instruction.  ``target_chars > 0`` announces the reference byte
    count for the chosen level; ``sample_interval > 0`` appends the
    sampling hint (``config._SAMPLING_HINT`` — replacement for the
    retired ``_BUDGET_HINT``: no budget scare, no cutoff warning).
    Empty when neither is set.
    """
    parts: list = []
    if target_chars > 0:
        parts.append(
            f"## 🎯 Target Length\n"
            f"The reference byte count for target level '{target_level}' "
            f"is **{target_chars} bytes** (utf-8 file size). "
            f"Your score is the byte count of `workdir/Final.py` — "
            f"aim for ≤ {target_chars} bytes while passing every example.\n"
        )
    if sample_interval > 0:
        parts.append(_SAMPLING_HINT.format(interval=sample_interval))
    return "\n".join(parts)


def build_docker_instruction(seq_num: int, target_level: str = "hard",
                             target_chars: int = 0,
                             sample_interval: int = 0) -> str:
    """Build the agent prompt inline for Docker mode.

    The instruction is THIS process's prompt source content — the shared
    Start_test/Prompt.md by default, or the --prompt file's per-run copy
    when given — i.e. the prompt source content, prefixed with the
    task banner and followed by the target/sampling hints.  The prompt
    must be GIVEN as the instruction, not merely mounted: the agent
    should not have to discover the file itself.

    Args:
        seq_num: The task's benchmark id (1–96; normalized so the id
            equals the seq number).
        target_level: "easy" (Q50), "medium" (Q25), or "hard" (Best).
        target_chars: Reference byte count for the target level.
        sample_interval: Output-token sampling interval (0 = no
            sampling hint).
    """
    _hints = build_instruction_hints(target_level, target_chars,
                                     sample_interval)
    _base = prompt_text().rstrip()

    return (
        f"# Code Golf Task #{seq_num}\n\n"
        f"{_base}\n"
        f"Use `{CANDIDATE_PYTHON}` for candidate execution and "
        f"`{CANDIDATE_PYTHON} verify.py <candidate>.py` for verification; "
        f"sampling and final scoring use this interpreter in the same pinned image.\n"
        f"{_hints}\n"
        f"Read the file `{prompt_name()}` in your workspace any time "
        f"to re-read the full task guide.\n"
    )


def _task_host_out(output_dir: Path, label: str, run_subdir: str = "") -> Path:
    """Canonical per-run host artifact directory.

    ``<output_dir>/<label>/run_<NN>/`` with a run subdir (--repeat > 1),
    ``<output_dir>/<label>`` otherwise — the SAME layout main.py's
    run_label / post_process_task use, so a --repeat>1 run keeps every
    artifact (hook outputs AND trace/messages) in ONE tree.  Single
    source of truth: the hook writer (docker_post_run_hook) and the
    runner's hook_result reader both go through here — the old
    run_<NN>/<label> order split the two, contradicting the documented
    <task>/run_<NN>/ layout.
    """
    return (output_dir / label / run_subdir) if run_subdir else (output_dir / label)


async def docker_post_run_hook(
    env,
    run_result: Any,
    sample,
    output_dir: Path,
    run_subdir: str = "",
) -> None:
    """Post-run hook for Docker mode — thin wrapper.

    MUST NOT RAISE: the runner destroys the container in its ``finally``
    right after this hook, so an escaping exception would destroy the
    agent's workdir unharvested (no tarball, no salvage, no evidence).
    Every unexpected failure inside the hook becomes a partial hook
    result (``hook_result.json``) instead.  The authoritative output is
    that file, not a return value (the runner reads only the file).
    """
    try:
        await _docker_post_run_hook_impl(
            env, run_result, sample, output_dir, run_subdir)
    except Exception as exc:
        try:
            task_id = sample.metadata.get("task_id", 0)
            seq_num = sample.metadata.get("seq_num", 0)
            label = task_label(seq_num, task_id)
            host_out = _task_host_out(output_dir, label, run_subdir)
            agent_rc, agent_crashed, agent_timed_out = _agent_crash_info(
                run_result)
            _fw = _agent_firewall_info(run_result)
            _hook_json({
                "passed": False, "code_bytes": 0,
                "error": f"post-run hook failed: {exc!r}",
                'evaluation_error': 'post-run hook failed', 'failure': exception_record(exc),
            }, agent_rc, agent_crashed, host_out,
                agent_timed_out=agent_timed_out, egress_firewall=_fw)
        except Exception:
            pass


async def _docker_post_run_hook_impl(env, run_result, sample, output_dir, run_subdir=""):
    """Freeze, extract through the engine, then score outside the agent."""
    from .candidate_store import capture,retained_candidates
    from .external_judge import ExternalJudge
    record=sample.metadata
    host_out=_task_host_out(output_dir,task_label(record.get('seq_num',0),record.get('task_id',0)),run_subdir)
    host_out.mkdir(parents=True,exist_ok=True)
    rc,crashed,timed_out=_agent_crash_info(run_result)
    metrics=getattr(run_result,'metrics',{}) or {}
    reason=metrics.get('end_reason') or ('task_timeout' if timed_out else 'agent_exit_nonzero' if crashed else 'agent_finished')
    allowed=reason in NORMAL_ENDS and metrics.get('scoring_allowed',True)
    fw=_agent_firewall_info(run_result)
    def finish(result):
        result.setdefault('authority','external_input_only_worker')
        return _hook_json(result,rc,crashed,host_out,agent_timed_out=timed_out,egress_firewall=fw)
    atomic_bytes(host_out/'agent_stdout.txt',str(getattr(run_result,'output','') or '').encode('utf8'))
    atomic_bytes(host_out/'agent_stderr.txt',str(metrics.get('agent_stderr','') or '').encode('utf8'))
    frozen=await env.freeze()
    if not frozen.get('ok'):
        return finish({'passed':False,'code_bytes':0,'salvaged':False,'solution_status':'not_evaluated',
            'evaluation_error':'trusted activity freeze failed','freeze':frozen,'scoring_skipped':True})
    try:
        snapshot=await capture(env,host_out,archive=True,timeout=60)
    except Exception as exc:
        return finish({'passed':False,'code_bytes':0,'salvaged':False,'solution_status':'not_evaluated',
            'evaluation_error':'trusted candidate extraction failed: '+str(exc),'scoring_skipped':True})
    files=snapshot['files'];final=next((f for f in files if f['file']=='Final.py'),None)
    source_root=Path(getattr(env,'candidate_store_dir',None) or host_out)
    def public_candidate(candidate):
        return {**{k:v for k,v in candidate.items() if k!='artifact'},'source_retention':'runtime_only'}
    # Keep candidate metadata, without paths to temporary source files.
    atomic_json(host_out/'candidate_manifest.json',
        {**snapshot,'files':[public_candidate(f) for f in files]})
    if final:atomic_bytes(host_out/'Final.py',(source_root/final['artifact']).read_bytes())
    if not allowed:
        return finish({'passed':False,'code_bytes':0,'salvaged':False,'solution_status':'not_evaluated',
            'end_reason':reason,'scoring_skipped':True,'final_artifact_saved':final is not None,
            'final_artifact_lossless':True if final else None})
    try:
        current_hashes={f['sha256'] for f in files}
        historical=[f for f in retained_candidates(source_root) if f['sha256'] not in current_hashes]
    except Exception as exc:
        return finish({'passed':False,'code_bytes':0,'salvaged':False,'solution_status':'not_evaluated',
            'evaluation_error':'retained candidate recovery failed: '+str(exc),'scoring_skipped':True})
    files=[*files,*historical]
    atomic_json(host_out/'selection_manifest.json',{'policy':'valid Final.py first, then size-ordered current and retained captures',
        'n_current':len(snapshot['files']),'n_historical':len(historical),'files':[public_candidate(f) for f in files]})
    judge=getattr(env,'external_judge',None) or ExternalJudge(record,host_out,source_folder=source_root)
    ordered=([final] if final else [])+sorted((f for f in files if f is not final),key=lambda f:(f['bytes'],f['file']))
    attempts=0
    for candidate in ordered:
        if candidate is not final:
            attempts+=1
        verification=await judge.verify(candidate)
        if verification.get('evaluation_error'):
            return finish({'passed':False,'code_bytes':0,'salvaged':False,'solution_status':'not_evaluated',
                'evaluation_error':verification['error'],'verification':verification})
        if verification['passed']:
            data=(source_root/candidate['artifact']).read_bytes()
            atomic_bytes(host_out/'Final.py',data)
            salvaged=candidate is not final
            if salvaged:atomic_bytes(host_out/'.salvaged',candidate['file'].encode('utf8'))
            atomic_bytes(host_out/'.done',datetime.now().isoformat().encode('ascii'))
            return finish({'passed':True,'code_bytes':len(data),'salvaged':salvaged,'solution_status':'valid',
                'best_file':candidate['file'],'final_artifact_lossless':True,'candidate_sha256':candidate['sha256'],
                'selected_artifact':'Final.py','selection_origin':candidate.get('origin','final_capture'),
                'selection_policy':'valid Final.py first, then smallest valid retained candidate',
                'verification':verification})
    return finish({'passed':False,'code_bytes':0,'salvaged':False,
        'solution_status':'invalid' if files else 'missing','final_artifact_lossless':True if final else None,
        'error':'No passing candidate' if files else 'No .py files found',
        'n_candidates':len(files),'salvage_verifies':attempts})
