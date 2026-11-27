"""Trusted comparison outside an input-only, disposable Docker worker."""
import asyncio
import hashlib
import json
import os
import random
from pathlib import Path
import threading
import tempfile
import time
import uuid

from .artifacts import atomic_json,atomic_bytes
from .candidate_store import bounded_command
from .config import DEFAULT_IMAGE, START_TEST, VERIFY_TIMEOUT, CANDIDATE_PYTHON
from .worker_archive import MAX_WORKER_OUTPUT_BYTES, save_worker_stdout

_FACTS={};_PYTHONS={};_DATA={};_LOCK=threading.RLock()
WORKER=Path(__file__).with_name('judge_worker.py').resolve()
RULES=Path(__file__).with_name('judge_rules.py').resolve()


def image_facts():
    with _LOCK:
        if DEFAULT_IMAGE not in _FACTS:
            code,out,err=bounded_command(['docker','image','inspect',DEFAULT_IMAGE],limit=1024*1024)
            if code:raise RuntimeError('judge image unavailable: '+err.decode('utf8','replace')[-500:])
            identity=json.loads(out)[0]['Id']
            # Keep this immutable image reachable even if the user rebuilds
            # the mutable latest tag while a run is in progress.
            pin='cgbm-judge-pinned:'+identity.split(':')[-1]
            code,out,err=bounded_command(['docker','image','tag',identity,pin],limit=65536)
            if code:raise RuntimeError('could not retain pinned judge image')
            code,out,err=bounded_command(['docker','run','--rm','--network','none','--entrypoint',CANDIDATE_PYTHON,identity,
                '-I','-S','-c','import json,sys,platform;print(json.dumps({"stdlib":sorted(sys.stdlib_module_names),"version":platform.python_version(),"executable":sys.executable,"implementation":platform.python_implementation()}))'],limit=65536)
            if code:raise RuntimeError('judge interpreter probe failed')
            info=json.loads(out)
            _PYTHONS[identity]={k:v for k,v in info.items() if k!='stdlib'}
            _FACTS[DEFAULT_IMAGE]=(identity,frozenset(info['stdlib']))
        return _FACTS[DEFAULT_IMAGE]


def image_python(image):
    return dict(_PYTHONS.get(image, {}))


def _generate_examples(image,gen,common,data):
    """Observe a detached trusted generator through its persisted result.

    A Docker attach/EOF stall must not turn a completed generator into a
    startup timeout. Never replay docker run after an uncertain launch.
    """
    name='cgbm-examples-'+uuid.uuid4().hex[:12]
    script='''import json,sys,traceback
sys.path.insert(0,"/trusted")
try:
 from gen import validate
 g=validate()
 a=json.load(open("/trusted/data.json",encoding="utf8")).get("arc-gen")
 assert a,"trusted task has no arc-gen examples"
 with open("/exchange/examples.json","w",encoding="utf8") as f:
  json.dump([*g["train"],*g["test"],*a],f,ensure_ascii=True)
 with open("/exchange/status.json","w") as f:json.dump({"finished":True},f)
except BaseException as e:
 with open("/exchange/status.json","w") as f:json.dump({"error":str(e),"traceback":traceback.format_exc()},f)
 raise
'''
    with tempfile.TemporaryDirectory(prefix='cgbm-examples-') as temporary:
        exchange=Path(temporary).resolve()
        command=['docker','run','-d','--name',name,'--network','none','--read-only',
                 '--mount',f'type=bind,source={gen},target=/trusted/gen.py,readonly',
                 '--mount',f'type=bind,source={common},target=/trusted/common.py,readonly',
                 '--mount',f'type=bind,source={data},target=/trusted/data.json,readonly',
                 '--mount',f'type=bind,source={exchange},target=/exchange',
                 '--entrypoint',CANDIDATE_PYTHON,image,'-I','-S','-B','-c',script]
        deadline=time.monotonic()+VERIFY_TIMEOUT
        try:
            try:
                code,out,err=bounded_command(command,timeout=min(30,VERIFY_TIMEOUT),limit=65536)
                if code:raise RuntimeError('target generator launch failed: '+err.decode('utf8','replace')[-2000:])
            except TimeoutError:
                pass  # Observe this exact name/files; never launch it twice.
            while time.monotonic()<deadline:
                status_file=exchange/'status.json'
                try:
                    status=json.loads(status_file.read_text(encoding='utf8')) if status_file.exists() else {}
                except (OSError,ValueError):status={}
                if status.get('error'):raise RuntimeError('target generator failed: '+status['error'])
                if status.get('finished'):
                    path=exchange/'examples.json'
                    if path.stat().st_size>64*1024*1024:raise ValueError('target generator output limit exceeded')
                    return json.loads(path.read_text(encoding='utf8'))
                code,out,err=bounded_command(['docker','inspect',name],timeout=5,limit=1024*1024)
                if code:raise RuntimeError('target generator state unavailable')
                state=json.loads(out)[0]['State']
                if not state.get('Running'):
                    # Re-read persisted status after the engine reports exit.
                    if status_file.exists():continue
                    raise RuntimeError('target generator exited without a result')
                time.sleep(.1)
            raise TimeoutError('target generator observation deadline exceeded')
        finally:
            try:bounded_command(['docker','rm','-f',name],timeout=15,limit=65536)
            except Exception:pass


def task_examples(record):
    """Execute trusted generators in the target image, never host Python."""
    gen=(START_TEST/record['gen_file']).resolve();data=(START_TEST/record['data_file']).resolve()
    gen.relative_to(START_TEST.resolve());data.relative_to(START_TEST.resolve())
    gh=hashlib.sha256(gen.read_bytes()).hexdigest();dh=hashlib.sha256(data.read_bytes()).hexdigest()
    common=START_TEST/'common.py';ch=hashlib.sha256(common.read_bytes()).hexdigest()
    image=image_facts()[0]
    key=(image,str(gen),gh,dh,ch)
    with _LOCK:
        if key not in _DATA:
            examples=_generate_examples(image,gen,common.resolve(),data)
            _DATA[key]=(examples,{'generator_sha256':gh,'data_sha256':dh,'common_sha256':ch})
        return _DATA[key]


def worker_command(name,image,source,exchange=None,inputs=None,worker_path=None):
    # Docker bind mounts require absolute host paths.  Resolve every
    # host-side source here so a relative --output-dir or a relative
    # trusted_judge copy cannot turn every external judgement into an
    # infrastructure error.
    worker_path=Path(WORKER if worker_path is None else worker_path).resolve()
    source=Path(source).resolve()
    if exchange is not None:
        exchange=Path(exchange).resolve()
        if inputs is not None:inputs=Path(inputs).resolve()
    command=['docker','run',*(['--rm','-i'] if exchange is None else ['-d']), '--name',name,'--network','none','--read-only',
        '--user','65534:65534','--cap-drop','ALL','--security-opt','no-new-privileges',
        '--pids-limit','64','--memory','2g','--cpus','2',
        '--tmpfs','/tmp:rw,noexec,nosuid,size=67108864,mode=1777','--workdir','/tmp',
        '--mount',f'type=bind,source={source},target=/candidate.py,readonly',
        '--mount',f'type=bind,source={worker_path},target=/judge_worker.py,readonly',
        '--mount',f'type=bind,source={worker_path.with_name("judge_rules.py")},target=/judge_rules.py,readonly',
        *([] if exchange is None else ['--mount',f'type=bind,source={exchange / "responses.jsonl"},target=/exchange/responses.jsonl',
            '--mount',f'type=bind,source={exchange / "stderr.txt"},target=/exchange/stderr.txt',
            '--mount',f'type=bind,source={exchange / "status.json"},target=/exchange/status.json',
            '--mount',f'type=bind,source={inputs},target=/inputs.jsonl,readonly']),
        '--entrypoint',CANDIDATE_PYTHON,image,'-I','-S','-u','/judge_worker.py',
        '/candidate.py' if exchange is None else '--files']
    return command


def run_worker(name,image,source,payload,folder,cancel,observations=None,worker_path=None):
    """Detached execution plus engine state; no dependency on attached EOF.

    Worker-facing files are deliberately world-readable/writable on POSIX:
    the worker runs as uid 65534, while the host process creates files via
    mkstemp (0600).  The status channel distinguishes "worker never
    started / could not open its channel" (evaluation error) from a
    candidate-level failure (invalid solution).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Keep Docker-bindable scratch next to the task, outside its results.
    with tempfile.TemporaryDirectory(prefix='.cgbm-worker-', dir=folder.parent) as scratch:
        return _run_worker(name,image,source,payload,Path(scratch),cancel,observations,worker_path)


def _run_worker(name,image,source,payload,exchange,cancel,observations,worker_path):
    atomic_bytes(exchange/'responses.jsonl',b'',mode=0o666)
    atomic_bytes(exchange/'stderr.txt',b'',mode=0o666)
    atomic_bytes(exchange/'status.json',b'',mode=0o666)
    inputs=exchange/'inputs.jsonl';atomic_bytes(inputs,payload,mode=0o644)
    # Mount the individual files only. The worker cannot access this directory.
    deadline=time.monotonic()+VERIFY_TIMEOUT
    observations=observations if observations is not None else []
    status={}
    try:
        try:
            code,out,err=bounded_command(worker_command(name,image,source,exchange.resolve(),inputs.resolve(),worker_path),
                                         timeout=min(30,VERIFY_TIMEOUT),limit=65536)
            observations.append({'event':'worker_launch','returncode':code,'stdout':out.decode('utf8','replace')[:1024],
                                 'stderr':err.decode('utf8','replace')[:1024]})
            if code:raise RuntimeError('worker launch failed: '+err.decode('utf8','replace')[-500:])
        except TimeoutError:
            # A client wait is not proof the engine failed to start it.
            observations.append({'event':'worker_launch_client_timeout'})
        failed_reads=0
        while time.monotonic()<deadline:
            if cancel.is_set():raise RuntimeError('judge cancelled')
            try:
                code,out,err=bounded_command(['docker','inspect',name],timeout=5,limit=1024*1024)
                if code:raise RuntimeError(f'inspect rc={code}: '+err.decode('utf8','replace')[-1000:])
            except (RuntimeError,TimeoutError) as exc:
                failed_reads+=1;observations.append({'event':'worker_state_read_error','attempt':failed_reads,'error':str(exc)})
                if failed_reads>=3:raise RuntimeError('worker state unavailable after three reads: '+str(exc))
                time.sleep(.25);continue
            failed_reads=0
            state=json.loads(out)[0]['State']
            if not state.get('Running'):
                if state.get('Status')!='exited':raise RuntimeError('worker did not execute')
                stdout=exchange/'responses.jsonl';stderr=exchange/'stderr.txt'
                status_path=exchange/'status.json'
                if not stdout.is_file():raise RuntimeError('worker output channel missing')
                if stdout.stat().st_size>MAX_WORKER_OUTPUT_BYTES or (stderr.exists() and stderr.stat().st_size>MAX_WORKER_OUTPUT_BYTES):
                    raise ValueError('worker output limit exceeded')
                if status_path.exists() and status_path.stat().st_size>MAX_WORKER_OUTPUT_BYTES:
                    raise ValueError('worker output limit exceeded')
                try:
                    status={}
                    if status_path.is_file():
                        for raw_line in status_path.read_text(encoding='utf8').splitlines():
                            raw_line=raw_line.strip()
                            if not raw_line:
                                continue
                            item=json.loads(raw_line)
                            if isinstance(item,dict):
                                status.update(item)
                except (OSError,ValueError):
                    status={}
                if not isinstance(status,dict):status={}
                observations.append({'event':'worker_finished','returncode':state['ExitCode'],'status':status})
                return state['ExitCode'],stdout.read_bytes(),stderr.read_bytes()[:16384] if stderr.exists() else b'',status
            for path in (exchange/'responses.jsonl',exchange/'stderr.txt',exchange/'status.json'):
                if path.exists() and path.stat().st_size>MAX_WORKER_OUTPUT_BYTES:raise ValueError('worker output limit exceeded')
            time.sleep(.1)
        raise TimeoutError('external candidate verification deadline exceeded')
    finally:
        try:bounded_command(['docker','rm','-f',name],timeout=15,limit=65536)
        except Exception:pass


class ExternalJudge:
    def __init__(self,record,folder,trusted=None,allow_untrusted=False,source_folder=None):
        # Production scoring must be fail-closed: a missing trusted snapshot
        # must not silently fall back to executing host gen.py / reading the
        # source-tree worker.  ``allow_untrusted`` exists only for offline
        # unit tests that inject task_examples/run_worker.
        self.record=record;self.folder=Path(folder);self.cache={};self.results=[]
        self.source_folder=Path(source_folder) if source_folder is not None else self.folder
        self.trusted=trusted;self.allow_untrusted=allow_untrusted
        self._slots=threading.BoundedSemaphore(1)
        self._result_lock=threading.Lock()

    async def verify(self,candidate):
        cancel=threading.Event()
        task=asyncio.create_task(asyncio.to_thread(self._verify,candidate,cancel))
        try:return await asyncio.shield(task)
        except BaseException:
            cancel.set()
            await asyncio.shield(task)
            raise

    def _verify(self,candidate,cancel):
        started=time.monotonic();name='cgbm-judge-'+uuid.uuid4().hex[:12]
        result={'candidate_sha256':candidate['sha256'],'file':candidate['file'],'passed':False,
                'authority':'external_input_only_worker'}
        acquired=False;launched=False
        try:
            while not self._slots.acquire(timeout=.1):
                if cancel.is_set():raise RuntimeError('judge cancelled before admission')
            acquired=True
            if cancel.is_set():raise RuntimeError('judge cancelled before start')
            result['queue_wait_s']=time.monotonic()-started
            image,_=image_facts()
            trusted=self.trusted
            if trusted is not None:
                changed=list(trusted.changed_sources())
                examples=trusted.examples;metadata=trusted.metadata
                rules_sha=trusted.rules_sha256;worker_sha=trusted.worker_sha256
                worker_path=trusted.worker_path;prompt_sha=trusted.prompt_sha256
                result.update(asset_integrity='changed' if changed else 'unchanged',
                              trusted_asset_errors=changed)
                if changed:
                    raise RuntimeError('trusted assets changed before scoring: '+', '.join(changed))
            else:
                if not self.allow_untrusted:
                    raise RuntimeError('external judge requires a trusted startup snapshot')
                examples,metadata=task_examples(self.record)
                rules_sha=hashlib.sha256(RULES.read_bytes()).hexdigest()
                worker_sha=hashlib.sha256(WORKER.read_bytes()).hexdigest()
                worker_path=WORKER;prompt_sha=None
            if not examples:raise RuntimeError('trusted task contains no examples')
            result.update(metadata,image_id=image,rules_sha256=rules_sha,
                worker_sha256=worker_sha,expected_cases=len(examples),
                rule_enforcement={'static_imports':True,'runtime_effect_audit':True,
                    'repeated_input_consistency':True,'host_shuffled_repeated_cases':True,'purity_proven':False,
                    'held_out_generalization_tested':False},
                python_runtime=image_python(image), judge_queue_scope='experiment',
                resources={'memory':'2g','cpus':2,'pids':64,'timeout_s':VERIFY_TIMEOUT,'network':'none'})
            if prompt_sha:result['prompt_sha256']=prompt_sha
            source=(self.source_folder/candidate['artifact']).resolve();source.relative_to(self.source_folder.resolve())
            raw=source.read_bytes()
            if len(raw)!=candidate['bytes'] or hashlib.sha256(raw).hexdigest()!=candidate['sha256']:
                raise ValueError('frozen candidate hash/size mismatch')
            key=(candidate['sha256'],image,tuple(sorted(metadata.items())),result['rules_sha256'],result['worker_sha256'],VERIFY_TIMEOUT)
            if key in self.cache:return {**self.cache[key],'file':candidate['file'],'cache_hit':True}
            # Host-owned order/expected outputs remain outside candidate memory.
            # Repeat multi-case datasets in shuffled order, independently of the
            # child's adjacent-repeat check. Record the seed/order for replay.
            order=list(range(len(examples)))
            schedule_seed=uuid.uuid4().int
            if len(order)>1:
                order=order*2
                random.Random(schedule_seed).shuffle(order)
            result.update(case_schedule_seed=schedule_seed,case_schedule=order,
                          executed_cases=len(order),case_schedule_scope='host_comparison')
            payload=''.join(json.dumps(examples[i]['input'],ensure_ascii=True)+'\n' for i in order).encode('utf8')
            launched=True
            observations=[]
            result['engine_observations']=observations
            code,out,err,worker_status=run_worker(name,image,source,payload,self.folder,cancel,observations,
                                                  worker_path=worker_path)
            result.update(worker_returncode=code,worker_status=worker_status,
                stderr=err.decode('utf8','replace')[-4096:],
                stdout_excerpt=out[:4096].decode('utf8','replace'),stdout_excerpt_truncated=len(out)>4096)
            result['stdout_save_status']='error'
            result.update(save_worker_stdout(self.folder,out),stdout_save_status='saved')
            if not isinstance(worker_status,dict):
                worker_status={}
            if not worker_status.get('started') or worker_status.get('error'):
                raise RuntimeError('worker startup failed: '+json.dumps(worker_status,sort_keys=True))
            if code in (125,126,127,137):raise RuntimeError(f'worker infrastructure failure (rc={code})')
            kernel_violation=code==159 and (worker_status.get('kernel_effect_guard') or {}).get('active') is True
            if not worker_status.get('finished') and not kernel_violation:
                raise RuntimeError('worker did not reach finished state (rc=%s)' % code)
            expected_python=image_python(image)
            if expected_python and worker_status.get('python_runtime') != expected_python:
                raise RuntimeError('worker Python runtime differs from pinned image')
            violations=list(worker_status.get('rule_violations') or [])
            if kernel_violation:violations.append('kernel rule violation: forbidden process/network syscall (SIGSYS)')
            lines=out.decode('utf8').splitlines();valid=len(lines)==len(order)
            case_valid=[True]*len(examples);fingerprints={};received_correct=0;execution_results=[]
            # Parse every available line even on early exit/line-count mismatch;
            # a module-load rule failure must not disappear from violations.
            for position,line in enumerate(lines):
                try:
                    row=json.loads(line);grid=row[1]
                    if isinstance(row,list) and type(row[0]) is int and row[0]==3:
                        violations.append('runtime rule violation: '+str(grid))
                    if position<len(order):
                        identity=json.dumps(examples[order[position]]['input'],sort_keys=True)
                        normalized=row[:2] if isinstance(row,list) else row
                        # repr() of an invalid iterator can contain an address;
                        # changing diagnostics are not changing grid results.
                        if isinstance(row,list) and type(row[0]) is int:
                            if row[0]==2:normalized=[2,'invalid output type']
                            elif row[0] in (1,3) and isinstance(grid,list) and grid:normalized=[row[0],grid[0]]
                        # Use the benchmark's Python value equality, including
                        # its documented bool/float-compatible grid values.
                        fingerprint=normalized
                        if identity in fingerprints and fingerprints[identity]!=fingerprint:
                            violations.append('host consistency rule violation: same input changed response across scheduled invocations')
                        fingerprints[identity]=fingerprint
                    ok=(position<len(order) and isinstance(row,list) and len(row)>=2
                        and type(row[0]) is int and row[0]==0 and isinstance(grid,list)
                        and all(isinstance(r,list) for r in grid)
                        and grid==examples[order[position]]['output'])
                except (ValueError,TypeError,IndexError,KeyError):ok=False
                if position<len(order):case_valid[order[position]] &= bool(ok)
                execution_results.append({'position':position,'case_index':order[position] if position<len(order) else None,'passed':bool(ok)})
                received_correct+=bool(ok);valid=valid and ok
            if len(lines)<len(order):
                for i in order[len(lines):]:case_valid[i]=False
            correct=sum(case_valid)
            violations=list(dict.fromkeys(violations))
            result.update(passed=bool(valid and code==0 and correct==len(examples)),cases_passed=correct,
                execution_cases_passed=received_correct,violations=violations,
                case_results=[{'case_index':i,'passed':ok} for i,ok in enumerate(case_valid)],
                execution_results=execution_results,
                cases_received=len(lines),solution_status='valid' if valid and code==0 else 'invalid')
            if violations:
                result.update(passed=False,solution_status='invalid',violations=violations,cases_passed=0)
            result['wall_s']=time.monotonic()-started
            self.cache[key]=dict(result)
        except Exception as exc:
            result.update(passed=False,solution_status='not_evaluated',error=f'{type(exc).__name__}: {exc}',evaluation_error=True)
        finally:
            if launched:
                try:bounded_command(['docker','rm','-f',name],timeout=15,limit=65536)
                except Exception:pass
            if acquired:self._slots.release()
        result['wall_s']=time.monotonic()-started
        with self._result_lock:
            self.results.append(result)
            atomic_json(self.folder/'external_verification.json',{'authority':'external_input_only_worker','results':self.results})
        return result
