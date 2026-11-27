"""Same-session recovery for CC's exhausted per-call output-limit retries.

The wrapper stays inside one agent exec and one proxy trial. It never changes
effort, task deadlines, token caps, the workdir, or the initial instruction.
"""
import json
import uuid

EVENT_PREFIX = '[cgbench-cc-resume] '

# Embedded in the agent command so existing pinned images need no new files.
WRAPPER_SOURCE = r'''
import json,pathlib,re,subprocess,sys,tempfile,threading
limit=int(sys.argv[1]);session=sys.argv[2];initial=sys.argv[3:]
prompt='Continue the same task from the saved state and existing workspace. Preserve the original task constraints. Finish the current step and proceed.'
def event(kind,**fields):
    print('\n[cgbench-cc-resume] '+json.dumps(dict(event=kind,session_id=session,**fields)),file=sys.stderr,flush=True)
    if kind=='resume_requested':
        print('[CC+GLM RESUME] '+str(fields['attempt'])+'/'+str(limit)+
              ': output limit exhausted; continuing the same session. Budget/deadline unchanged.',file=sys.stderr,flush=True)
    elif kind=='recovery_exhausted':
        print('[CC+GLM RESUME EXHAUSTED] '+str(limit)+'/'+str(limit)+
              ': no additional resumes remain.',file=sys.stderr,flush=True)
def pump(path,target,stopped):
    with open(path,'rb') as stream:
        while True:
            chunk=stream.read(65536)
            if chunk:target.write(chunk);target.flush()
            elif stopped.is_set():break
            else:stopped.wait(.05)
event('session_started',max_resumes=limit)
for attempt in range(limit+1):
    cmd=list(initial)
    if attempt:
        boundary=cmd.index('--')
        cmd=cmd[:boundary]+['--',prompt]
        slot=cmd.index('--session-id')
        cmd[slot:slot+2]=['--resume',session]
    with tempfile.TemporaryDirectory(prefix='cg-cc-attempt-',ignore_cleanup_errors=True) as tmp:
        out_path=pathlib.Path(tmp)/'stdout';err_path=pathlib.Path(tmp)/'stderr'
        stopped=threading.Event();threads=[]
        try:
            with out_path.open('wb') as out,err_path.open('wb') as err:
                process=subprocess.Popen(cmd,stdout=out,stderr=err)
                for path,target in ((out_path,sys.stdout.buffer),(err_path,sys.stderr.buffer)):
                    thread=threading.Thread(target=pump,args=(path,target,stopped),daemon=True)
                    thread.start();threads.append(thread)
                try:code=process.wait()
                finally:
                    stopped.set()
                    for thread in threads:thread.join()
        except OSError as exc:
            event('launch_failed',attempt=attempt,error=type(exc).__name__,executable=cmd[0])
            raise
        with out_path.open('rb') as stream:
            stream.seek(0,2);stream.seek(max(0,stream.tell()-8192))
            text=stream.read().decode('utf-8','replace')
        truncated=bool(code==1 and re.search(
            r"(?m)^API Error: Claude's response exceeded the [0-9]+ output token maximum\. To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable\.[\r\n]*\Z",text))
    event('attempt_finished',attempt=attempt,returncode=code,output_limit=truncated)
    if not truncated or attempt==limit:
        if truncated:event('recovery_exhausted',attempt=attempt)
        sys.exit(code if code>=0 else 128-code)
    event('resume_requested',attempt=attempt+1,reason='per_call_output_limit')
'''


def wrap_claude_command(cmd, max_resumes, *, session_id=None):
    """Enable trial-local persistence; return a single long-running command."""
    if max_resumes <= 0:
        return list(cmd)
    child=list(cmd)
    if any(arg in child for arg in ('--session-id','--resume','--continue')):
        raise ValueError('CC truncation recovery owns the trial session')
    child.remove('--no-session-persistence')
    boundary=child.index('--')
    session_id=session_id or str(uuid.uuid4())
    child[boundary:boundary]=['--session-id',session_id]
    return ['python','-c',WRAPPER_SOURCE,str(max_resumes),session_id,*child]


def recovery_events(stderr):
    result=[]
    for line in stderr.splitlines():
        if not line.startswith(EVENT_PREFIX):continue
        try:
            value=json.loads(line[len(EVENT_PREFIX):])
            if isinstance(value,dict):result.append(value)
        except ValueError:pass
    return result


def summarize_recovery_events(events):
    """Summarize observed wrapper events, without confusing resume with pass."""
    if not events:
        return {}
    sessions=[e for e in events if e.get('event')=='session_started']
    requested=[e for e in events if e.get('event')=='resume_requested']
    finished=[e for e in events if e.get('event')=='attempt_finished']
    exhausted=any(e.get('event')=='recovery_exhausted' for e in events)
    count=len(requested)
    if exhausted:
        outcome='exhausted'
    elif any(e.get('event')=='launch_failed' for e in events):
        outcome='launch_failed'
    elif count and (not finished or finished[-1].get('attempt',-1)<requested[-1].get('attempt',0)):
        outcome='interrupted_during_resume'
    elif count:
        outcome='completed_after_resume' if finished[-1].get('returncode')==0 else 'cli_failed_after_resume'
    else:
        outcome='not_used'
    return {'adapter':'cc_same_session_output_limit','events':events,'resumes':count,
        'max_resumes':sessions[-1].get('max_resumes') if sessions else None,
        'exhausted':exhausted,'outcome':outcome}


def recovery_summary(stderr):
    return summarize_recovery_events(recovery_events(stderr))
