"""Bounded Docker-engine extraction; never executes an agent-owned utility."""
import asyncio
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import threading
import time
import weakref

from .artifacts import atomic_bytes, atomic_json

MAX_ARCHIVE_BYTES = 96 * 1024 * 1024
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 4096
MAX_STORED_BYTES = 512 * 1024 * 1024
MAX_STORED_FILES = 10000
_STORE_LOCKS=weakref.WeakValueDictionary()
_STORE_GUARD=threading.Lock()


def bounded_command(cmd, *, timeout=60, input=None, limit=MAX_ARCHIVE_BYTES):
    """Binary transport with bounded stdout/stderr and owned-process cleanup."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    errors=[]; overflow=threading.Event(); expired=threading.Event()
    def kill():
        try: proc.kill()
        except OSError: pass
    def expire():expired.set();kill()
    def drain():
        while True:
            chunk=proc.stderr.read(65536)
            if not chunk:break
            if sum(map(len,errors))<16384:errors.append(chunk[:16384-sum(map(len,errors))])
    def feed():
        try:proc.stdin.write(input);proc.stdin.close()
        except (BrokenPipeError,OSError):pass
    reader=threading.Thread(target=drain,daemon=True);reader.start()
    writer=None
    if input is not None:
        writer=threading.Thread(target=feed,daemon=True);writer.start()
    timer=threading.Timer(timeout,expire);timer.daemon=True;timer.start()
    chunks=[];size=0
    try:
        while True:
            chunk=proc.stdout.read(65536)
            if not chunk:break
            size+=len(chunk)
            if size>limit:overflow.set();kill();break
            chunks.append(chunk)
        proc.wait();reader.join(5)
        if writer is not None:writer.join(5)
    finally:
        timer.cancel();kill();proc.wait()
        proc.stdout.close();proc.stderr.close()
        if proc.stdin is not None and not proc.stdin.closed:proc.stdin.close()
    if expired.is_set():raise TimeoutError('Docker command observation deadline exceeded')
    if overflow.is_set():raise ValueError('Docker command output limit exceeded')
    return proc.returncode,b''.join(chunks),b''.join(errors)


def parse_candidates(raw, folder):
    """Do not extract tar paths to disk. Only immutable hash names are written."""
    key=str(Path(folder).resolve())
    with _STORE_GUARD:
        lock=_STORE_LOCKS.setdefault(key,threading.Lock())
    with lock:return _parse_candidates(raw,folder)


def _parse_candidates(raw,folder):
    folder=Path(folder);files=[];skipped=[];seen=set();total=0
    existing=list((folder/'candidates').glob('*.py'))
    stored=sum(path.stat().st_size for path in existing);stored_files=len(existing)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as archive:
        for index,member in enumerate(archive):
            if index>=MAX_MEMBERS:raise ValueError('archive member limit exceeded')
            path=PurePosixPath(member.name)
            if path.is_absolute() or '..' in path.parts or '\\' in member.name:
                raise ValueError('unsafe archive path')
            if not path.parts or path.parts[0]!='workdir':raise ValueError('unexpected archive root')
            normalized=path.as_posix()
            if normalized in seen:raise ValueError('duplicate archive member')
            seen.add(normalized)
            if member.isdir():continue
            if not member.isfile():
                skipped.append({'file':member.name,'reason':'not_regular_file'});continue
            if member.size<0 or total+member.size>MAX_SOURCE_BYTES:raise ValueError('archive content size limit exceeded')
            total+=member.size
            if len(path.parts)!=2 or path.suffix!='.py' or path.name in ('verify.py','common.py','gen.py'):continue
            data=archive.extractfile(member).read(member.size+1)
            if len(data)!=member.size:raise ValueError('truncated archive member')
            digest=hashlib.sha256(data).hexdigest();relative='candidates/'+digest+'.py'
            target=folder/relative
            if target.exists():
                if target.read_bytes()!=data:raise ValueError('candidate hash collision or disk corruption')
                if os.name=='posix':
                    # Surface a mode failure: the worker runs as uid 65534
                    # and must be able to read this frozen source.  Hiding
                    # the error would turn an infrastructure failure into
                    # a false "invalid solution".
                    os.chmod(target,0o644)
            if not target.exists():
                if stored+len(data)>MAX_STORED_BYTES or stored_files>=MAX_STORED_FILES:
                    raise ValueError('retained candidate quota exceeded')
                atomic_bytes(target,data,mode=0o644);stored+=len(data);stored_files+=1
            files.append({'file':path.name,'bytes':len(data),'sha256':digest,'artifact':relative})
    return {'files':files,'skipped':skipped,'bytes_observed':total}


async def capture(env, folder, *, archive=False, timeout=15):
    started=time.time();folder=Path(folder)
    identity=getattr(env,'_container_id',None)
    if not identity:raise RuntimeError('trusted extraction requires a resolved container ID')
    code,raw,error=await asyncio.to_thread(bounded_command,
        ['docker','cp',identity+':/workspace/workdir','-'],timeout=timeout)
    if code:raise RuntimeError('Docker archive read failed: '+error.decode('utf8','replace')[-1000:])
    # Source files are needed by the isolated judge during the trial only.
    # Production runners supply a private temporary store outside the results.
    store=Path(getattr(env,'candidate_store_dir',None) or folder)
    result=await asyncio.to_thread(parse_candidates,raw,store)
    result.update(started_at=started,finished_at=time.time(),method='docker_engine_archive',
        archive_sha256=hashlib.sha256(raw).hexdigest(),container_id=identity,
        coverage='engine archive observation interval; not a token-exact atomic directory snapshot')
    if archive:atomic_bytes(folder/'workdir.tar.gz',gzip.compress(raw,mtime=0))
    return result


def retained_candidates(folder):
    """Recover immutable engine-captured versions even after agent deletion.

    The host store is not mounted into the agent. Recheck names and hashes;
    never trust a mutable workdir name as the identity of an old version.
    """
    folder=Path(folder);files=[]
    for path in sorted((folder/'candidates').glob('*.py')):
        digest=path.stem
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):continue
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('retained candidate hash mismatch: '+path.name)
        files.append({'file':'retained-'+digest[:12]+'.py','bytes':len(data),'sha256':digest,
            'artifact':path.relative_to(folder).as_posix(),'origin':'retained_capture'})
    return files
