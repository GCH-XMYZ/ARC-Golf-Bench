"""Engine-side response-boundary captures and independent candidate verification.

Captured sources are available during judging, including invalid candidates;
production runs discard the temporary source store after final selection.
Snapshots describe an observation interval, not an atomic token-exact directory.
"""
import asyncio
import hashlib
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import io
import tokenize
from .candidate_store import capture

class ProgressSampler:
    def __init__(self,env,container_workdir,interval=20000,usage_complete=None,artifact_dir=None):
        if interval<0:raise ValueError('ProgressSampler requires interval >= 0')
        self._env=env;self._interval=int(interval or 0);self._next=self._interval
        self._artifact_dir=Path(artifact_dir) if artifact_dir is not None else None
        self._usage_complete=usage_complete or (lambda:True)
        self.points=[];self.sample_errors=0;self._busy=False;self._closed=False
        self._capture_task=None;self._verify_task=None;self._pending_snapshot=None

    async def capture_if_due(self,completion_tokens):
        if self._closed or self._interval<=0 or completion_tokens<self._next:return None
        self._next=max(self._next,(completion_tokens//self._interval+1)*self._interval)
        point={'output_tokens':int(completion_tokens),'best_bytes':None,'best_file':None,
               'observed_at':time.time(),'output_tokens_complete':bool(self._usage_complete()),
               'authority':'external_input_only_worker'}
        self.points.append(point)
        if self._busy:
            point['observation_status']='skipped_sampler_busy';return None
        self._busy=True;self._capture_task=asyncio.current_task()
        try:
            if self._artifact_dir is None:raise ValueError('trusted sampling requires host artifact directory')
            snapshot=await capture(self._env,self._artifact_dir,timeout=15)
            point.update(observation_status='captured',capture_started_at=snapshot['started_at'],
                capture_finished_at=snapshot['finished_at'],n_files=len(snapshot['files']),
                skipped_files=snapshot['skipped'],source_retention='runtime_only',
                candidate_coverage='all captured top-level regular Python candidates; bounded engine archive',
                all_sources_available_during_verification=True)
            snapshot['point']=point;self._pending_snapshot=snapshot;return snapshot
        except asyncio.CancelledError:
            point['observation_status']='cancelled_during_capture';self._busy=False;raise
        except Exception as exc:
            self.sample_errors+=1;point.update(observation_status='capture_error',error=str(exc));self._busy=False;return None
        finally:self._capture_task=None

    async def verify_snapshot(self,snapshot):
        if snapshot is None:return False
        point=snapshot['point'];self._verify_task=asyncio.current_task()
        try:
            if self._closed:
                point['observation_status']='cancelled_at_run_end';return False
            judge=self._env.external_judge
            files=sorted(snapshot['files'],key=lambda f:(f['bytes'],f['file']))
            known=0;best=None
            point.update(selection_complete=False,n_verified=0,n_unverified=len(files))
            for candidate in files:
                result=await judge.verify(candidate);known+=1
                point.update(n_verified=known,n_unverified=len(files)-known)
                if result.get('evaluation_error'):raise RuntimeError(result['error'])
                if result['passed']:best=candidate;break
            point.update(n_verified=known,n_unverified=len(files)-known,observation_status='verified',
                selection_complete=True,
                verified_at=time.time(),selection_coverage='smallest passing captured candidate; all smaller candidates tested')
            if best:
                point.update(best_bytes=best['bytes'],best_file=best['file'],best_sha256=best['sha256'],
                             artifact_status='omitted_by_policy')
                # Preserve the measured character curve without retaining code.
                root=Path(getattr(self._env,'candidate_store_dir',None) or self._artifact_dir)
                data=(root/best['artifact']).read_bytes()
                if hashlib.sha256(data).hexdigest()!=best['sha256'] or len(data)!=best['bytes']:
                    raise ValueError('sample source hash/size mismatch')
                try:
                    encoding,_=tokenize.detect_encoding(io.BytesIO(data).readline)
                    point.update(solution_chars=len(data.decode(encoding)),source_encoding=encoding,
                                 character_count_source='runtime_hash_checked_source')
                except (UnicodeError,SyntaxError,LookupError) as exc:
                    point['character_count_error']=str(exc)
            return True
        except asyncio.CancelledError:
            point.update(observation_status='cancelled_at_run_end',selection_complete=False);return False
        except Exception as exc:
            self.sample_errors+=1;point.update(observation_status='verification_error',error=str(exc));return False
        finally:
            self._busy=False;self._verify_task=None;self._pending_snapshot=None

    async def sample_if_due(self,completion_tokens):
        return await self.verify_snapshot(await self.capture_if_due(completion_tokens))

    def request_stop(self):
        self._closed=True
        tasks={t for t in (self._capture_task,self._verify_task) if t is not None and t is not asyncio.current_task() and not t.done()}
        for task in tasks:task.cancel()
        return tasks

    async def stop(self):
        tasks=self.request_stop()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        self._pending_snapshot=None;self._busy=False

    def finalize(self, completion_tokens: int, hook_result: Optional[Dict[str, Any]]) -> None:
        if hook_result:
            source = ('post-run-salvage' if hook_result.get('salvaged') else
                      'post-run-verify' if hook_result.get('passed') else 'post-run-failed')
        else:
            source = 'post-run-error'
        passed = bool(hook_result and hook_result.get('passed'))
        point = {'output_tokens': int(completion_tokens),
            'best_bytes': hook_result.get('code_bytes') if passed else None,
            'best_file': hook_result.get('best_file') if passed else None, 'source': source,
            'output_tokens_complete': bool(self._usage_complete())}
        if passed and self._artifact_dir is not None:
            try:
                data = (self._artifact_dir / 'Final.py').read_bytes()
                point.update(best_artifact='Final.py', best_sha256=hashlib.sha256(data).hexdigest(),
                             artifact_status='saved')
            except Exception as exc:
                point.update(artifact_status='save_error', artifact_error=str(exc))
        last = self.points[-1] if self.points else None
        if last is None or not last.get('source') or last.get('output_tokens') != point['output_tokens']:
            self.points.append(point)

    def summary(self) -> Dict[str, Any]:
        anytime = [p['best_bytes'] for p in self.points if p.get('best_bytes') is not None
                   and not str(p.get('source') or '').startswith('post-run')]
        final = [p['best_bytes'] for p in self.points if p.get('best_bytes') is not None
                 and str(p.get('source') or '').startswith('post-run')]
        return {'interval': self._interval, 'n_samples': len(self.points),
            'sample_errors': self.sample_errors, 'authority': 'external_input_only_worker',
            'output_token_axis_complete': bool(self._usage_complete()),
            'unobserved_boundaries': sum(p.get('observation_status', '').startswith(('skipped', 'cancelled')) for p in self.points),
            'best_anytime_bytes': min(anytime) if anytime else None,
            'best_observed_bytes':min(anytime+final) if anytime+final else None,
            'best_bytes_definition':'per-point minimum valid snapshot source bytes; final point is selected Final.py, not necessarily global minimum',
            'final_bytes': min(final) if final else None, 'points': list(self.points)}
