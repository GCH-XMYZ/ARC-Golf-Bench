"""Failure boundaries, bounded wire attempts, shared health and durable jobs."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from aiohttp import ClientSession
import httpx
from cgbench.bridge_proxy import BridgeProxy
from cgbench.evidence import EventSink
from cgbench.recorder import TrialRecorder
from cgbench.retry_policy import BackendHealth, RetryPolicy, retry_after
from cgbench.run_state import RunState, StartupGate, unfinished_items
from cgbench.termination import Termination


def healthy():
    return httpx.Response(200,json={'status':'completed','output':[],
        'usage':{'input_tokens':10,'output_tokens':5,'total_tokens':15}})


class TestRecovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.calls=[];self.actions=[]
        def backend(request):
            self.calls.append(request)
            action=self.actions.pop(0) if self.actions else healthy()
            if isinstance(action,Exception):raise action
            return action
        self.proxy=BridgeProxy(backend_url='http://local-only',api_key='SECRET_AUTH',model_name='qwen3.8-flash',
            retry_policy=RetryPolicy(delays=(.01,.02,.04),jitter=0,max_wait=.2))
        await self.proxy._client.aclose()
        self.proxy._client=httpx.AsyncClient(transport=httpx.MockTransport(backend))
        self.rec=TrialRecorder(framework='test',trial_id='t')
        self.control=Termination()
        self.proxy.new_trial('t',max_output_tokens=100,recorder=self.rec,control=self.control,log_dir=Path(self.tmp.name))
        await self.proxy.start();self.client=ClientSession()

    async def asyncTearDown(self):
        await self.client.close();await self.proxy.close();self.tmp.cleanup()

    async def call(self):
        async with self.client.post(f'http://127.0.0.1:{self.proxy._port}/openai/v1/responses',
                headers={'Authorization':'Bearer trial-t'},json={'model':'qwen3.8-flash','input':[],'stream':False}) as reply:
            body=await reply.text();status=reply.status
        await self.proxy.drain_trial('t')
        return status,body

    def events(self):
        return [json.loads(s) for s in (Path(self.tmp.name)/'t.failures.jsonl').read_text(encoding='utf8').splitlines()]

    async def test_transient_http_failure_keeps_all_attempts_and_unknown_consumption(self):
        self.actions=[httpx.Response(503,json={'error':{'message':'SECRET_AUTH'}},headers={'Retry-After':'.03','x-request-id':'provider-1'}),
                      httpx.Response(503,json={'error':{'message':'again'}})]
        started=time.monotonic();self.assertEqual((await self.call())[0],200)
        self.assertGreaterEqual(time.monotonic()-started,.05)
        self.assertEqual(len(self.calls),3)
        trace=self.rec.trace();self.assertEqual(len(trace['request_attempts']),1)
        self.assertEqual(len(trace['wire_attempts']),3)
        self.assertEqual(trace['total_usage']['output_tokens'],5)
        self.assertFalse(trace['usage_observation']['output_tokens_complete'])
        self.assertEqual(trace['wire_attempts'][0]['response_headers']['x-request-id'],'provider-1')
        self.assertIsNone(self.control.get())
        self.assertNotIn('SECRET_AUTH',json.dumps(trace))
        self.assertNotIn('SECRET_AUTH',json.dumps(self.events()))
        self.assertEqual(sum(e['event']=='wire_attempt_started' for e in self.events()),3)

    async def test_error_response_reported_usage_is_not_dropped_or_double_counted(self):
        self.actions=[httpx.Response(503,json={'error':{'message':'busy'},'usage':{'input_tokens':7,'output_tokens':3}})]
        self.assertEqual((await self.call())[0],200)
        self.assertEqual(self.rec.trace()['total_usage']['output_tokens'],8)
        self.assertEqual(self.proxy._trials['t'].gate.completion_tokens,8)
        self.assertTrue(self.rec.trace()['usage_observation']['output_tokens_complete'])

    async def test_persistent_503_is_four_wires_then_all_cli_retries_blocked(self):
        self.actions=[httpx.Response(503,json={'error':{'message':'busy'}}) for _ in range(4)]
        self.assertEqual((await self.call())[0],503)
        self.assertEqual(len(self.calls),4)
        self.assertEqual(self.control.get()['reason'],'upstream_unavailable')
        self.assertEqual((await self.call())[0],503)
        self.assertEqual(len(self.calls),4)
        self.assertFalse(self.proxy._trials['t'].flight_lock.locked())

    async def test_401_does_not_retry_and_blocks_other_trials_on_same_backend(self):
        self.actions=[httpx.Response(401,json={'error':{'message':'bad token SECRET_AUTH'}})]
        status,body=await self.call();self.assertEqual(status,401);self.assertNotIn('SECRET_AUTH',body)
        self.assertEqual(len(self.calls),1)
        self.assertIsNotNone(self.proxy._health.fatal)
        other=TrialRecorder(framework='test',trial_id='t')
        self.proxy.new_trial('t',max_output_tokens=100,recorder=other)
        self.assertEqual((await self.call())[0],502)
        self.assertEqual(len(self.calls),1)

    async def test_read_timeout_after_send_is_not_transparently_replayed(self):
        self.actions=[httpx.ReadTimeout('already sent, execution unknown')]
        self.assertEqual((await self.call())[0],502)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.control.get()['reason'],'upstream_execution_unknown')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertIn('ReadTimeout',json.dumps(self.events()))

    async def test_programming_exception_is_not_a_connection_retry(self):
        self.actions=[RuntimeError('injected program bug')]
        self.assertEqual((await self.call())[0],502)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.control.get()['reason'],'host_exception')
        self.assertIn('traceback',self.rec.trace()['wire_attempts'][0])

    async def test_presend_connect_failure_can_recover_without_unknown_output(self):
        self.actions=[httpx.ConnectError('connection refused')]
        self.assertEqual((await self.call())[0],200)
        self.assertEqual(len(self.calls),2)
        self.assertTrue(self.rec.trace()['usage_observation']['output_tokens_complete'])

    async def test_retry_after_exceeding_budget_does_not_retry_early(self):
        self.actions=[httpx.Response(429,json={'error':{'message':'busy'}},headers={'Retry-After':'10'})]
        self.assertEqual((await self.call())[0],502)
        self.assertEqual(len(self.calls),1)
        self.assertGreater(self.proxy._health.until,time.monotonic()+9)
        self.assertEqual(self.control.get()['reason'],'upstream_unavailable')

    async def test_wait_cancellation_closes_trial_without_another_upstream_call(self):
        self.proxy._retry_policy=RetryPolicy(delays=(15,30,60))
        self.actions=[httpx.Response(503,json={'error':{'message':'busy'}})]
        pending=asyncio.create_task(self.call())
        while not self.calls:await asyncio.sleep(.005)
        await self.proxy.close()
        await asyncio.gather(pending,return_exceptions=True)
        self.assertEqual(len(self.calls),1)

    async def test_client_retry_cannot_reset_an_unresolved_incident_budget(self):
        self.proxy._retry_policy=RetryPolicy(delays=(.03,.04,.05),jitter=0,max_wait=.5)
        self.actions=[httpx.Response(503,json={'error':{'message':'busy'}}) for _ in range(4)]
        pending=asyncio.create_task(self.call())
        while not self.calls:await asyncio.sleep(.001)
        pending.cancel();await asyncio.gather(pending,return_exceptions=True)
        await self.proxy.drain_trial('t')
        self.assertEqual(len(self.calls),1)
        self.assertEqual((await self.call())[0],503)
        self.assertEqual(len(self.calls),4)
        self.assertEqual(self.control.get()['reason'],'upstream_unavailable')


class TestHealthAndStart(unittest.TestCase):
    def test_default_retry_schedule_exceeds_one_minute_and_preserves_thinking_timeout(self):
        from cgbench.config import TASK_TIMEOUT
        policy=RetryPolicy()
        self.assertEqual(policy.delays,(15,30,60));self.assertEqual(sum(policy.delays),105)
        self.assertEqual(policy.max_wait,300);self.assertEqual(TASK_TIMEOUT,28800)
        self.assertIsNone(retry_after('invalid'));self.assertEqual(retry_after('12'),12)
        self.assertEqual(retry_after('Thu, 01 Jan 1970 00:01:40 GMT',now=70),30)
        self.assertIsNone(retry_after('inf'))

    def test_cross_thread_half_open_allows_only_one_probe(self):
        now=[0.];health=BackendHealth(clock=lambda:now[0])
        for _ in range(3):health.failed('old')
        self.assertEqual(health.admission('a')[0],30)
        now[0]=31
        barrier=threading.Barrier(4)
        def enter(index):barrier.wait();return index,health.admission(str(index))
        with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(enter,range(4)))
        ready=[(index,value) for index,value in results if value[0]==0]
        self.assertEqual(len(ready),1)
        index,value=ready[0];health.succeeded(str(index),value[1])
        self.assertEqual(health.admission('new')[0],0)

    def test_old_success_does_not_clear_a_newer_backend_failure(self):
        now=[0.];health=BackendHealth(clock=lambda:now[0]);_,epoch,_=health.admission('old')
        health.defer(40);health.succeeded('old',epoch)
        self.assertEqual(health.admission('new')[0],40)

    def test_start_gate_real_concurrent_admissions_and_single_worker(self):
        gate=StartupGate(3,interval=.03);stop=threading.Event()
        with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(lambda _:gate.enter(stop),range(4)))
        times=sorted(r['startup_admitted_monotonic'] for r in rows)
        self.assertTrue(all(b-a>=.029 for a,b in zip(times,times[1:])))
        single=StartupGate(1);first=single.enter(stop);second=single.enter(stop)
        self.assertEqual(second['startup_interval_s'],0)
        stop.set();self.assertIsNone(gate.enter(stop))

    def test_first_terminal_reason_is_not_replaced_by_a_later_deadline(self):
        terminal=Termination();terminal.set('upstream_unavailable');terminal.set('task_timeout')
        self.assertEqual(terminal.get()['reason'],'upstream_unavailable')


class TestDurableState(unittest.TestCase):
    def test_planned_running_and_unfinished_states_exist_before_final_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            row={'dataset':'base','seq_num':3,'task_id':17,'arc_task_id':256,'run_idx':2,'run_label':'task003/run_002'}
            state=RunState(tmp,[row],{'model':'test'},secrets=('SECRET',))
            state.start(row['run_label'],{'startup_wait_s':3})
            saved=json.loads((Path(tmp)/'run_state.json').read_text(encoding='utf8'))
            self.assertEqual(saved['tasks'][0]['end_reason'],'running_without_terminal_record')
            self.assertEqual(unfinished_items(saved['tasks'])[0]['seq_num'],3)
            state.finish({**row,'status':'error','completion_status':'incomplete','end_reason':'upstream_unavailable',
                          'passed':False,'error':'provider echoed SECRET'})
            self.assertNotIn('SECRET',(Path(tmp)/row['run_label']/'failure.json').read_text(encoding='utf8'))
            self.assertEqual(json.loads((Path(tmp)/'unfinished.json').read_text())['tasks'][0]['run_idx'],2)

    def test_budget_end_failure_is_complete_and_not_pending_rerun(self):
        from cgbench.reporting import _aggregate_results
        rows=[{'status':'ok','completion_status':'completed','end_reason':reason,'passed':False}
              for reason in ('task_timeout','output_cap')]
        rows += [{'status':'error','completion_status':'incomplete','end_reason':'agent_exit_nonzero','passed':True}]
        aggregate=_aggregate_results(rows)
        self.assertEqual((aggregate['n_passed'],aggregate['n_failed'],aggregate['n_error']),(0,2,1))
        self.assertEqual(len(aggregate['unfinished']),1)

    def test_console_failure_does_not_prevent_summary_write(self):
        from cgbench.batch import report
        args=types.SimpleNamespace(dataset='base',agent='codex',model='qwen3.8-flash',api_url='http://local',
            timeout=20,parallel=1,repeat=1,max_output_tokens=100,sample_interval=0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch('builtins.print',side_effect=BrokenPipeError):
            report([],args,1,Path(tmp))
            files=list(Path(tmp).glob('summary_*.json'))
            self.assertEqual(len(files),1)
            self.assertEqual(json.loads(files[0].read_text())['unfinished'],[])

    def test_fresh_attempt_does_not_overwrite_previous_run(self):
        from cgbench.batch import fresh_output
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'run_state.json').write_text('old')
            target=fresh_output(root)
            self.assertNotEqual(target,root);self.assertTrue(target.is_relative_to(root))
            self.assertEqual((root/'run_state.json').read_text(),'old')

    def test_fresh_output_resolves_relative_cli_value(self):
        from cgbench.batch import fresh_output
        with tempfile.TemporaryDirectory() as tmp:
            previous=os.getcwd()
            os.chdir(tmp)
            try:
                target=fresh_output(Path('relative-output'))
                self.assertTrue(target.is_absolute())
                self.assertEqual(target,(Path(tmp)/'relative-output').resolve())
                self.assertTrue(target.is_dir())
            finally:
                os.chdir(previous)

    def test_startup_failure_still_writes_all_unstarted_task_ids(self):
        from cgbench.main import main
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch('sys.argv',['run.py','--agent','codex','--model','qwen3.8-flash','--api-url','http://local',
                                   '--api-key','local-only','--limit','2','--output-dir',tmp]), \
             mock.patch('cgbench.main._env.check_docker_prerequisites',side_effect=RuntimeError('diagnostic Docker unavailable')), \
             mock.patch('cgbench.main.probe_responses_support') as probe:
            main()
            unfinished=json.loads((Path(tmp)/'unfinished.json').read_text(encoding='utf8'))['tasks']
            self.assertEqual(len(unfinished),2)
            self.assertTrue(all(r['completion_status']=='not_started' and r['end_reason']=='startup_error' for r in unfinished))
            self.assertTrue(list(Path(tmp).glob('summary_*.json')));probe.assert_not_called()


class HookEnv:
    def __init__(self, files, verification=None):
        self.files=files.copy();self.verification=verification or {};self.verified=[]

    async def exec(self,cmd,**kwargs):
        text='';code=0
        if cmd[0]=='tar':pass
        elif cmd[0]=='test':code=0 if 'Final.py' in self.files else 1
        elif cmd[0]=='bash':text=''.join(f'{len(data)} 1 {name}\0' for name,data in self.files.items())
        elif cmd[0]=='python' and cmd[1]=='-c':
            if 'base64.b64encode' in cmd[2]:
                if len(cmd)>3:
                    name=Path(cmd[3]).name
                    if name not in self.files:code=1
                    else:text=base64.b64encode(self.files[name]).decode()
                else:text=base64.b64encode(b'diagnostic archive bytes').decode()
            elif 'base64.b64decode' in cmd[2]:self.files['Final.py']=base64.b64decode(cmd[3])
        elif cmd[0]=='python':
            name=Path(cmd[2]).name;self.verified.append(name)
            result=self.verification.get(name,0)
            if isinstance(result,Exception):raise result
            code=result;text='PASS' if code==0 else 'FAIL'
        return types.SimpleNamespace(returncode=code,stdout=text,stderr='',timed_out=False)


class TestScoringBoundary(unittest.IsolatedAsyncioTestCase):
    async def hook(self,env,root,reason):
        from cgbench.environments import docker_post_run_hook
        outcome=types.SimpleNamespace(output='',metrics={'returncode':0 if reason=='agent_finished' else -1,
            'agent_timed_out':reason=='task_timeout','end_reason':reason})
        async def capture_fixture(container,folder,**kwargs):
            import hashlib
            from cgbench.artifacts import atomic_bytes
            files=[]
            for name,data in container.files.items():
                digest=hashlib.sha256(data).hexdigest();relative='candidates/'+digest+'.py'
                atomic_bytes(folder/relative,data)
                files.append({'file':name,'bytes':len(data),'sha256':digest,'artifact':relative})
            atomic_bytes(folder/'workdir.tar.gz',b'fixture archive')
            return {'files':files,'skipped':[]}
        async def verify(candidate):
            name=candidate['file'];env.verified.append(name)
            result=env.verification.get(name,0)
            if isinstance(result,Exception) or result not in (0,1):
                return {'passed':False,'evaluation_error':True,'error':'fixture verification infrastructure error'}
            return {'passed':result==0}
        env.freeze=mock.AsyncMock(return_value={'ok':True})
        env.external_judge=types.SimpleNamespace(verify=verify)
        with mock.patch('cgbench.candidate_store.capture',new=capture_fixture):
            await docker_post_run_hook(env,outcome,types.SimpleNamespace(metadata={'task_id':1,'seq_num':1}),root)
        return json.loads((root/'task001/hook_result.json').read_text(encoding='utf8'))

    async def test_timeout_and_cap_salvage_candidates_and_do_not_mark_crash(self):
        for reason in ('task_timeout','output_cap'):
            with self.subTest(reason=reason),tempfile.TemporaryDirectory() as tmp:
                env=HookEnv({'v1.py':b'p=lambda g:g\n'})
                hook=await self.hook(env,Path(tmp),reason)
                self.assertTrue(hook['passed']);self.assertTrue(hook['salvaged'])
                self.assertFalse(hook['agent_crashed'])
                self.assertEqual(env.verified,['v1.py'])
                self.assertEqual((Path(tmp)/'task001/Final.py').read_bytes(),b'p=lambda g:g\n')

    async def test_budget_end_without_valid_candidate_is_not_an_infrastructure_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            hook=await self.hook(HookEnv({}),Path(tmp),'task_timeout')
            self.assertFalse(hook['passed']);self.assertNotIn('evaluation_error',hook)

    async def test_nonzero_exit_keeps_valid_file_but_never_verifies_or_salvages(self):
        with tempfile.TemporaryDirectory() as tmp:
            env=HookEnv({'Final.py':b'p=lambda g:g\n','v1.py':b'p=lambda g:g'})
            hook=await self.hook(env,Path(tmp),'agent_exit_nonzero')
            self.assertFalse(hook['passed']);self.assertTrue(hook['scoring_skipped'])
            self.assertEqual(env.verified,[])
            self.assertEqual((Path(tmp)/'task001/Final.py').read_bytes(),b'p=lambda g:g\n')
            self.assertFalse((Path(tmp)/'task001/.salvaged').exists())

    async def test_verifier_error_does_not_fall_back_to_other_candidates(self):
        for failure in (124,RuntimeError('verifier infrastructure error')):
            with self.subTest(failure=str(failure)),tempfile.TemporaryDirectory() as tmp:
                env=HookEnv({'Final.py':b'p=lambda g:[]','v1.py':b'p=lambda g:g'}, {'Final.py':failure})
                hook=await self.hook(env,Path(tmp),'task_timeout')
                self.assertIn('evaluation_error',hook);self.assertEqual(env.verified,['Final.py'])
                self.assertFalse((Path(tmp)/'task001/.salvaged').exists())


class TestExitObservation(unittest.IsolatedAsyncioTestCase):
    def test_finished_status_can_be_read_without_log_files(self):
        import subprocess
        import sys
        from cgbench.environments import _READ_AGENT_EXIT
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'exit.json'
            path.write_text('{"state":"finished","returncode":0}',encoding='utf-8')
            result=subprocess.run([sys.executable,'-c',_READ_AGENT_EXIT,str(path),'status'],
                capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,0)
            self.assertEqual(json.loads(result.stdout),{'state':'finished','returncode':0})

    async def test_status_read_retries_unsuccessful_results_and_records_diagnostics(self):
        from cgbench.environments import DockerEnv
        failures = [
            types.SimpleNamespace(returncode=1, stdout='', stderr='temporary exec failure'),
            types.SimpleNamespace(returncode=-1, stdout='', stderr='timeout', timed_out=True),
            types.SimpleNamespace(returncode=0, stdout='{}', stderr=''),
            types.SimpleNamespace(returncode=0, stdout='truncated json', stderr=''),
            types.SimpleNamespace(returncode=0, stdout='[]', stderr=''),
            types.SimpleNamespace(returncode=0, stdout='{"state":"finished"}', stderr=''),
        ]
        good = types.SimpleNamespace(returncode=0,
            stdout='{"state":"running","child_still_running":true}', stderr='')
        for failure in failures:
            with self.subTest(failure=failure):
                env=DockerEnv(image='unused',working_dir='/workspace',volumes={})
                try:
                    with mock.patch('cgbench.environments._run_subprocess',
                            new=mock.AsyncMock(side_effect=[failure,good])) as run:
                        record=await env._read_agent_exit('/tmp/status')
                    self.assertTrue(record['child_still_running'])
                    self.assertEqual(run.await_count,2)
                    self.assertEqual(env.exec_observations[0]['kind'],'command_status_read')
                    self.assertEqual(env.exec_observations[0]['attempt'],1)
                finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def test_exhausted_status_reads_remain_unknown_with_diagnostics(self):
        from cgbench.environments import DockerEnv
        env=DockerEnv(image='unused',working_dir='/workspace',volumes={})
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=mock.AsyncMock(
                    return_value=types.SimpleNamespace(returncode=0,stdout='{}',stderr=''))):
                self.assertEqual(await env._read_agent_exit('/tmp/status'),{})
            self.assertEqual(len(env.exec_observations),2)
        finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def test_log_transfer_failure_preserves_confirmed_exit_or_deadline(self):
        from cgbench.environments import DockerEnv
        for record,expected in [({'state':'running','child_still_running':True},'agent_activity_deadline'),
                                ({'state':'finished','returncode':0},'container_exit_record')]:
            with self.subTest(state=record['state']):
                env=DockerEnv(image='unused',working_dir='/workspace',volumes={});env._started=True
                proc=types.SimpleNamespace(returncode=-1,stdout='',stderr='timeout',timed_out=True)
                try:
                    with mock.patch('cgbench.environments._run_subprocess',new=mock.AsyncMock(return_value=proc)), \
                         mock.patch('cgbench.environments.quiesce_task_processes',new=mock.AsyncMock(return_value={'ok':True})), \
                         mock.patch.object(env,'_read_agent_exit',new=mock.AsyncMock(side_effect=[record,{}])):
                        result=await env.exec(['codex'],timeout=1,liveness_poll=30)
                    self.assertEqual(result.exit_observation,expected)
                    self.assertTrue(result.exit_record['logs_unavailable'])
                    self.assertEqual(result.timed_out,record['state']=='running')
                finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def test_controlled_abort_reads_logs_only_after_process_cleanup(self):
        from cgbench.environments import DockerEnv
        env=DockerEnv(image='unused',working_dir='/workspace',volumes={});env._started=True
        started=asyncio.Event();killed=asyncio.Event();read=asyncio.Event()
        async def process(cmd,**kwargs):
            kwargs['on_start'](types.SimpleNamespace(kill=lambda:killed.set()))
            started.set();await killed.wait()
            return types.SimpleNamespace(returncode=-1,stdout='',stderr='',timed_out=False)
        async def observe(*args,**kwargs):
            read.set();return {'state':'running','child_still_running':False}
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=process), \
                 mock.patch.object(env,'_read_agent_exit',new=observe):
                task=asyncio.create_task(env.exec(['codex'],timeout=1,liveness_poll=30))
                await started.wait();env.abort_agent();await asyncio.sleep(.01)
                self.assertFalse(read.is_set())
                env.complete_agent_abort();result=await task
                self.assertTrue(read.is_set());self.assertEqual(result.exit_observation,'controlled_abort')
        finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def case(self,record):
        from cgbench.environments import DockerEnv
        env=DockerEnv(image='unused',working_dir='/workspace',volumes={});env._started=True
        proc=types.SimpleNamespace(returncode=-1,stdout='partial',stderr='client waited',timed_out=True)
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=mock.AsyncMock(return_value=proc)), \
                 mock.patch('cgbench.environments.quiesce_task_processes',new=mock.AsyncMock(return_value={'ok':True})), \
                 mock.patch.object(env,'_read_agent_exit',new=mock.AsyncMock(return_value=record)):
                return await env.exec(['codex'],timeout=1,liveness_poll=30)
        finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def test_completed_container_record_overrides_host_client_timeout(self):
        record={'state':'finished','returncode':0,'elapsed':.2}
        result=await self.case(record)
        self.assertEqual(result.returncode,0);self.assertFalse(result.timed_out)
        self.assertEqual(result.exit_observation,'container_exit_record');self.assertTrue(result.client_stalled)
        self.assertEqual(result.exit_record,record)

    async def test_running_child_confirms_activity_deadline(self):
        result=await self.case({'state':'running','child_still_running':True})
        self.assertTrue(result.timed_out);self.assertEqual(result.exit_observation,'agent_activity_deadline')

    async def test_deadline_stops_activity_before_log_transfer_and_retains_liveness_proof(self):
        from cgbench.environments import DockerEnv
        env=DockerEnv(image='unused',working_dir='/workspace',volumes={});env._started=True
        events=[]
        async def observe(path,include_output=False):
            events.append('logs' if include_output else 'status')
            return {'state':'running','child_still_running':not include_output}
        async def stop(target):
            events.append('cleanup');return {'ok':True}
        proc=types.SimpleNamespace(returncode=-1,stdout='',stderr='timeout',timed_out=True)
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=mock.AsyncMock(return_value=proc)), \
                 mock.patch('cgbench.environments.quiesce_task_processes',new=stop), \
                 mock.patch.object(env,'_read_agent_exit',new=observe):
                result=await env.exec(['codex'],timeout=1,liveness_poll=30)
            self.assertEqual(events,['status','cleanup','logs'])
            self.assertTrue(result.exit_record['activity_deadline_confirmed'])
            self.assertFalse(result.exit_record['child_still_running'])
            self.assertEqual(result.exit_observation,'agent_activity_deadline')
        finally:env._executor.shutdown(wait=False,cancel_futures=True)

    async def test_missing_record_does_not_claim_normal_budget_exhaustion(self):
        result=await self.case({})
        self.assertEqual(result.exit_observation,'transport_observation_unknown')

    async def test_corrupted_log_backup_does_not_certify_success(self):
        result=await self.case({'state':'finished','returncode':0,'stdout_base64':'eA==',
                               'stdout_bytes':1,'stdout_sha256':'wrong'})
        self.assertEqual(result.exit_observation,'transport_observation_unknown')
        self.assertEqual(result.returncode,-1)
        self.assertFalse(result.exit_record['stdout_recovered'])

    async def test_watchdog_reaps_client_when_container_already_finished(self):
        from cgbench.environments import DockerEnv
        env=DockerEnv(image='unused',working_dir='/workspace',volumes={})
        killed=[];holder={'exit_path':'/tmp/test','proc':types.SimpleNamespace(kill=lambda:killed.append(True))}
        try:
            with mock.patch.object(env,'is_running',new=mock.AsyncMock(return_value=True)), \
                 mock.patch.object(env,'_read_agent_exit',new=mock.AsyncMock(return_value={'state':'finished','returncode':0})):
                await env._watch_container(holder,.001)
            self.assertEqual(killed,[True]);self.assertTrue(holder['client_stalled'])
        finally:env._executor.shutdown(wait=False,cancel_futures=True)


if __name__=='__main__':unittest.main()
