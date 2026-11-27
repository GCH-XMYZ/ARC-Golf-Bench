"""Target-runtime and experiment-local scheduling contracts."""
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import types
import subprocess
import sys
import unittest
from unittest import mock

import httpx
from aiohttp import web, ClientSession, ClientTimeout
from cgbench.artifacts import atomic_bytes
from cgbench.bridge_proxy import BridgeProxy
from cgbench.external_judge import ExternalJudge
from cgbench.recorder import TrialRecorder
from cgbench.retry_policy import RetryPolicy


class TestTargetChecks(unittest.IsolatedAsyncioTestCase):
    def test_standard_library_relative_imports_are_allowed(self):
        from cgbench.judge_worker import WORKER_SOURCE
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'candidate.py'
            source.write_text('import xml.etree.ElementTree\np=lambda g:g\n',encoding='utf-8')
            worker=folder/'worker.py';worker.write_text(WORKER_SOURCE,encoding='utf-8')
            result=subprocess.run([sys.executable,'-I','-S',str(worker),str(source)],
                input='[[1]]\n',capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)[:2],[0,[[1]]])

    async def test_host_ast_is_never_used_to_reject_target_syntax(self):
        source=b'def p(g):\n try: pass\n except* ValueError: pass\n return g\n'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);digest=hashlib.sha256(source).hexdigest()
            atomic_bytes(folder/'candidate.py',source)
            judge=ExternalJudge({},folder,allow_untrusted=True)
            with mock.patch('cgbench.external_judge.image_facts',return_value=('fake',())), \
                 mock.patch('cgbench.external_judge.task_examples',return_value=([{'input':[[1]],'output':[[1]]}],{})), \
                 mock.patch('cgbench.judge_rules.check_imports',side_effect=AssertionError('host parser used')), \
                 mock.patch('cgbench.external_judge.run_worker',return_value=(0,b'[0,[[1]]]\n',b'',{'started':True,'finished':True,'rule_violations':[]})), \
                 mock.patch('cgbench.external_judge.bounded_command',return_value=(0,b'',b'')):
                result=await judge.verify({'file':'Final.py','artifact':'candidate.py','bytes':len(source),'sha256':digest})
            self.assertTrue(result['passed'],result)

    async def test_target_runtime_mismatch_is_infrastructure_error(self):
        from tests.test_external_judge import TestIndependentComparison
        with mock.patch('cgbench.external_judge.image_python',return_value={'version':'3.11.9'}):
            result=await TestIndependentComparison().check_result('[0,[[1]]]\n',status={
                'started':True,'finished':True,'python_runtime':{'version':'3.10.20'}})
        self.assertTrue(result['evaluation_error'])
        self.assertIn('Python runtime differs',result['error'])

    async def test_target_generator_is_not_executed_on_host(self):
        from cgbench import external_judge,dataset
        record=dataset.load_dataset('base')[0]
        with mock.patch.object(external_judge,'_DATA',{}), \
             mock.patch.object(external_judge,'image_facts',return_value=('fake-image',())), \
             mock.patch.object(external_judge,'_generate_examples',return_value=[{'input':[[1]],'output':[[1]]}]) as command:
            examples,_=external_judge.task_examples(record)
        self.assertEqual(examples[0]['input'],[[1]])
        self.assertEqual(command.call_args.args[0],'fake-image')

    def test_generator_launch_timeout_uses_saved_result_without_replay(self):
        from cgbench import external_judge
        calls=[]
        def command(cmd,**kwargs):
            calls.append(cmd)
            if cmd[1]=='run':
                mount=next(value for value in cmd if isinstance(value,str) and value.endswith('target=/exchange'))
                folder=Path(mount.split('source=',1)[1].rsplit(',target=',1)[0])
                (folder/'examples.json').write_text('[{"input":[[1]],"output":[[1]]}]',encoding='utf-8')
                (folder/'status.json').write_text('{"finished":true}',encoding='utf-8')
                raise TimeoutError('client only')
            return 0,b'',b''
        with mock.patch.object(external_judge,'bounded_command',side_effect=command):
            result=external_judge._generate_examples('fixed-image',Path('/gen.py'),Path('/common.py'),Path('/data.json'))
        self.assertEqual(result[0]['input'],[[1]])
        self.assertEqual(sum(c[1]=='run' for c in calls),1)
        self.assertIn('/usr/local/bin/python3',calls[0])


class TestJudgeAdmission(unittest.IsolatedAsyncioTestCase):
    async def test_two_experiments_judge_together_but_one_experiment_serializes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);judges=[];candidates=[]
            for label in ('a','b'):
                folder=root/label;source=b'p=lambda g:g';digest=hashlib.sha256(source).hexdigest()
                atomic_bytes(folder/'candidate.py',source)
                judges.append(ExternalJudge({},folder,allow_untrusted=True))
                candidates.append({'file':'Final.py','artifact':'candidate.py','bytes':len(source),'sha256':digest})
            entered={'a':threading.Event(),'b':threading.Event()};release=threading.Event()
            counts={'a':0,'b':0};active={'a':0,'b':0};maximum={'a':0,'b':0};lock=threading.Lock()
            def worker(name,image,source,payload,folder,*args,**kwargs):
                label=folder.name
                with lock:
                    counts[label]+=1;active[label]+=1;maximum[label]=max(maximum[label],active[label])
                entered[label].set()
                if not release.wait(4):raise TimeoutError('other experiment was blocked')
                with lock:active[label]-=1
                return 0,b'[0,[[1]]]\n',b'',{'started':True,'finished':True,'rule_violations':[]}
            with mock.patch('cgbench.external_judge.image_facts',return_value=('fake',())), \
                 mock.patch('cgbench.external_judge.task_examples',return_value=([{'input':[[1]],'output':[[1]]}],{})), \
                 mock.patch('cgbench.external_judge.run_worker',side_effect=worker), \
                 mock.patch('cgbench.external_judge.bounded_command',return_value=(0,b'',b'')):
                pending=[asyncio.create_task(judges[0].verify(candidates[0])),
                         asyncio.create_task(judges[0].verify(candidates[0])),
                         asyncio.create_task(judges[1].verify(candidates[1]))]
                try:
                    for event in entered.values():
                        self.assertTrue(await asyncio.to_thread(event.wait,2))
                    self.assertEqual(counts,{'a':1,'b':1})
                finally:release.set()
                results=await asyncio.gather(*pending)
            self.assertTrue(all(r['passed'] for r in results),results)
            self.assertEqual(maximum,{'a':1,'b':1})


class TestAPIAdmission(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_inside_experiment_and_overlap_between_experiments(self):
        entered=asyncio.Event();release=asyncio.Event();seen=[]
        async def backend(request):
            body=await request.json();label=body['probe'];seen.append(label)
            if label=='a1':entered.set();await release.wait()
            if label=='bad':return web.json_response({'error':{'message':'fixture unauthorized'}},status=401)
            return web.json_response({'status':'completed','output':[], 'usage':{'input_tokens':1,'output_tokens':1}})
        app=web.Application();app.router.add_post('/responses',backend)
        server=web.AppRunner(app);await server.setup()
        site=web.TCPSite(server,'127.0.0.1',0);await site.start()
        url=f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}'
        proxies=[];recorders=[];pending=[]
        try:
            for label in ('a','b'):
                proxy=BridgeProxy(backend_url=url,api_key='fixture',model_name='qwen3.8-flash')
                rec=TrialRecorder(framework='test',trial_id=label)
                proxy.new_trial(label,max_output_tokens=100,recorder=rec)
                await proxy.start();proxies.append(proxy);recorders.append(rec)
            async with ClientSession(timeout=ClientTimeout(total=5)) as client:
                async def call(index,label):
                    proxy=proxies[index];trial='a' if index==0 else 'b'
                    async with client.post(f'http://127.0.0.1:{proxy._port}/openai/v1/responses',
                        headers={'Authorization':'Bearer trial-'+trial},json={
                            'model':'qwen3.8-flash','input':[],'stream':False,'probe':label}) as response:
                        await response.read();return response.status
                first=asyncio.create_task(call(0,'a1'));pending.append(first)
                await asyncio.wait_for(entered.wait(),2)
                second=asyncio.create_task(call(0,'a2'));pending.append(second)
                self.assertEqual(await call(1,'b1'),200)
                self.assertNotIn('a2',seen)
                self.assertIn('b1',seen)
                release.set();self.assertEqual(await first,200);self.assertEqual(await second,200)
                self.assertLess(seen.index('a1'),seen.index('a2'))
                self.assertEqual(await call(0,'bad'),401)
                self.assertIsNotNone(proxies[0]._health.fatal)
                self.assertIsNone(proxies[1]._health.fatal)
                self.assertEqual(await call(1,'b2'),200)
        finally:
            release.set()
            await asyncio.gather(*pending,return_exceptions=True)
            for proxy in proxies:await proxy.close()
            await server.cleanup()


class TestBatchHealth(unittest.TestCase):
    def test_failed_job_does_not_prevent_sibling_from_starting(self):
        from cgbench import batch
        args=types.SimpleNamespace(parallel=1,docker_memory='2g',dataset='base',repeat=1,
            agent='codex',model='qwen3.8-flash',api_url='http://fixture',api_key='fixture',timeout=10,
            target_level='hard',max_output_tokens=100,sample_interval=0,agent_cmd='',agent_args='',
            agent_protocol='openai-responses',no_docker_firewall=True)
        state=types.SimpleNamespace(config={},flush=lambda:None,start=lambda *a:None,finish=lambda r:None,
            event=lambda *a,**k:None,finalize=lambda status:status)
        health=[]
        def run(record,cfg):
            self.assertIsNone(cfg.backend_health.fatal)
            health.append(cfg.backend_health)
            cfg.backend_health.failed('fixture',fatal={'error':'first job only'})
            return {'status':'error'}
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(batch.runner,'run_one_task',side_effect=run), \
             mock.patch.object(batch.runner,'post_process_task'),mock.patch.object(batch.reporting,'_result_icon',return_value='x'):
            batch.run_jobs(args,[{'seq_num':1,'task_id':1},{'seq_num':2,'task_id':2}],Path(tmp),state,threading.Event())
        self.assertEqual(len(health),2)
        self.assertIsNot(health[0],health[1])
