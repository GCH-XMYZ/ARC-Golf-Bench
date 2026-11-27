"""Regression probes for reviewer findings; no supplier API calls."""
import asyncio
from collections import Counter
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from aiohttp import web, ClientSession
from cgbench.bridge_proxy import BridgeProxy
from cgbench.recorder import TrialRecorder
from cgbench.judge_worker import WORKER_SOURCE
from cgbench.progress import ProgressSampler
from cgbench import environments
from cgbench.dataset import load_dataset,filter_dataset
from cgbench.scoring import score_result,summarize


def worker_probe(source, payload='[[1]]\n', worker_source=WORKER_SOURCE):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);worker=folder/'runner.py';candidate=folder/'candidate.py'
        worker.write_text(worker_source,encoding='utf8');candidate.write_text(source,encoding='utf8')
        result=subprocess.run([sys.executable,'-I','-S',str(worker),str(candidate)],input=payload,
                              capture_output=True,text=True,timeout=15)
        return result,[json.loads(line) for line in result.stdout.splitlines()]


class TestRuntimeRules(unittest.TestCase):
    def test_replay_counter_is_rejected(self):
        _,rows=worker_probe('a=[[[1]],[[2]],[[3]]]\np=lambda g:a.pop(0)\n','[[1]]\n[[2]]\n')
        self.assertEqual(rows[0][0],3,rows)
        self.assertIn('call state',str(rows))

    def test_subprocess_numpy_is_blocked_before_launch(self):
        _,rows=worker_probe('import subprocess,sys\ndef p(g):\n subprocess.check_output([sys.executable,"-c","import numpy"])\n return g\n')
        self.assertEqual(rows[0][0],3,rows)
        self.assertIn('forbidden',str(rows))

    def test_catching_audit_exception_cannot_make_candidate_pass(self):
        _,rows=worker_probe('import os\ndef p(g):\n try:os.system("echo forbidden")\n except:pass\n return g\n')
        self.assertEqual(rows[0][0],3,rows)

    def test_input_file_and_protocol_file_reads_are_forbidden(self):
        _,rows=worker_probe('import io\ndef p(g):\n return io.open("/inputs.jsonl").read()\n')
        self.assertEqual(rows[0][0],3,rows)

    def test_dynamic_exec_pure_golf_and_stdlib_imports_still_work(self):
        result,rows=worker_probe('import xml.etree.ElementTree,math\nexec("p=lambda g:g")\n')
        self.assertEqual(result.returncode,0,(result.stderr,rows))
        self.assertEqual(rows[0][:2],[0,[[1]]],rows)

    def test_in_place_grid_algorithm_uses_fresh_input_each_check(self):
        _,rows=worker_probe('def p(g):\n g[0][0]+=1\n return g\n')
        self.assertEqual(rows[0][:2],[0,[[2]]],rows)

    def test_pure_input_lookup_is_not_claimed_to_be_detectable(self):
        _,rows=worker_probe('p=lambda g:{1:[[2]],3:[[4]]}[g[0][0]]\n')
        self.assertEqual(rows[0][:2],[0,[[2]]])


class TestWireModel(unittest.IsolatedAsyncioTestCase):
    async def test_model_is_pinned_for_generation_and_compaction_with_direct_trial_credential(self):
        received=[]
        async def backend(request):
            body=await request.json();received.append((request.path,body,dict(request.headers)))
            if request.path.endswith('/messages'):
                return web.json_response({'id':'msg','type':'message','role':'assistant','model':body['model'],
                    'content':[{'type':'text','text':'ok'}],'stop_reason':'end_turn',
                    'usage':{'input_tokens':1,'output_tokens':7}})
            return web.json_response({'id':'r','object':'response','status':'completed','output':[],
                'usage':{'input_tokens':1,'output_tokens':7}})
        app=web.Application();app.router.add_post('/{path:.*}',backend)
        server=web.AppRunner(app);await server.setup();site=web.TCPSite(server,'127.0.0.1',0);await site.start()
        port=site._server.sockets[0].getsockname()[1]
        proxy=BridgeProxy(backend_url=f'http://127.0.0.1:{port}',api_key='backend-secret',model_name='deepseek-flash')
        rec=TrialRecorder(framework='test',trial_id='wire')
        proxy.new_trial('wire',max_output_tokens=100,recorder=rec)
        try:
            await proxy.start()
            async with ClientSession() as client:
                for route in ('/openai/v1/responses','/anthropic/v1/messages','/openai/v1/responses/compact'):
                    async with client.post(f'http://127.0.0.1:{proxy._port}'+route,
                        headers={'Authorization':'Bearer trial-wire'},json={'model':'OTHER-MODEL-9',
                        'stream':False,'input':[],'messages':[]}) as response:
                        self.assertEqual(response.status,200,await response.text())
                async with client.post(f'http://127.0.0.1:{proxy._port}/openai/v1/responses',
                        headers={'Authorization':'Bearer trial-unknown'},json={'model':'OTHER-MODEL-9'}) as response:
                    self.assertEqual(response.status,401)
            self.assertEqual(len(received),3)
            self.assertTrue(all(body['model']=='deepseek-flash' for _,body,_ in received))
            self.assertGreaterEqual(proxy._trials['wire'].gate.completion_tokens,14)
        finally:
            await proxy.close();await server.cleanup()


def snapshot(folder,n_bad=30,with_final=False):
    files=[]
    for i in range(n_bad+1):
        name='Final.py' if with_final and i==0 else f'c{i:03}.py'
        raw=b'x'*(i+1);artifact=f'candidates/{i}.py'
        path=folder/artifact;path.parent.mkdir(exist_ok=True);path.write_bytes(raw)
        files.append({'file':name,'bytes':len(raw),'sha256':str(i),'artifact':artifact})
    return {'files':files,'skipped':[],'started_at':1,'finished_at':2}


class TestSelection(unittest.IsolatedAsyncioTestCase):
    async def test_sampler_reaches_seventh_and_thirty_first_candidate(self):
        for bad in (6,30):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);snap=snapshot(folder,bad)
                verify=mock.AsyncMock(side_effect=lambda c:{'passed':c['file']==f'c{bad:03}.py'})
                env=SimpleNamespace(external_judge=SimpleNamespace(verify=verify))
                sampler=ProgressSampler(env,'/workspace',interval=1,artifact_dir=folder)
                with mock.patch('cgbench.progress.capture',new=mock.AsyncMock(return_value=snap)):
                    await sampler.sample_if_due(1)
                self.assertEqual(sampler.points[0]['best_bytes'],bad+1)
                self.assertEqual(verify.await_count,bad+1)

    async def test_final_judging_reaches_thirty_first_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);snap=snapshot(folder,30)
            verify=mock.AsyncMock(side_effect=lambda c:{'passed':c['file']=='c030.py'})
            env=SimpleNamespace(freeze=mock.AsyncMock(return_value={'ok':True}),external_judge=SimpleNamespace(verify=verify))
            with mock.patch('cgbench.candidate_store.capture',new=mock.AsyncMock(return_value=snap)), \
                 mock.patch.object(environments,'_task_host_out',return_value=folder):
                result=json.loads(await environments._docker_post_run_hook_impl(env,
                    SimpleNamespace(output='',metrics={}),SimpleNamespace(metadata={'seq_num':1,'task_id':1}),folder))
            self.assertTrue(result['passed'],result);self.assertEqual(result['best_file'],'c030.py')
            self.assertEqual(verify.await_count,31)

    async def test_declared_final_priority_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);snap=snapshot(folder,2)
            snap['files'][-1]['file']='Final.py'
            env=SimpleNamespace(freeze=mock.AsyncMock(return_value={'ok':True}),
                external_judge=SimpleNamespace(verify=mock.AsyncMock(return_value={'passed':True})))
            with mock.patch('cgbench.candidate_store.capture',new=mock.AsyncMock(return_value=snap)), \
                 mock.patch.object(environments,'_task_host_out',return_value=folder):
                result=json.loads(await environments._docker_post_run_hook_impl(env,
                    SimpleNamespace(output='',metrics={}),SimpleNamespace(metadata={'seq_num':1}),folder))
            self.assertEqual(result['code_bytes'],3)



class TestCompletionAndScore(unittest.TestCase):
    def test_success_is_normal_completion_and_valid_solution_without_byte_threshold(self):
        for target in (None,20):
            for size in (1,20,100000):
                row=score_result({'status':'ok','passed':True,'code_bytes':size},{'target_hard':target},'hard')
                self.assertTrue(row['success'])
                self.assertNotIn('target_success',row)
        self.assertFalse(score_result({'status':'ok','passed':False},{},'hard')['success'])
        self.assertFalse(score_result({'status':'error','completion_status':'incomplete','passed':True},{},'hard')['success'])

    def test_limit_preserves_manifest_order_without_difficulty_processing(self):
        rows=load_dataset('base')
        self.assertEqual(filter_dataset(rows,limit=10),rows[:10])

    def test_summary_separates_completion_solution_failure_and_not_started(self):
        rows=[{'status':'ok','passed':True},{'status':'ok','passed':False},
              {'status':'error','passed':False},{'completion_status':'not_started','passed':False}]
        result=summarize(rows)
        self.assertEqual(result['completed'],2)
        self.assertEqual(result['successful'],1)
        self.assertEqual(result['completed_without_valid_solution'],1)
        self.assertEqual(result['incomplete'],1)
        self.assertEqual(result['not_started'],1)
        self.assertEqual(result['success_rate'],.25)
        self.assertNotIn('by_difficulty',result)


if __name__=='__main__':unittest.main()
