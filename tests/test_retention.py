"""Artifact contents, failure signals and snapshot reproducibility; no vendor API."""
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from cgbench.artifacts import atomic_bytes, atomic_json
from cgbench.recorder import AnthropicStreamAggregator, OpenAIResponsesStreamAggregator
from cgbench.progress import ProgressSampler
from cgbench.runner import post_process_task
from cgbench.environments import _hook_json
from tests.test_concurrency_policy import LocalSnapshotEnv


class TestReasoningRetention(unittest.TestCase):
    def test_start_thinking_and_replaced_signature_survive(self):
        agg = AnthropicStreamAggregator()
        for event in [
            {'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':'起始','signature':'head'}},
            {'type':'content_block_delta','index':0,'delta':{'type':'thinking_delta','thinking':'增量'}},
            {'type':'content_block_delta','index':0,'delta':{'type':'signature_delta','signature':'-A'}},
            {'type':'content_block_delta','index':0,'delta':{'type':'signature_delta','signature':'-B'}}]:
            agg.on_event(event)
        block = agg.message()['content'][0]
        self.assertEqual((block['reasoning'], block['signature']), ('起始增量','-B'))
        self.assertEqual([e['delta']['signature'] for e in agg.message()['metadata']['signature_events']], ['-A','-B'])

    def test_start_text_and_complete_tool_input_survive(self):
        agg = AnthropicStreamAggregator()
        for index, block in enumerate([{'type':'text','text':'initial'},
                {'type':'tool_use','id':'t','name':'Bash','input':{'command':'true'}}]):
            agg.on_event({'type':'content_block_start','index':index,'content_block':block})
            agg.on_event({'type':'content_block_stop','index':index})
        self.assertEqual(agg.message()['content'][0]['text'], 'initial')
        self.assertEqual(agg.message()['content'][1]['input'], {'command':'true'})

    def test_terminal_compaction_and_encrypted_reasoning_preserved(self):
        agg = OpenAIResponsesStreamAggregator()
        opaque = {'type':'reasoning','id':'r','encrypted_content':'opaque+/=','summary':[]}
        compaction = {'type':'compaction','id':'c','encrypted_content':'compact+/='}
        agg.on_chunk({'type':'response.output_item.done','item':compaction})
        agg.on_chunk({'type':'response.completed','response':{'status':'completed','output':[opaque,compaction]}})
        self.assertEqual(agg.message()['metadata']['reasoning_items'], [opaque])
        self.assertEqual(agg.message()['metadata']['compaction_items'], [compaction])


class ArtifactEnv(LocalSnapshotEnv):
    async def exec(self, cmd, **kwargs):
        if cmd[1]=='-c' and 'base64.b64encode' in cmd[2]:
            return types.SimpleNamespace(returncode=0, stdout=base64.b64encode(Path(cmd[3]).read_bytes()).decode(), stderr='')
        return await super().exec(cmd, **kwargs)


class TestSampleRetention(unittest.IsolatedAsyncioTestCase):


    async def test_disabled_sampling_still_retains_verified_final_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); atomic_bytes(root/'Final.py', b'p=lambda g:g')
            sampler = ProgressSampler(ArtifactEnv(), tmp, interval=0, artifact_dir=root)
            self.assertFalse(await sampler.sample_if_due(1000))
            sampler.finalize(1000, {'passed':True,'code_bytes':12,'best_file':'Final.py'})
            self.assertEqual(len(sampler.points), 1)
            self.assertEqual(sampler.points[0]['best_artifact'], 'Final.py')


class TestArtifactWrites(unittest.TestCase):
    def test_atomic_failure_preserves_previous_good_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trace.json'; atomic_json(path, {'old':True})
            with mock.patch('cgbench.artifacts.os.replace', side_effect=OSError('injected disk full')):
                with self.assertRaises(OSError): atomic_json(path, {'new':True})
            self.assertEqual(json.loads(path.read_text()), {'old':True})
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_empty_messages_saved_and_failed_payloads_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = {'_trace':{}, '_messages':[], 'progress_curve':{'points':[]}}
            post_process_task(result, 'task001', root)
            self.assertEqual(json.loads((root/'task001/messages.json').read_text()), [])
            self.assertNotIn('_messages', result)
            result = {'_trace':{'events':[1]}, '_messages':[{'content':'retain me'}], 'progress_curve':{'points':[]}}
            with mock.patch('cgbench.artifacts.os.replace', side_effect=OSError('injected disk full')):
                post_process_task(result, 'task002', root)
            self.assertFalse(result['artifact_save']['complete'])
            self.assertEqual(result['_messages'], [{'content':'retain me'}])
            self.assertEqual(result['artifact_save']['files']['messages.json']['status'], 'error')

    def test_candidate_tampering_marks_manifest_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); task=root/'task001'; task.mkdir()
            for name in ('workdir.tar.gz','agent_stdout.txt','agent_stderr.txt','Final.py'):
                atomic_bytes(task/name,b'actual')
            atomic_json(task/'hook_result.json', {'final_artifact_lossless':True})
            atomic_bytes(task/'candidates'/'digest.py', b'tampered')
            result={'passed':True,'_trace':{},'_messages':[], 'progress_curve':{'points':[
                {'best_artifact':'candidates/digest.py','best_bytes':4,'best_sha256':hashlib.sha256(b'good').hexdigest()}]}}
            post_process_task(result,'task001',root)
            self.assertFalse(result['artifact_save']['complete'])
            self.assertEqual(result['artifact_save']['files']['candidates/digest.py']['status'],'error')


class TestOfflineCurve(unittest.TestCase):
    def test_unicode_encoding_and_newlines(self):
        from analysis.progress import source_length
        self.assertEqual(source_length('#中文\n'.encode())[0], 4)
        self.assertEqual(len('#中文\n'.encode()), 8)
        self.assertEqual(source_length(b'# coding: latin-1\r\n#\xe9\r\n')[0], 23)
        self.assertEqual(source_length(b'\xef\xbb\xbf#x\n')[0], 3)

    def test_offline_frontier_does_not_invent_unobserved_solutions(self):
        from analysis.progress import analyze_progress
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data='#中文\np=lambda g:g\n'.encode()
            atomic_bytes(root/'candidates/a.py',data)
            observed={'output_tokens':100,'best_bytes':len(data),'best_sha256':hashlib.sha256(data).hexdigest(),
                      'best_artifact':'candidates/a.py','observation_status':'verified'}
            atomic_json(root/'progress_curve.json',{'interval':100,'output_token_axis_complete':False,
                'points':[observed,{'output_tokens':200,'best_bytes':None,'observation_status':'skipped_sampler_busy'},
                          {**observed,'output_tokens':300,'best_sha256':'wrong'}]})
            result=analyze_progress(root)
            self.assertFalse(result['output_token_axis_complete'])
            self.assertEqual(result['points'][0]['solution_chars'],len(data.decode()))
            self.assertIsNone(result['points'][1]['solution_chars'])
            self.assertEqual(result['points'][1]['best_so_far_bytes'],len(data))
            self.assertEqual(result['points'][2]['artifact_integrity'],'error')
            self.assertIsNone(result['points'][2]['solution_chars'])


class TestSalvageBytes(unittest.IsolatedAsyncioTestCase):
    async def test_utf8_container_log_is_not_decoded_with_host_locale(self):
        import sys
        from cgbench.environments import _run_subprocess
        result=await _run_subprocess([sys.executable,'-c',
            "import os;os.write(1,'中文🧪'.encode('utf-8'));os.write(2,'思考'.encode('utf-8'))"],timeout=5)
        self.assertEqual(result.stdout,'中文🧪')
        self.assertEqual(result.stderr,'思考')



class TestExceptionalRun(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_exec_failure_harvests_work_before_container_close(self):
        from cgbench import runner
        events=[]
        class Env:
            async def start(self): events.append('start')
            async def close(self): events.append('close')
            async def exec(self, cmd, **kwargs):
                if cmd[0]=='codex':
                    events.append('agent_created_files_then_failed')
                    raise RuntimeError('injected host exec failure')
                return types.SimpleNamespace(returncode=0,stdout='',stderr='')
        class Proxy:
            def __init__(self, **kwargs): self._trials={}
            def new_trial(self, trial, **kwargs): pass
            async def start(self): pass
            def endpoint_url(self): return 'http://127.0.0.1:1'
            def stop_trial(self, trial): events.append('stop')
            def stream_recovery_status(self, trial): return {}
            async def close(self): pass
        async def quiesce(env):events.append('quiesce');return {'ok':True}
        async def hook(env, outcome, sample, output, **kwargs):
            events.append('hook')
            atomic_bytes(output/'task001/Final.py', b'p=lambda g:g')
            atomic_json(output/'task001/hook_result.json', {'passed':True,'code_bytes':12,'best_file':'Final.py'})
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(runner,'BridgeProxy',Proxy), \
             mock.patch.object(runner._env,'build_docker_volumes',return_value={}), \
             mock.patch.object(runner._env,'build_docker_environment',return_value=Env()), \
             mock.patch.object(runner._env,'build_docker_instruction',return_value='fixture'), \
             mock.patch.object(runner._env,'quiesce_task_processes',side_effect=quiesce), \
             mock.patch.object(runner._env,'docker_post_run_hook',side_effect=hook):
            cfg=runner.TaskConfig(framework='codex',model_name='qwen3.8-flash',api_url='http://127.0.0.1',
                api_key='local',timeout=1,output_dir=Path(tmp),docker_firewall=False)
            result=await runner._run_task_async({'task_id':1,'seq_num':1}, cfg)
            self.assertEqual(result['status'],'error')
            self.assertTrue(result['exception_artifact_hook']['hook_available'])
            self.assertIsNone(result['progress_curve']['points'][-1]['best_bytes'])
            self.assertEqual((Path(tmp)/'task001/Final.py').read_bytes(), b'p=lambda g:g')
            self.assertEqual(result['completion_status'], 'incomplete')
            self.assertLess(events.index('quiesce'),events.index('hook'))
            self.assertLess(events.index('hook'),events.index('close'))


if __name__=='__main__': unittest.main()
