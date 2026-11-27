"""Trusted extraction, independent comparison and unsupported-protocol boundaries."""
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

from aiohttp import ClientSession
from cgbench.artifacts import atomic_bytes
from cgbench.candidate_store import parse_candidates,bounded_command
from cgbench.external_judge import ExternalJudge,worker_command
from cgbench.param_policy import apply_param_policy
from cgbench.progress import ProgressSampler


def archive(entries):
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode='w') as tar:
        for name,data,kind in entries:
            info=tarfile.TarInfo(name);info.type=kind;info.size=len(data) if kind==tarfile.REGTYPE else 0
            if kind in (tarfile.SYMTYPE,tarfile.LNKTYPE):info.linkname='/outside/answer'
            tar.addfile(info,io.BytesIO(data) if kind==tarfile.REGTYPE else None)
    return stream.getvalue()


class TestTrustedStore(unittest.TestCase):
    def parse(self,entries):
        with tempfile.TemporaryDirectory() as directory:
            result=parse_candidates(archive(entries),Path(directory))
            for f in result['files']:
                data=(Path(directory)/f['artifact']).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(),f['sha256'])
            return result

    def test_original_bytes_and_all_invalid_candidates_saved_before_judging(self):
        result=self.parse([('workdir/Final.py','#中文\r\np=lambda g:g\n'.encode(),tarfile.REGTYPE),
            ('workdir/bad.py',b'invalid syntax',tarfile.REGTYPE)])
        self.assertEqual(len(result['files']),2)

    def test_path_traversal_rejected(self):
        for path in ('/workdir/x.py','workdir/../x.py','workdir/a\\b.py','other/x.py'):
            with self.subTest(path=path),self.assertRaises(ValueError):self.parse([(path,b'x',tarfile.REGTYPE)])

    def test_links_and_devices_never_selected(self):
        for kind in (tarfile.SYMTYPE,tarfile.LNKTYPE,tarfile.CHRTYPE,tarfile.FIFOTYPE):
            with self.subTest(kind=kind):
                result=self.parse([('workdir/x.py',b'',kind)])
                self.assertEqual(result['files'],[]);self.assertEqual(len(result['skipped']),1)

    def test_duplicates_rejected(self):
        with self.assertRaises(ValueError):self.parse([('workdir/x.py',b'x',tarfile.REGTYPE)]*2)

    def test_normalized_duplicate_paths_rejected(self):
        with self.assertRaises(ValueError):
            self.parse([('workdir/x.py',b'x',tarfile.REGTYPE),('workdir//x.py',b'y',tarfile.REGTYPE)])

    def test_total_archive_size_bounded(self):
        with mock.patch('cgbench.candidate_store.MAX_SOURCE_BYTES',1),self.assertRaises(ValueError):
            self.parse([('workdir/x.py',b'xx',tarfile.REGTYPE)])

    def test_non_candidates_and_nested_files_not_executed(self):
        result=self.parse([('workdir/verify.py',b'x',tarfile.REGTYPE),('workdir/.done',b'PASS',tarfile.REGTYPE),
                           ('workdir/sub/a.py',b'x',tarfile.REGTYPE)])
        self.assertEqual(result['files'],[])

    def test_content_addressed_deduplication(self):
        result=self.parse([('workdir/a.py',b'x',tarfile.REGTYPE),('workdir/b.py',b'x',tarfile.REGTYPE)])
        self.assertEqual(result['files'][0]['artifact'],result['files'][1]['artifact'])

    def test_binary_source_preserved_even_when_later_rejected_as_non_utf8(self):
        raw=b'# coding: latin-1\n#\xe9\np=lambda g:g\n'
        result=self.parse([('workdir/Final.py',raw,tarfile.REGTYPE)])
        self.assertEqual(result['files'][0]['sha256'],hashlib.sha256(raw).hexdigest())

    def test_retained_source_quota_is_explicit(self):
        with mock.patch('cgbench.candidate_store.MAX_STORED_BYTES',1),self.assertRaises(ValueError):
            self.parse([('workdir/x.py',b'xx',tarfile.REGTYPE)])

    def test_binary_transport_output_limit(self):
        with self.assertRaises(ValueError):bounded_command([sys.executable,'-c',"print('x'*10000)"],limit=100)

    def test_binary_transport_timeout(self):
        with self.assertRaises(TimeoutError):bounded_command([sys.executable,'-c','import time;time.sleep(5)'],timeout=.1)


class TestIndependentComparison(unittest.IsolatedAsyncioTestCase):
    async def check_result(self,stdout,code=0,source=b'p=lambda g:g\n',failure=None,status=None):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);digest=hashlib.sha256(source).hexdigest();relative='candidates/'+digest+'.py'
            atomic_bytes(folder/relative,source)
            candidate={'file':'Final.py','bytes':len(source),'sha256':digest,'artifact':relative}
            judge=ExternalJudge({},folder,allow_untrusted=True)
            examples=[{'input':[[1]],'output':[[1]]}]
            def command(*args,**kwargs):
                if failure:raise failure
                return code,stdout.encode(),b'',({'started':True,'finished':True} if status is None else status)
            with mock.patch('cgbench.external_judge.image_facts',return_value=('sha256:fixed',frozenset(sys.stdlib_module_names))), \
                 mock.patch('cgbench.external_judge.task_examples',return_value=(examples,{'data_sha256':'dataset'})), \
                 mock.patch('cgbench.external_judge.bounded_command',return_value=(0,b'',b'')), \
                 mock.patch('cgbench.external_judge.run_worker',side_effect=command):
                result=await judge.verify(candidate)
                self.assertTrue((folder/'external_verification.json').exists())
                return result

    async def test_grid_comparison_is_authority(self):
        result=await self.check_result('[0, [[1]], ""]\n')
        self.assertTrue(result['passed']);self.assertEqual(result['cases_passed'],1)

    async def test_exit_zero_without_results_is_not_success(self):
        result=await self.check_result('')
        self.assertFalse(result['passed']);self.assertEqual(result['solution_status'],'invalid')

    async def test_printing_pass_is_not_success(self):
        self.assertFalse((await self.check_result('PASS\n'))['passed'])

    async def test_wrong_output_is_invalid(self):
        self.assertFalse((await self.check_result('[0, [[2]]]\n'))['passed'])

    async def test_extra_or_missing_rows_rejected(self):
        for text in ('[0,[[1]]]\n[0,[[1]]]\n',''):
            self.assertFalse((await self.check_result(text))['passed'])

    async def test_protocol_and_shape_checks(self):
        for text in ('{"passed":true}\n','[true,[[1]]]\n','[0,[1]]\n','[1,[[1]]]\n'):
            with self.subTest(text=text):self.assertFalse((await self.check_result(text))['passed'])

    async def test_infrastructure_exit_is_not_invalid_solution(self):
        result=await self.check_result('',code=125)
        self.assertTrue(result['evaluation_error']);self.assertEqual(result['solution_status'],'not_evaluated')

    async def test_verification_timeout_is_explicit_error(self):
        self.assertTrue((await self.check_result('',failure=TimeoutError('deadline')))['evaluation_error'])

    async def test_non_utf8_and_third_party_rejected_without_execution(self):
        for source in (b'\xff',b'import numpy\np=lambda g:g'):
            result=await self.check_result('',source=source,
                status={'started':True,'finished':True,'rule_violations':['target interpreter rule violation']})
            self.assertFalse(result['passed']);self.assertIn('violations',result)

    def test_worker_has_no_answers_and_no_agent_runtime_mount(self):
        cmd=worker_command('test','sha256:fixed',Path('/trusted/hash.py'))
        text=' '.join(cmd)
        self.assertIn('--network none',text);self.assertIn('--read-only',cmd);self.assertIn('--user',cmd)
        self.assertIn('--cap-drop ALL',text);self.assertIn('no-new-privileges',text)
        self.assertNotIn('data.json',text);self.assertNotIn('docker.sock',text);self.assertNotIn('source=/workspace/workdir',text)


class TestUnifiedPolicy(unittest.TestCase):
    def test_deepseek_switch_and_max_are_owned_by_one_policy(self):
        for value in (None,False,{}, {'type':'disabled'},{'type':'adaptive','budget_tokens':1}):
            out=apply_param_policy({'thinking':value,'reasoning_effort':'low'},model='deepseek-flash',protocol='anthropic')
            self.assertEqual(out['thinking'],{'type':'enabled'});self.assertEqual(out['output_config']['effort'],'max')
            self.assertNotIn('reasoning_effort',out)

    def test_responses_keeps_siblings_and_pins_highest(self):
        for model in ('deepseek-flash','glm-5.3-flash','qwen3.8-flash','openai/gpt-5.6-luna'):
            out=apply_param_policy({'reasoning':{'effort':'none','summary':'auto'}},model=model,protocol='openai-responses')
            self.assertEqual(out['reasoning'],{'effort':'max','summary':'auto'});self.assertNotIn('thinking',out)

    def test_chat_policy_is_not_supported(self):
        with self.assertRaises(ValueError):apply_param_policy({},model='deepseek-flash',protocol='openai-chat')


class TestUnsupportedRoute(unittest.IsolatedAsyncioTestCase):
    async def test_chat_rejected_locally_and_trial_locked(self):
        from cgbench.bridge_proxy import BridgeProxy
        from cgbench.recorder import TrialRecorder
        proxy=BridgeProxy(backend_url='http://never-called',api_key='local',model_name='deepseek-flash')
        proxy.new_trial('t',max_output_tokens=100,recorder=TrialRecorder(framework='test',trial_id='t'))
        try:
            await proxy.start()
            with mock.patch.object(proxy,'_forward',new=mock.AsyncMock()) as forward:
                async with ClientSession() as client:
                    async with client.post(f'http://127.0.0.1:{proxy._port}/openai/v1/chat/completions',
                        headers={'Authorization':'Bearer trial-t'},json={'messages':[]}) as reply:
                        self.assertEqual(reply.status,410)
                forward.assert_not_called()
            self.assertEqual(proxy._trials['t'].control.get()['reason'],'unsupported_protocol')
        finally:await proxy.close()


class TestTrustedSampling(unittest.IsolatedAsyncioTestCase):
    async def test_temporary_store_keeps_deleted_winner_without_publishing_sources(self):
        from cgbench.candidate_store import capture
        from cgbench.environments import _docker_post_run_hook_impl
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);out=base/'results';out.mkdir()
            raw='# 中文\r\np=lambda g:g\r\n'.encode('utf8')
            with tempfile.TemporaryDirectory(dir=base) as temporary:
                store=Path(temporary)
                async def verify(candidate):
                    self.assertEqual((store/candidate['artifact']).read_bytes(),raw)
                    return {'passed':True}
                env=types.SimpleNamespace(candidate_store_dir=store,_container_id='test-container',
                    external_judge=types.SimpleNamespace(verify=verify),
                    freeze=mock.AsyncMock(return_value={'ok':True}))
                first=archive([('workdir/old.py',raw,tarfile.REGTYPE)])
                with mock.patch('cgbench.candidate_store.bounded_command',return_value=(0,first,b'')):
                    sampler=ProgressSampler(env,'/workspace',interval=1,artifact_dir=out)
                    await sampler.sample_if_due(1)
                point=sampler.points[0]
                self.assertEqual(point['solution_chars'],len(raw.decode('utf8')))
                self.assertFalse((out/'samples').exists())
                self.assertFalse((out/'candidates').exists())
                # The live agent deleted its only passing source. Runtime
                # historical salvage must still recover the exact bytes.
                empty=archive([])
                with mock.patch('cgbench.candidate_store.bounded_command',return_value=(0,empty,b'')), \
                     mock.patch('cgbench.environments._task_host_out',return_value=out):
                    result=json.loads(await _docker_post_run_hook_impl(env,
                        types.SimpleNamespace(output='',metrics={}),
                        types.SimpleNamespace(metadata={}),out))
                self.assertTrue(result['passed'],result)
                self.assertEqual(result['selected_artifact'],'Final.py')
                self.assertEqual((out/'Final.py').read_bytes(),raw)
                self.assertTrue((out/'workdir.tar.gz').exists())
                selection=json.loads((out/'selection_manifest.json').read_text())
                self.assertEqual(selection['n_historical'],1)
                self.assertNotIn('artifact',selection['files'][0])
            self.assertFalse(store.exists())
            from cgbench.artifacts import atomic_json
            from analysis.progress import analyze_progress
            atomic_json(out/'progress_curve.json',{'points':sampler.points})
            restored=analyze_progress(out)['points'][0]
            self.assertEqual(restored['artifact_integrity'],'omitted_by_policy')
            self.assertEqual(restored['best_so_far_solution_chars'],len(raw.decode('utf8')))

    async def test_bad_candidate_saved_and_old_version_remains_after_live_change(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);contents=[b'p=lambda g:g',b'bad syntax'];seen=[]
            async def capture(env,root,**kwargs):
                files=[]
                for i,data in enumerate(contents):
                    digest=hashlib.sha256(data).hexdigest();relative='candidates/'+digest+'.py'
                    atomic_bytes(root/relative,data);files.append({'file':str(i)+'.py','bytes':len(data),'sha256':digest,'artifact':relative})
                return {'files':files,'skipped':[],'started_at':1,'finished_at':2}
            async def verify(candidate):
                seen.append((folder/candidate['artifact']).read_bytes())
                return {'passed':candidate['file']=='0.py'}
            env=types.SimpleNamespace(external_judge=types.SimpleNamespace(verify=verify))
            sampler=ProgressSampler(env,'/workspace',interval=100,artifact_dir=folder)
            with mock.patch('cgbench.progress.capture',new=capture):
                snapshot=await sampler.capture_if_due(100)
                contents[0]=b'new live version'
                await sampler.verify_snapshot(snapshot)
            self.assertIn(b'p=lambda g:g',seen)
            self.assertEqual(len(list((folder/'candidates').glob('*.py'))),2)
            point=sampler.points[0];self.assertTrue(point['all_sources_available_during_verification'])
            self.assertNotIn('candidate_manifest',point)
            self.assertNotIn('best_artifact',point)
            self.assertEqual(point['solution_chars'],len(b'p=lambda g:g'))
            self.assertFalse((folder/'samples').exists())

    async def test_busy_points_and_cancelled_validation_remain_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);started=asyncio.Event();release=asyncio.Event()
            async def verify(candidate):started.set();await release.wait();return {'passed':True}
            async def capture(*args,**kwargs):return {'files':[{'file':'v.py','bytes':1,'sha256':'x','artifact':'candidates/x.py'}],
                'skipped':[],'started_at':1,'finished_at':2}
            env=types.SimpleNamespace(external_judge=types.SimpleNamespace(verify=verify))
            sampler=ProgressSampler(env,'/workspace',interval=100,artifact_dir=folder)
            with mock.patch('cgbench.progress.capture',new=capture):
                pending=asyncio.create_task(sampler.sample_if_due(100));await started.wait()
                await sampler.sample_if_due(200);self.assertEqual(sampler.points[1]['observation_status'],'skipped_sampler_busy')
                await sampler.stop();await pending
            self.assertEqual(sampler.points[0]['observation_status'],'cancelled_at_run_end')


class TestContainerStartObservation(unittest.IsolatedAsyncioTestCase):
    async def test_lost_start_client_result_does_not_replay_container_creation(self):
        from cgbench.environments import DockerEnv,ExecResult
        identity='a'*64
        env=DockerEnv(image='test-only',working_dir='/workspace',volumes={})
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=mock.AsyncMock(
                    return_value=ExecResult(-1,'','client wait',timed_out=True))) as launch, \
                 mock.patch('cgbench.candidate_store.bounded_command',return_value=(0,json.dumps([
                     {'Id':identity,'State':{'Running':True}}]).encode(),b'')):
                await env.start()
                self.assertEqual(launch.await_count,1)
                self.assertEqual(env._container_id,identity);self.assertTrue(env._started)
                self.assertEqual(env.exec_observations[0]['kind'],'container_start')
        finally:env._executor.shutdown(wait=False,cancel_futures=True)


class TestWorkerStartupStatus(unittest.IsolatedAsyncioTestCase):
    async def test_missing_status_is_evaluation_error(self):
        result=await TestIndependentComparison().check_result('[0, [[1]], ""]\n',status={})
        self.assertTrue(result.get('evaluation_error'))
        self.assertEqual(result['solution_status'],'not_evaluated')

    async def test_status_error_is_evaluation_error(self):
        result=await TestIndependentComparison().check_result(
            '',status={'started':True,'error':'PermissionError: nope'})
        self.assertTrue(result.get('evaluation_error'))
        self.assertEqual(result['solution_status'],'not_evaluated')

    async def test_unfinished_status_is_evaluation_error(self):
        result=await TestIndependentComparison().check_result(
            '[0, [[1]], ""]\n',status={'started':True})
        self.assertTrue(result.get('evaluation_error'))
        self.assertEqual(result['solution_status'],'not_evaluated')


class TestUntrustedJudge(unittest.IsolatedAsyncioTestCase):
    async def test_untrusted_judge_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);source=b'p=lambda g:g\n';digest=hashlib.sha256(source).hexdigest()
            relative='candidates/'+digest+'.py';atomic_bytes(folder/relative,source,mode=0o644)
            candidate={'file':'Final.py','bytes':len(source),'sha256':digest,'artifact':relative}
            judge=ExternalJudge({},folder)
            with mock.patch('cgbench.external_judge.image_facts',return_value=('sha256:fixed',frozenset(sys.stdlib_module_names))), \
                 mock.patch('cgbench.external_judge.run_worker') as worker:
                result=await judge.verify(candidate)
            self.assertTrue(result.get('evaluation_error'))
            self.assertIn('trusted startup snapshot',result.get('error',''))
            worker.assert_not_called()


class TestWorkerFilesAndModes(unittest.TestCase):
    def test_atomic_bytes_opt_in_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'x.py'
            atomic_bytes(path,b'p=lambda g:g\n',mode=0o644)
            if os.name=='posix':
                self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o644)

    def test_worker_command_mounts_status_and_trusted_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            exchange=Path(directory); inputs=exchange/'inputs.jsonl'; inputs.write_bytes(b'')
            worker=exchange/'judge_worker.py'; worker.write_bytes(b'')
            command=worker_command('n','sha256:x',Path('/trusted/candidate.py'),
                                   exchange=exchange,inputs=inputs,worker_path=worker)
            text=' '.join(command)
            self.assertIn('source=%s' % worker.resolve(),text)
            self.assertIn('/exchange/status.json',text)
            self.assertIn('--user 65534:65534',text)
            self.assertNotIn('--privileged',text)

    def test_worker_command_resolves_relative_mount_sources(self):
        worker=Path('rel-worker.py');source=Path('rel-candidate.py')
        exchange=Path('rel-exchange');inputs=exchange/'inputs.jsonl'
        command=worker_command('n','sha256:x',source,exchange=exchange,
                               inputs=inputs,worker_path=worker)
        text=' '.join(command)
        self.assertIn('source=%s' % worker.resolve(),text)
        self.assertIn('source=%s' % source.resolve(),text)
        self.assertIn('source=%s' % exchange.resolve(),text)
        self.assertIn('source=%s' % inputs.resolve(),text)


class TestDockerCapabilities(unittest.IsolatedAsyncioTestCase):
    async def test_start_uses_caps_instead_of_privileged(self):
        from cgbench.environments import DockerEnv,ExecResult
        env=DockerEnv(image='test-only',working_dir='/workspace',volumes={},
                      cap_add=('NET_ADMIN','NET_RAW'),
                      security_opt=('no-new-privileges',))
        commands=[]
        async def fake(cmd,**kwargs):
            commands.append(list(cmd));return ExecResult(0,'a'*64,'')
        try:
            with mock.patch('cgbench.environments._run_subprocess',new=fake):
                await env.start()
        finally:
            env._executor.shutdown(wait=False,cancel_futures=True)
        cmd=commands[0]
        self.assertNotIn('--privileged',cmd)
        self.assertEqual(cmd[cmd.index('--cap-add')+1],'NET_ADMIN')
        self.assertIn('NET_RAW',cmd)
        self.assertEqual(cmd[cmd.index('--security-opt')+1],'no-new-privileges')

    def test_build_environment_does_not_set_privileged(self):
        from cgbench.environments import build_docker_environment
        env=build_docker_environment({},10,firewall=True)
        try:
            self.assertFalse(env._privileged)
            self.assertIn('NET_ADMIN',env._cap_add)
            self.assertIn('NET_RAW',env._cap_add)
            self.assertIn('no-new-privileges',env._security_opt)
        finally:
            env._executor.shutdown(wait=False,cancel_futures=True)
        disabled=build_docker_environment({},10,firewall=False)
        try:
            self.assertFalse(disabled._privileged)
            self.assertEqual(disabled._cap_add,())
            self.assertIn('no-new-privileges',disabled._security_opt)
        finally:
            disabled._executor.shutdown(wait=False,cancel_futures=True)


class TestTrustedSnapshot(unittest.TestCase):
    def test_prepare_freezes_examples_prompt_and_manifest(self):
        from cgbench import dataset,trusted_assets
        record=dataset.load_dataset('base')[0]
        args=types.SimpleNamespace(target_level='hard',sample_interval=20000,docker_memory='2g')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with mock.patch('cgbench.external_judge.image_facts',return_value=('sha256:fixed',frozenset(sys.stdlib_module_names))), \
                 mock.patch('cgbench.external_judge.task_examples',return_value=([{'input':[[1]],'output':[[1]]}],{})):
                snapshot=trusted_assets.prepare([record],root,args)
            task=snapshot.get(record)
            self.assertIsNotNone(task)
            self.assertGreater(len(task.examples),0)
            self.assertEqual(task.changed_sources(),[])
            self.assertTrue(snapshot.manifest_path.is_file())
            self.assertTrue(snapshot.prompt_sha256)
            self.assertTrue((root/'trusted_judge'/'judge_worker.py').is_file())

    def test_changed_sources_detects_edit(self):
        from cgbench.trusted_assets import TrustedTask
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'gen.py'; source.write_bytes(b'original')
            task=TrustedTask(record={},examples=[],metadata={},
                source_paths={'generator':str(source)},
                source_hashes={'generator':hashlib.sha256(b'original').hexdigest()},
                prompt_sha256='',rules_path=Path('/dev/null'),worker_path=Path('/dev/null'),
                rules_sha256='',worker_sha256='')
            self.assertEqual(task.changed_sources(),[])
            source.write_bytes(b'changed')
            self.assertEqual(task.changed_sources(),['generator'])
