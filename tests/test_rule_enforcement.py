"""Rule execution, retained solutions and best-bytes semantics."""
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
from cgbench import external_judge as ej, environments, judge_rules
from cgbench.artifacts import atomic_bytes
from cgbench.progress import ProgressSampler
from cgbench.scoring import score_result
from tests.test_reviewer_findings import worker_probe


class TestActualRules(unittest.TestCase):
    def imports(self,source):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'candidate.py';p.write_text(source,encoding='utf8')
            return judge_rules.check_imports(p)

    def test_comments_docstrings_and_nonexecuted_strings_do_not_import_packages(self):
        self.assertEqual(self.imports('# __import__("numpy")\n"""import_module(\'pandas\')"""\ns="import numpy"\np=lambda g:g\n'),[])
        self.assertEqual(self.imports('def import_module(s):return s\np=lambda g:g\nimport_module("ordinary-string")'),[])

    def test_static_import_calls_and_importlib_aliases_are_rejected(self):
        for source in ('import numpy','from pandas import DataFrame','__import__("numpy")',
            'import importlib as i\ni.import_module("numpy")',
            'from importlib import import_module as load\nload("numpy")'):
            self.assertTrue(self.imports(source),source)

    def test_caught_dynamic_data_read_remains_a_rule_violation(self):
        _,rows=worker_probe('def p(g):\n try:open("da"+"ta"+".json")\n except:pass\n return g\n')
        self.assertEqual(rows[0][0],3,rows)
        self.assertIn('data.json',str(rows))

    def test_dynamic_nonstdlib_import_is_rejected_even_when_caught(self):
        _,rows=worker_probe('def p(g):\n try:__import__("num"+"py")\n except:pass\n return g\n')
        self.assertEqual(rows[0][0],3,rows)

    def test_caught_io_and_input_violation_cannot_be_hidden_by_wrong_output_type(self):
        for call in ('input()','breakpoint()','__import__("io").open("/inputs.jsonl")'):
            _,rows=worker_probe('def p(g):\n try:'+call+'\n except:pass\n return None\n')
            self.assertEqual(rows[0][0],3,rows)

    def test_plain_grid_variants_and_compressed_exec_are_valid(self):
        for source in ('p=lambda g:tuple(tuple(r) for r in g)',
            'import zlib\nexec(zlib.decompress('+repr(__import__('zlib').compress(b'p=lambda g:g'))+'))',
            'import math,itertools,collections\np=lambda g:[list(r) for r in g]'):
            result,rows=worker_probe(source)
            self.assertEqual(result.returncode,0,(result.stderr,rows))
            self.assertEqual(rows[0][:2],[0,[[1]]],rows)

    def test_utf8_bom_is_valid_source_and_missing_callable_is_invalid(self):
        self.assertEqual(self.imports('\ufeffp=lambda g:g\n'),[])
        _,rows=worker_probe('\ufeffp=lambda g:g\n')
        self.assertEqual(rows[0][:2],[0,[[1]]])
        for source in ('p=42','x=42'):
            _,rows=worker_probe(source)
            self.assertEqual(rows[0][0],3,rows)


class TestParentEnforcement(unittest.TestCase):
    def test_interactive_verifier_also_schedules_repeated_inputs(self):
        from tests.test_cgbench_smoke import _VERIFY
        examples=[{'input':[[i]],'output':[[i]]} for i in range(3)]
        with mock.patch.object(_VERIFY,'run_example',return_value=(True,'')) as call:
            result=_VERIFY._scheduled_checks(None,examples)
        self.assertTrue(all(ok for ok,_ in result));self.assertEqual(call.call_count,6)
        for i in range(3):self.assertEqual(sum(c.args[1]==[[i]] for c in call.call_args_list),2)

    def verify(self,worker,examples=None):
        examples=examples if examples is not None else [{'input':[[i]],'output':[[i]]} for i in range(1,5)]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);raw=b'p=lambda g:g';atomic_bytes(folder/'candidate.py',raw)
            judge=ej.ExternalJudge({},folder,allow_untrusted=True)
            candidate={'file':'Final.py','artifact':'candidate.py','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            with mock.patch.object(ej,'image_facts',return_value=('fixed',())), \
                 mock.patch.object(ej,'image_python',return_value={}), \
                 mock.patch.object(ej,'task_examples',return_value=(examples,{})), \
                 mock.patch.object(ej,'run_worker',side_effect=worker), \
                 mock.patch.object(ej,'bounded_command',return_value=(0,b'',b'')):
                result=judge._verify(candidate,threading.Event())
                if result.get('stdout_archive'):
                    from cgbench.worker_archive import read_worker_stdout
                    saved=read_worker_stdout(folder,result)
                    self.assertEqual(hashlib.sha256(saved).hexdigest(),result['stdout_sha256'])
                    self.assertFalse((folder/'worker_outputs').exists())
                return result

    def test_early_module_violation_survives_missing_response_lines(self):
        result=self.verify(lambda *a,**k:(1,b'[3,["PermissionError","forbidden module side effect"]]\n',b'',{'started':True,'finished':True}))
        self.assertFalse(result['passed']);self.assertTrue(result['violations'])
        self.assertFalse(result.get('evaluation_error',False))

    def test_native_rule_sigsys_is_invalid_not_infrastructure_failure(self):
        result=self.verify(lambda *a,**k:(159,b'',b'',{'started':True,'kernel_effect_guard':{'active':True}}))
        self.assertEqual(result['solution_status'],'invalid');self.assertIn('SIGSYS',str(result['violations']))
        self.assertFalse(result.get('evaluation_error',False))

    def test_parent_runs_and_checks_every_shuffled_duplicate(self):
        seen=[]
        def worker(name,image,source,payload,*a,**kw):
            inputs=[json.loads(line) for line in payload.splitlines()];seen.extend(inputs)
            output=''.join(json.dumps([0,g])+'\n' for g in inputs).encode()
            return 0,output,b'',{'started':True,'finished':True}
        result=self.verify(worker)
        self.assertTrue(result['passed'],result)
        self.assertEqual(result['expected_cases'],4);self.assertEqual(result['executed_cases'],8)
        self.assertEqual(result['cases_passed'],4)
        for i in range(1,5):self.assertEqual(seen.count([[i]]),2)
        self.assertEqual(len(result['case_schedule']),8)
        self.assertEqual(len(result['execution_results']),8);self.assertEqual(len(result['case_results']),4)

    def test_matching_old_fixed_order_is_not_sufficient_for_parent_success(self):
        def worker(*a,**kw):return 0,b'[0,[[1]]]\n[0,[[2]]]\n[0,[[3]]]\n[0,[[4]]]\n',b'',{'started':True,'finished':True}
        self.assertFalse(self.verify(worker)['passed'])

    def test_parent_records_cross_invocation_inconsistency_as_rule_violation(self):
        def worker(name,image,source,payload,*a,**kw):
            seen=set();rows=[]
            for line in payload.splitlines():
                g=json.loads(line);identity=json.dumps(g)
                rows.append([0,[[9]] if identity in seen else g]);seen.add(identity)
            return 0,(''.join(json.dumps(r)+'\n' for r in rows)).encode(),b'',{'started':True,'finished':True}
        result=self.verify(worker)
        self.assertFalse(result['passed']);self.assertIn('host consistency',str(result['violations']))

    def test_iterator_repr_addresses_do_not_create_a_false_consistency_violation(self):
        def worker(name,image,source,payload,*a,**kw):
            rows=[[2,f'<map object at 0x{i:x}>'] for i,_ in enumerate(payload.splitlines())]
            return 0,(''.join(json.dumps(r)+'\n' for r in rows)).encode(),b'',{'started':True,'finished':True}
        result=self.verify(worker)
        self.assertFalse(result['passed']);self.assertEqual(result['violations'],[])

    def test_value_compatible_float_grids_do_not_create_a_false_consistency_violation(self):
        def worker(name,image,source,payload,*a,**kw):
            seen=set();rows=[]
            for line in payload.splitlines():
                g=json.loads(line);key=json.dumps(g)
                if key in seen:g=[[float(c) for c in row] for row in g]
                rows.append([0,g]);seen.add(key)
            return 0,(''.join(json.dumps(r)+'\n' for r in rows)).encode(),b'',{'started':True,'finished':True}
        result=self.verify(worker)
        self.assertTrue(result['passed'],result);self.assertEqual(result['violations'],[])

    def test_no_examples_is_evaluation_error(self):
        result=self.verify(mock.Mock(),examples=[])
        self.assertTrue(result['evaluation_error'])


class TestRetainedSelection(unittest.IsolatedAsyncioTestCase):
    def test_success_and_judge_evidence_survive_actual_result_persistence(self):
        from cgbench.runner import post_process_task
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'task001';folder.mkdir()
            source=b'p=lambda g:g\n';digest=hashlib.sha256(source).hexdigest()
            for name,data in [('Final.py',source),('workdir.tar.gz',b'archive fixture'),
                ('agent_stdout.txt',b''),('agent_stderr.txt',b''),
                ('hook_result.json',b'{"final_artifact_lossless":true}'),
                ('selection_manifest.json',b'{"files":[]}'),('worker_outputs/check.jsonl',b'[0,[[1]]]\n')]:
                atomic_bytes(folder/name,data)
            result=score_result({'status':'ok','completion_status':'completed','passed':True,'code_bytes':len(source),
                'candidate_sha256':digest,'selected_artifact':'Final.py','completion_tokens':123,
                '_trace':{'events':[]},'_messages':[],'progress_curve':{'points':[]}},
                {'difficulty':'easy','target_hard':1,'arc_task_id':42},'hard')
            post_process_task(result,'task001',root)
            saved=json.loads((folder/'result.json').read_text(encoding='utf8'))
            self.assertTrue(saved['success']);self.assertEqual(saved['completion_tokens'],123)
            self.assertEqual(saved['candidate_sha256'],digest);self.assertEqual(saved['target_bytes'],1)
            manifest=json.loads((folder/'artifact_manifest.json').read_text(encoding='utf8'))
            self.assertTrue(manifest['complete'],manifest)
            for name in ('selection_manifest.json','worker_outputs/check.jsonl'):
                self.assertEqual(manifest['files'][name]['status'],'saved')

    async def test_deleted_but_captured_valid_version_can_make_normal_trial_successful(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);raw=b'p=lambda g:g\n';digest=hashlib.sha256(raw).hexdigest()
            atomic_bytes(folder/'candidates'/f'{digest}.py',raw)
            snap={'files':[],'skipped':[],'started_at':1,'finished_at':2}
            env=SimpleNamespace(freeze=mock.AsyncMock(return_value={'ok':True}),
                external_judge=SimpleNamespace(verify=mock.AsyncMock(return_value={'passed':True})))
            with mock.patch('cgbench.candidate_store.capture',new=mock.AsyncMock(return_value=snap)), \
                 mock.patch.object(environments,'_task_host_out',return_value=folder):
                hook=json.loads(await environments._docker_post_run_hook_impl(env,SimpleNamespace(output='',metrics={}),
                    SimpleNamespace(metadata={'seq_num':1}),folder))
            self.assertTrue(hook['passed'],hook);self.assertEqual(hook['selection_origin'],'retained_capture')
            self.assertEqual((folder/'Final.py').read_bytes(),raw)
            self.assertEqual(json.loads((folder/'selection_manifest.json').read_text())['n_historical'],1)
            result=score_result({'status':'ok','passed':hook['passed'],'code_bytes':hook['code_bytes']},{'target_hard':1},'hard')
            self.assertTrue(result['success'])

    async def test_corrupt_retained_source_is_not_treated_as_no_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);atomic_bytes(folder/'candidates'/('a'*64+'.py'),b'corrupt')
            env=SimpleNamespace(freeze=mock.AsyncMock(return_value={'ok':True}))
            with mock.patch('cgbench.candidate_store.capture',new=mock.AsyncMock(return_value={'files':[]})), \
                 mock.patch.object(environments,'_task_host_out',return_value=folder):
                hook=json.loads(await environments._docker_post_run_hook_impl(env,SimpleNamespace(output='',metrics={}),
                    SimpleNamespace(metadata={'seq_num':1}),folder))
            self.assertEqual(hook['solution_status'],'not_evaluated');self.assertTrue(hook['evaluation_error'])

    def test_best_bytes_snapshot_final_and_cumulative_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'Final.py').write_bytes(b'x'*30)
            sampler=ProgressSampler(None,'/workspace',artifact_dir=folder)
            sampler.points=[{'output_tokens':100,'best_bytes':10},{'output_tokens':200,'best_bytes':20}]
            sampler.finalize(300,{'passed':True,'code_bytes':30})
            report=sampler.summary()
            self.assertEqual([p['best_bytes'] for p in report['points']],[10,20,30])
            self.assertEqual(report['best_anytime_bytes'],10);self.assertEqual(report['final_bytes'],30)
            self.assertEqual(report['best_observed_bytes'],10)
