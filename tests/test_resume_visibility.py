"""Resume observations must be visible without treating a resumed CLI as PASS."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from cgbench.claude_resume import recovery_summary, summarize_recovery_events
from cgbench.reporting import _result_icon, _aggregate_results, print_summary, save_summary, print_header


def events(count=0,exhausted=False,interrupted=False):
    rows=[{'event':'session_started','max_resumes':3}]
    for attempt in range(count):
        rows.extend([{'event':'attempt_finished','attempt':attempt,'returncode':1,'output_limit':True},
                     {'event':'resume_requested','attempt':attempt+1}])
    if not interrupted:
        rows.append({'event':'attempt_finished','attempt':count,'returncode':1 if exhausted else 0})
    if exhausted:rows.append({'event':'recovery_exhausted','attempt':count})
    return rows


class TestResumeVisibility(unittest.TestCase):
    def test_structured_parser_ignores_human_lines_and_counts_requests(self):
        raw='\n'.join('[cgbench-cc-resume] '+json.dumps(e) for e in events(1))
        info=recovery_summary(raw+'\n[CC+GLM RESUME] 1/3: same session\n')
        self.assertEqual(info['resumes'],1)
        self.assertEqual(info['max_resumes'],3)
        self.assertEqual(info['outcome'],'completed_after_resume')
        self.assertFalse(info['exhausted'])

    def test_interrupted_third_resume_is_not_mislabeled_exhausted(self):
        info=summarize_recovery_events(events(3,interrupted=True))
        self.assertEqual(info['resumes'],3)
        self.assertFalse(info['exhausted'])
        self.assertEqual(info['outcome'],'interrupted_during_resume')

    def test_unused_and_exhausted_are_explicit_in_task_status(self):
        for count,exhausted,word in [(0,False,'not_used'),(3,True,'exhausted')]:
            text=_result_icon({'completion_status':'incomplete','end_reason':'agent_exit_nonzero',
                'cli_recovery':summarize_recovery_events(events(count,exhausted))})
            self.assertIn('INCOMPLETE',text)
            self.assertIn(f'resume={count}/3',text)
            self.assertIn(word,text)

    def test_old_result_events_still_show_limit_and_exhaustion(self):
        old={'adapter':'cc_same_session_output_limit','events':events(3,True),'resumes':3}
        text=_result_icon({'status':'error','cli_recovery':old})
        self.assertIn('resume=3/3',text);self.assertIn('exhausted',text)

    def test_aggregate_console_and_saved_summary_agree(self):
        results=[{'status':'ok','completion_status':'completed','passed':False,'run_label':'task001',
                  'cli_recovery':summarize_recovery_events(events(1))},
                 {'status':'error','completion_status':'incomplete','end_reason':'agent_exit_nonzero',
                  'run_label':'task002','cli_recovery':summarize_recovery_events(events(3,True))},
                 {'status':'ok','completion_status':'completed','passed':False,'cli_recovery':{}}]
        expected={'tasks_with_recovery_records':2,'tasks_with_resume':2,'total_resumes':4,'exhausted_tasks':1}
        self.assertEqual(_aggregate_results(results)['cli_recovery'],expected)
        console=io.StringIO()
        args=SimpleNamespace(dataset='base',agent='claude-code',model='glm-5.3-flash',api_url='http://local',
            timeout=10,parallel=1,repeat=1,max_output_tokens=100,sample_interval=0)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(console):
            print_summary(results,1)
            save_summary(results,args,1,Path(tmp))
            saved=json.loads(next(Path(tmp).glob('summary_*.json')).read_text(encoding='utf8'))
        self.assertEqual(saved['cli_recovery'],expected)
        self.assertIn('2 tasks, 4 extra resumes, 1 exhausted',console.getvalue())
        self.assertIn('task002: CC+GLM resume=3/3, exhausted',console.getvalue())
        self.assertEqual(saved['passed'],0)  # CLI recovery does not establish solution validity.

    def test_header_exposes_configured_limit(self):
        console=io.StringIO()
        with contextlib.redirect_stdout(console):print_header('claude-code','glm-5.3-flash','http://local',1,10)
        self.assertIn('CC+GLM resume: up to 3 extra CLI starts/task',console.getvalue())
