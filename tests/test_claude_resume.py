"""Session continuity and narrow retry boundaries for CC output truncation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from cgbench.claude_resume import wrap_claude_command,recovery_events
from cgbench.runners import build_launch

CHILD = r'''
import json,pathlib,sys
path=pathlib.Path(sys.argv[1]);mode=sys.argv[2]
calls=path.read_text().splitlines() if path.exists() else []
with path.open('a') as stream:stream.write(json.dumps(sys.argv[3:])+'\n')
if mode=='auth':print('API Error: invalid API key');sys.exit(1)
if mode=='always' or not calls:
    print("API Error: Claude's response exceeded the 128000 output token maximum. To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.")
    sys.exit(1)
print('OK')
'''


class TestClaudeResume(unittest.TestCase):
    def run_child(self,mode,limit=2):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            folder=Path(tmp);script=folder/'child.py';script.write_text(CHILD,encoding='utf-8')
            log=folder/'calls.jsonl'
            raw=[sys.executable,str(script),str(log),mode,'--print','--no-session-persistence',
                 '--output-format','text','--','original task constraints']
            cmd=wrap_claude_command(raw,limit,session_id='test-session');cmd[0]=sys.executable
            result=subprocess.run(cmd,cwd=tmp,capture_output=True,timeout=10)
            calls=[json.loads(line)for line in log.read_text().splitlines()]
        return result,calls,recovery_events(result.stderr.decode())

    def test_output_limit_resumes_same_session_without_repeating_initial_prompt(self):
        result,calls,events=self.run_child('once')
        self.assertEqual(result.returncode,0)
        self.assertEqual(len(calls),2)
        self.assertIn('--session-id',calls[0]);self.assertIn('--resume',calls[1])
        self.assertIn('test-session',calls[0]);self.assertIn('test-session',calls[1])
        self.assertNotIn('--no-session-persistence',calls[0])
        self.assertEqual(calls[0][-1],'original task constraints')
        self.assertIn('saved state',calls[1][-1])
        self.assertEqual(sum(e['event']=='resume_requested'for e in events),1)
        self.assertTrue(result.stdout.endswith(b'OK\r\n')or result.stdout.endswith(b'OK\n'))

    def test_other_cli_errors_are_not_retried(self):
        result,calls,events=self.run_child('auth')
        self.assertEqual(result.returncode,1);self.assertEqual(len(calls),1)
        self.assertFalse(any(e['event']=='resume_requested'for e in events))

    def test_recovery_limit_preserves_nonzero_exit(self):
        result,calls,events=self.run_child('always',2)
        self.assertEqual(result.returncode,1);self.assertEqual(len(calls),3)
        self.assertEqual(events[-1]['event'],'recovery_exhausted')

    def test_only_cc_glm_uses_wrapper_and_effort_remains_max(self):
        for framework,model,wrapped in [('claude-code','glm-5.3-flash',True),
                ('claude-code','qwen3.8-flash',False),('codex','glm-5.3-flash',False)]:
            with mock.patch('cgbench.runners.GLM_CC_TRUNCATION_RESUMES',8):
                cmd,env=build_launch(framework,bridge_base_url='http://local',trial_token='trial-test',
                                     instruction='task',model_name=model)
            self.assertEqual(cmd[0]=='python',wrapped)
            if wrapped:self.assertEqual(env['CLAUDE_CODE_EFFORT_LEVEL'],'max')

    def test_default_three_resumes_and_explicit_zero_override(self):
        # Test actual config imports without depending on the caller's overrides.
        for value,expected in [(None,3),('0',0),('3',3)]:
            env=dict(os.environ)
            env.pop('CG_GLM_CC_TRUNCATION_RESUMES',None)
            if value is not None:env['CG_GLM_CC_TRUNCATION_RESUMES']=value
            result=subprocess.run([sys.executable,'-c',
                'from cgbench.config import GLM_CC_TRUNCATION_RESUMES; print(GLM_CC_TRUNCATION_RESUMES)'],
                env=env,capture_output=True,text=True,timeout=10,check=True)
            self.assertEqual(int(result.stdout.strip()),expected)
        with mock.patch('cgbench.runners.GLM_CC_TRUNCATION_RESUMES',3):
            cmd,env=build_launch('claude-code',bridge_base_url='http://local',trial_token='trial-test',
                                 instruction='task',model_name='glm-5.3-flash')
        self.assertEqual(cmd[0],'python')
        self.assertEqual(cmd[3],'3')
        self.assertNotIn('--no-session-persistence',cmd)
        self.assertEqual(env['CLAUDE_CODE_EFFORT_LEVEL'],'max')

    def test_three_resumes_are_global_for_the_trial(self):
        result,calls,events=self.run_child('always',3)
        self.assertEqual(result.returncode,1)
        self.assertEqual(len(calls),4)
        self.assertEqual([e['attempt'] for e in events if e['event']=='resume_requested'],[1,2,3])
        self.assertEqual(events[-1]['event'],'recovery_exhausted')
        self.assertEqual(events[-1]['attempt'],3)
        sessions=[call[call.index('--resume')+1] for call in calls[1:]]
        self.assertEqual(sessions,['test-session']*3)

    def test_zero_keeps_original_cli_without_persistence(self):
        with mock.patch('cgbench.runners.GLM_CC_TRUNCATION_RESUMES',0):
            cmd,_=build_launch('claude-code',bridge_base_url='http://local',trial_token='trial-test',
                               instruction='task',model_name='glm-5.3-flash')
        self.assertEqual(cmd[0],'claude')
        self.assertIn('--no-session-persistence',cmd)


if __name__=='__main__':unittest.main()
