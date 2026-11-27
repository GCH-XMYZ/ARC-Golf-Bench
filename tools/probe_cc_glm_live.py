"""Opt-in real GLM/Claude Code truncation experiment; credentials stay in env.

Each process runs one isolated CLI with tools/settings disabled. Research-only
patches pin the same output cap at both CLI and proxy without changing effort.
No outer resume wrapper or thinking budget is used. All API-visible reasoning
is retained; historical budget experiments are archived separately.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile
from unittest import mock

PROMPT = ('Find the last ten decimal digits of 7^(7^7). Derive and independently '
          'verify the modular arithmetic carefully, then give a concise final answer. '
          'Do not use tools.')
LONG_ANSWER = ('Print every integer from 1 through 1200 inclusive, in increasing order, '
               'exactly one integer per line. No headings, code fences, explanation or tools. '
               'This is a mechanical task; use minimal preliminary reasoning.')


async def run(args):
    from cgbench.bridge_proxy import BridgeProxy
    from cgbench.recorder import TrialRecorder
    from cgbench.runners import build_launch
    from cgbench.artifacts import atomic_json
    args.output.mkdir(parents=True, exist_ok=True)
    rec = TrialRecorder(framework='claude-code', trial_id='live', model_name='glm-5.3-flash',
                        artifact_dir=args.output)
    proxy = BridgeProxy(backend_url='https://open.bigmodel.cn/api/anthropic',
        api_key=os.environ['GLM_API_KEY'], model_name='glm-5.3-flash')
    proxy.new_trial('live', max_output_tokens=100000, recorder=rec, log_dir=args.output/'bridge_logs')
    await proxy.start()
    started = asyncio.get_running_loop().time()
    try:
        with tempfile.TemporaryDirectory(prefix='cc-glm-live-', ignore_cleanup_errors=True) as tmp:
            with mock.patch('cgbench.runners.GLM_CC_TRUNCATION_RESUMES', 0), \
                 mock.patch('cgbench.runners.DEFAULT_MAX_TOKENS', args.max_tokens):
                cmd, extra = build_launch('claude-code',
                    bridge_base_url=f'http://127.0.0.1:{proxy._port}', trial_token='trial-live',
                    instruction=LONG_ANSWER if args.scenario == 'answer' else PROMPT,
                    model_name='glm-5.3-flash')
            cmd[0] = str(args.cli.resolve())
            cmd = cmd[:-2] + ['--tools', '', '--setting-sources', '', *cmd[-2:]]
            env = {**os.environ, **extra, 'HOME':tmp, 'USERPROFILE':tmp,
                   'CLAUDE_CONFIG_DIR':tmp, 'NO_PROXY':'127.0.0.1,localhost,::1',
                   'CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY':'1', 'DISABLE_AUTOUPDATER':'1'}
            env.pop('GLM_API_KEY', None)
            env.pop('SSLKEYLOGFILE', None)
            timed_out = False
            with mock.patch('cgbench.param_policy.DEFAULT_MAX_TOKENS', args.max_tokens), \
                 mock.patch('cgbench.bridge_proxy.DEFAULT_MAX_TOKENS', args.max_tokens):
                proc = await asyncio.create_subprocess_exec(*cmd, cwd=tmp, env=env,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                try:
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), args.timeout)
                except asyncio.TimeoutError:
                    timed_out = True
                    proc.kill()
                    stdout, stderr = await proc.communicate()
                await proxy.close()
            atomic_json(args.output/'trace.json', rec.trace())
            atomic_json(args.output/'messages.json', rec.artifact_messages())
            (args.output/'stdout.txt').write_bytes(stdout)
            (args.output/'stderr.txt').write_bytes(stderr)
            version = await asyncio.create_subprocess_exec(str(args.cli.resolve()), '--version',
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env)
            version_out, _ = await version.communicate()
            result = {'cli':str(args.cli.resolve()), 'version':version_out.decode().strip(),
                'scenario':args.scenario,
                'max_tokens':args.max_tokens, 'thinking_budget_tokens':None, 'effort':'max',
                'outer_resume':False, 'returncode':proc.returncode, 'timed_out':timed_out,
                'elapsed_s':round(asyncio.get_running_loop().time()-started, 3),
                'total_usage':rec.trace()['total_usage'],
                'stops':[e.get('stop_reason') for e in rec.trace()['events'] if e['action']=='response']}
            atomic_json(args.output/'result.json', result)
            print(json.dumps(result), flush=True)
    finally:
        await proxy.close()


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    os.environ.pop('SSLKEYLOGFILE', None)
    os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, choices=(2048,4096,8192), required=True)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--scenario', choices=('thinking','answer'), default='thinking')
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
