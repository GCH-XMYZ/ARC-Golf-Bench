"""Exercise a real Claude Code binary against a local-only truncation fixture.

No provider key or real model is used. CLI tools and external settings are disabled.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile
import uuid
from unittest import mock


def events(truncated):
    content = 'Continue solving.' if truncated else 'OK'
    kind = 'thinking' if truncated else 'text'
    block = {'type':kind,kind:''}
    stream = [
        {'type':'message_start','message':{'id':'msg_'+uuid.uuid4().hex,'type':'message',
            'role':'assistant','model':'glm-5.3-flash','content':[],
            'stop_reason':None,'stop_sequence':None,'usage':{'input_tokens':10,'output_tokens':0}}},
        {'type':'content_block_start','index':0,'content_block':block},
        {'type':'content_block_delta','index':0,'delta':{'type':kind+'_delta',kind:content}},
    ]
    if truncated:
        stream.append({'type':'content_block_delta','index':0,
                       'delta':{'type':'signature_delta','signature':'test-signature'}})
    stream += [
        {'type':'content_block_stop','index':0},
        {'type':'message_delta','delta':{'stop_reason':'max_tokens' if truncated else 'end_turn',
            'stop_sequence':None},'usage':{'output_tokens':128000 if truncated else 1}},
        {'type':'message_stop'},
    ]
    return ''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in stream)


async def main(args):
    from aiohttp import web
    from cgbench.bridge_proxy import BridgeProxy
    from cgbench.recorder import TrialRecorder
    from cgbench.runners import build_launch
    from cgbench.claude_resume import wrap_claude_command,recovery_events
    calls=[]
    async def backend(request):
        body=await request.json()
        calls.append({'model':body.get('model'),'max_tokens':body.get('max_tokens'),
            'thinking':body.get('thinking'),'output_config':body.get('output_config'),
            'message_roles':[m.get('role') for m in body.get('messages',[])],
            'last_message':body.get('messages',[])[-1:]})
        print(json.dumps({'fixture_request':len(calls),'truncated':len(calls)<=args.truncated_responses}),flush=True)
        return web.Response(text=events(len(calls)<=args.truncated_responses),content_type='text/event-stream')
    app=web.Application();app.router.add_post('/v1/messages',backend)
    server=web.AppRunner(app);await server.setup()
    site=web.TCPSite(server,'127.0.0.1',0);await site.start()
    port=site._server.sockets[0].getsockname()[1]
    proxy=BridgeProxy(backend_url=f'http://127.0.0.1:{port}',api_key='local-fixture',model_name='glm-5.3-flash')
    rec=TrialRecorder(framework='claude-code',trial_id='t')
    proxy.new_trial('t',max_output_tokens=args.cap,recorder=rec)
    await proxy.start()
    reports=[]
    try:
        with tempfile.TemporaryDirectory(prefix='cc-truncation-',ignore_cleanup_errors=True) as tmp:
            session=str(uuid.uuid4())
            with mock.patch('cgbench.runners.GLM_CC_TRUNCATION_RESUMES',0):
                cmd,extra=build_launch('claude-code',bridge_base_url=f'http://127.0.0.1:{proxy._port}',trial_token='trial-t',
                                     instruction='Reply with exactly OK. Do not use tools.',model_name='glm-5.3-flash')
            cmd[0]=str(args.cli.resolve())
            cmd=cmd[:-2]+['--tools','','--setting-sources','',*cmd[-2:]]
            if args.resume:
                cmd.remove('--no-session-persistence');cmd[1:1]=['--session-id',session]
            if args.wrapper:
                import sys
                cmd=wrap_claude_command(cmd,args.max_resumes,session_id=session)
                cmd[0]=sys.executable
            env={**os.environ,**extra,'HOME':tmp,'USERPROFILE':tmp,'CLAUDE_CONFIG_DIR':tmp,
                 'NO_PROXY':'127.0.0.1,localhost,::1','CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY':'1'}
            env.pop('SSLKEYLOGFILE',None)
            for attempt in range(args.max_resumes+1):
                start=asyncio.get_running_loop().time()
                process=await asyncio.create_subprocess_exec(*cmd,cwd=tmp,env=env,
                    stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
                try:out,err=await asyncio.wait_for(process.communicate(),90)
                except asyncio.TimeoutError:
                    process.kill();out,err=await process.communicate()
                report={'attempt':attempt,'returncode':process.returncode,
                    'elapsed_s':round(asyncio.get_running_loop().time()-start,3),
                    'stdout':out.decode('utf-8','replace')[-4000:],
                    'stderr':err.decode('utf-8','replace')[-2000:],'calls_after':len(calls)}
                reports.append(report);print(json.dumps(report,ensure_ascii=False),flush=True)
                if process.returncode==0 or not args.resume:break
                if 'output token maximum' not in report['stdout']+report['stderr']:break
                cmd=[str(args.cli.resolve()),'--print','--resume',session,'--output-format','text',
                    '--dangerously-skip-permissions','--tools','','--setting-sources','',
                    '--','Continue the same task from the current state. Reply with exactly OK.']
            session_files=[{'name':str(p.relative_to(tmp)),'bytes':p.stat().st_size}
                for p in Path(tmp).rglob('*.jsonl')]
        result={'truncated_responses':args.truncated_responses,'resume_enabled':args.resume,
                'production_wrapper':args.wrapper,
                'reports':reports,'calls':calls,'session_files':session_files,
                'total_usage':rec.trace()['total_usage'],
                'termination':proxy._trials['t'].control.get(),
                'recovery_events':recovery_events('\n'.join(r['stderr'] for r in reports))}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'calls':len(calls),'result_file':str(args.output)},ensure_ascii=False))
    finally:await proxy.close();await server.cleanup()


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cli',type=Path,required=True)
    p.add_argument('--truncated-responses',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--wrapper',action='store_true')
    p.add_argument('--max-resumes',type=int,default=3,
                   help='Diagnostic resume count when --wrapper/--resume is selected; production defaults to off')
    p.add_argument('--cap',type=int,default=3000000)
    p.add_argument('--output',type=Path,required=True)
    asyncio.run(main(p.parse_args()))
