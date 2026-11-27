"""Opt-in GLM parameter/behavior controls. Never saves credentials or reasoning.

python -m tools.investigate_glm_budget --output PATH --cases anthropic_low native_low
"""
import argparse
import json
import os
from pathlib import Path
import time

PROMPT = ('Find the last ten decimal digits of 7^(7^7). Derive and independently '
          'verify the modular arithmetic carefully, then give a concise final answer.')


def build_case(name, max_tokens):
    native = name.startswith('native_')
    body = {'model':'glm-5.3-flash','messages':[{'role':'user','content':PROMPT}],
            'max_tokens':max_tokens,'stream':True,'thinking':{'type':'enabled'}}
    if name.endswith('_low') or name.endswith('_high'):
        effort = name.rsplit('_',1)[-1]
        if native: body['reasoning_effort'] = effort
        else: body['output_config'] = {'effort':effort}
    elif name.endswith('_effort_invalid'):
        body['messages'][0]['content'] = 'Reply exactly OK.'
        if native: body['reasoning_effort'] = 'invalid'
        else: body['output_config'] = {'effort':'invalid'}
    elif name.endswith('_small_budget'):
        body['thinking']['budget_tokens'] = 1024
    elif name.endswith('_top_budget_invalid'):
        body['messages'][0]['content'] = 'Reply exactly OK.'
        body['thinking_budget'] = 'invalid'
    elif name.endswith('_budget_invalid'):
        body['messages'][0]['content'] = 'Reply exactly OK.'
        body['thinking']['budget_tokens'] = 'invalid'
    else: raise ValueError('unknown case: '+name)
    url = ('https://open.bigmodel.cn/api/paas/v4/chat/completions' if native else
           'https://open.bigmodel.cn/api/anthropic/v1/messages')
    return url,body


def run_case(client, key, name, max_tokens):
    url,body = build_case(name,max_tokens)
    row = {'case':name,'url':url,'request':body,'usage':{},'thinking_chars':0,
           'text_chars':0,'terminal_seen':False,'expected_answer':f'{pow(7,7**7,10**10):010d}'}
    text=[];started=time.monotonic()
    try:
        with client.stream('POST',url,json=body,headers={'Authorization':'Bearer '+key,
                'x-api-key':key,'anthropic-version':'2023-06-01'}) as response:
            row['http_status']=response.status_code
            row['request_id']=response.headers.get('x-request-id')
            if response.status_code != 200:
                row['error_body']=response.read().decode('utf-8','replace')[:1600]
            else:
                for line in response.iter_lines():
                    if not line.startswith('data:'): continue
                    data=line[5:].strip()
                    if data=='[DONE]': row['terminal_seen']=True;continue
                    event=json.loads(data)
                    if event.get('error'):row['stream_error']=event['error']
                    if '/anthropic/' in url:
                        row['usage'].update((event.get('message')or{}).get('usage')or event.get('usage')or{})
                        delta=event.get('delta')or{}
                        row['thinking_chars']+=len(delta.get('thinking',''))
                        piece=delta.get('text','')
                        if delta.get('stop_reason'):row['stop_reason']=delta['stop_reason']
                        if event.get('type')=='message_stop':row['terminal_seen']=True
                    else:
                        row['usage'].update(event.get('usage')or{})
                        choice=(event.get('choices')or[{}])[0]
                        delta=choice.get('delta')or{}
                        row['thinking_chars']+=len(delta.get('reasoning_content')or'')
                        piece=delta.get('content')or''
                        if choice.get('finish_reason'):row['stop_reason']=choice['finish_reason']
                    row['text_chars']+=len(piece);text.append(piece)
    except Exception as exc:row['exception']=type(exc).__name__+': '+str(exc)[:500]
    row['elapsed_s']=round(time.monotonic()-started,3)
    row['answer_excerpt']=''.join(text)[-1800:]
    row['correct_answer_present']=row['expected_answer'] in ''.join(text).replace(',','')
    return json.loads(json.dumps(row,ensure_ascii=False).replace(key,'[REDACTED]'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-tokens',type=int,default=4096)
    p.add_argument('--key-env',default='GLM_API_KEY')
    args=p.parse_args();key=os.environ.get(args.key_env)
    if not key:p.error('missing credential environment variable: '+args.key_env)
    import httpx
    rows=[]
    with httpx.Client(timeout=httpx.Timeout(180,connect=15)) as client:
        for name in args.cases:
            row=run_case(client,key,name,args.max_tokens);rows.append(row)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print(json.dumps({k:v for k,v in row.items()if k not in ('request','answer_excerpt')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    main()
