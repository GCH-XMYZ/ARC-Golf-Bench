"""Opt-in real GLM budget probe; credential comes only from an environment variable.

Records request parameters, status, usage and counts, never headers or reasoning.
Run from the repository root: python -m tools.probe_glm_budget --output PATH
"""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-env', default='GLM_API_KEY')
    parser.add_argument('--api-url', default='https://open.bigmodel.cn/api/anthropic')
    parser.add_argument('--model', default='glm-5.3-flash')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=['policy_64k','invalid_negative','invalid_type','small_budget'])
    args = parser.parse_args()
    key = os.environ.get(args.key_env)
    if not key:
        parser.error('missing credential environment variable: ' + args.key_env)
    import httpx
    from cgbench.param_policy import apply_param_policy
    reports = []
    for name in args.cases:
        body = apply_param_policy({'model': args.model, 'stream': True,
            'messages': [{'role':'user','content':'Reply with exactly OK.'}]},
            model=args.model, protocol='anthropic')
        if name == 'invalid_negative': body['thinking']['budget_tokens'] = -1
        elif name == 'invalid_type': body['thinking']['budget_tokens'] = 'invalid'
        elif name in ('small_budget', 'small_budget_no_effort'):
            body['thinking']['budget_tokens'] = 1024
            body['max_tokens'] = 8192
            body['messages'][0]['content'] = (
                'Find the last ten decimal digits of 7^(7^7). Derive and independently '
                'verify the modular arithmetic carefully, then give a concise final answer.')
            if name == 'small_budget_no_effort':
                body.pop('output_config', None)
        elif name != 'policy_64k': raise ValueError('unknown case: ' + name)
        row = {'case':name,'request':body,'usage':{},'thinking_chars':0,'text_chars':0,
               'event_types':{},'terminal_seen':False}
        started = time.monotonic()
        try:
            with httpx.Client(timeout=httpx.Timeout(180,connect=15)) as client:
                with client.stream('POST', args.api_url.rstrip('/')+'/v1/messages',
                        headers={'x-api-key':key,'Authorization':'Bearer '+key,
                                 'anthropic-version':'2023-06-01'},json=body) as response:
                    row['http_status'] = response.status_code
                    row['request_id'] = response.headers.get('x-request-id')
                    if response.status_code != 200:
                        row['error_body'] = response.read().decode('utf-8','replace')[:1000].replace(key,'[REDACTED]')
                    else:
                        for line in response.iter_lines():
                            if not line.startswith('data:'): continue
                            data = line[5:].strip()
                            if data == '[DONE]': continue
                            event = json.loads(data)
                            kind = event.get('type','unknown')
                            row['event_types'][kind] = row['event_types'].get(kind,0)+1
                            if event.get('error'): row['stream_error'] = event['error']
                            message = event.get('message') or {}
                            row['usage'].update(message.get('usage') or event.get('usage') or {})
                            delta = event.get('delta') or {}
                            row['thinking_chars'] += len(delta.get('thinking',''))
                            row['text_chars'] += len(delta.get('text',''))
                            if delta.get('stop_reason'): row['stop_reason'] = delta['stop_reason']
                            if kind == 'message_stop': row['terminal_seen'] = True
        except Exception as exc:
            row['exception'] = type(exc).__name__ + ': ' + str(exc).replace(key,'[REDACTED]')[:500]
        row['elapsed_s'] = round(time.monotonic()-started,3)
        reports.append(row)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in row.items() if k != 'request'},ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
