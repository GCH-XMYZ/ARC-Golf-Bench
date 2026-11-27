"""Reasoning failures: non-stream timeouts, terminal errors and partial evidence."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aiohttp import ClientSession,ClientTimeout,web
import httpx
from cgbench.bridge_proxy import BridgeProxy
from cgbench.recorder import (TrialRecorder,AnthropicStreamAggregator,
    OpenAIResponsesStreamAggregator)
from cgbench.wire_observation import WireObservation

def sse(events):return ''.join('data: '+json.dumps(e,ensure_ascii=False)+'\n\n' for e in events).encode()

def prefix(protocol):
    if protocol=='anthropic':return [
        {'type':'message_start','message':{'id':'m','role':'assistant','content':[],
            'usage':{'input_tokens':5,'output_tokens':0}}},
        {'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':''}},
        {'type':'content_block_delta','index':0,'delta':{'type':'thinking_delta','thinking':'PARTIAL_THINK_推理'}}]
    if protocol=='responses':return [
        {'type':'response.created','response':{'id':'r','status':'in_progress'}},
        {'type':'response.reasoning_summary_text.delta','item_id':'rs','delta':'PARTIAL_THINK_推理'}]
    return [{'choices':[{'delta':{'reasoning_content':'PARTIAL_THINK_推理'}}]}]

def terminal(protocol):
    if protocol=='anthropic':return [
        {'type':'content_block_stop','index':0},
        {'type':'message_delta','delta':{'stop_reason':'end_turn'},'usage':{'output_tokens':10}},
        {'type':'message_stop'}]
    if protocol=='responses':return [{'type':'response.completed','response':{
        'status':'completed','output':[],'usage':{'input_tokens':5,'output_tokens':10}}}]
    return [{'choices':[{'delta':{},'finish_reason':'stop'}]},
        {'choices':[],'usage':{'prompt_tokens':5,'completion_tokens':10}}]

class TestReasoningFailurePaths(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.started=asyncio.Event();self.headers_release=asyncio.Event();self.responses=[]
        self.response_received=asyncio.Event()
        async def handle(request):
            body=await request.json();mode=body.get('probe','healthy')
            protocol='anthropic' if request.path.endswith('/messages') else 'responses' if request.path.endswith('/responses') else 'chat'
            if mode=='late_headers':
                self.started.set();await self.headers_release.wait()
            if mode=='http_error':return web.json_response({'error':{'message':'fixture'}},status=503)
            if mode=='nonstream_failed':return web.json_response({'id':'r','status':'failed','output':[],
                'error':{'code':'server_error','message':'thinking_backend_failure'},
                'usage':{'input_tokens':5,'output_tokens':3}})
            if mode in ('body_timeout','body_cancel'):
                reply=web.StreamResponse(headers={'Content-Type':'application/json'})
                await reply.prepare(request);await reply.write(b'{"unfinished":');self.started.set()
                await asyncio.sleep(.6)
                try:await reply.write(b'true}');await reply.write_eof()
                except ConnectionError:pass
                return reply
            events=prefix(protocol)
            if mode=='nested_failed':events.append({'type':'response.failed','response':{'id':'r','status':'failed',
                'error':{'code':'server_error','message':'thinking_backend_failure'},
                'usage':{'input_tokens':5,'output_tokens':3}}})
            else:events+=terminal(protocol)
            return web.Response(body=sse(events),content_type='text/event-stream')
        app=web.Application();app.router.add_post('/{tail:.*}',handle)
        self.server=web.AppRunner(app);await self.server.setup()
        site=web.TCPSite(self.server,'127.0.0.1',0);await site.start()
        port=site._server.sockets[0].getsockname()[1]
        self.proxy=BridgeProxy(backend_url=f'http://127.0.0.1:{port}',api_key='fixture',model_name='deepseek-flash')
        self.proxy._CONN_RETRIES=0;self.proxy._client.timeout=httpx.Timeout(.15,connect=2)
        self.rec=TrialRecorder(framework='test',trial_id='t')
        self.proxy.new_trial('t',max_output_tokens=3000000,recorder=self.rec,log_dir=Path(self.tmp.name))
        original=self.proxy._client.send
        async def send(*args,**kwargs):
            response=await original(*args,**kwargs)
            self.responses.append(response);self.response_received.set()
            return response
        self.proxy._client.send=send
        await self.proxy.start();self.client=ClientSession(timeout=ClientTimeout(total=5))

    async def asyncTearDown(self):
        await self.client.close();await self.proxy.close();await self.server.cleanup();self.tmp.cleanup()

    async def call(self,protocol,mode,total_timeout=None):
        routes={'anthropic':'/anthropic/v1/messages','responses':'/openai/v1/responses','chat':'/openai/v1/chat/completions'}
        body={'model':'deepseek-flash','stream':mode not in ('body_timeout','body_cancel','nonstream_failed'),
              'probe':mode,'messages':[{'role':'user','content':'fixture'}]}
        if protocol=='responses':body['input']=body.pop('messages')
        kwargs={'timeout':ClientTimeout(total=total_timeout)} if total_timeout is not None else {}
        async with self.client.post(f'http://127.0.0.1:{self.proxy._port}'+routes[protocol],
            headers={'Authorization':'Bearer trial-t'},json=body,**kwargs) as response:
            status=response.status;text=await response.text()
        await self.proxy.drain_trial('t')
        return status,text

    async def test_nonstream_body_timeout_closes_and_blocks_trial_all_routes(self):
        for protocol in ('anthropic','responses'):
            with self.subTest(protocol=protocol):
                status,text=await self.call(protocol,'body_timeout')
                self.assertEqual(status,502);self.assertIn('ReadTimeout',text)
                self.assertTrue(self.responses[-1].is_closed)
                attempt=self.rec.trace()['request_attempts'][-1]
                self.assertEqual(attempt['disposition'],'incomplete_or_http_error')
                self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
                self.assertFalse(self.proxy._trials['t'].flight_lock.locked())
                self.assertEqual((await self.call(protocol,'healthy'))[0],503)
                self.rec=TrialRecorder(framework='test',trial_id='t')
                self.proxy.new_trial('t',max_output_tokens=3000000,recorder=self.rec,log_dir=Path(self.tmp.name))
                self.assertEqual((await self.call(protocol,'healthy'))[0],200)

    async def test_nonstream_http_error_also_closes_upstream(self):
        self.assertEqual((await self.call('responses','http_error'))[0],503)
        self.assertTrue(self.responses[-1].is_closed)
        self.assertEqual(self.rec.trace()['request_attempts'][-1]['status'],503)

    async def test_client_gone_before_headers_still_accounts_usage_all_routes(self):
        self.proxy._client.timeout=httpx.Timeout(2,connect=2)
        for protocol in ('anthropic','responses'):
            with self.subTest(protocol=protocol):
                before=self.proxy._trials['t'].gate.completion_tokens
                self.started.clear();self.headers_release.clear()
                call=asyncio.create_task(self.call(protocol,'late_headers'))
                await asyncio.wait_for(self.started.wait(),2)
                call.cancel();await asyncio.gather(call,return_exceptions=True)
                self.headers_release.set()
                await self.proxy.drain_trial('t')
                self.assertTrue(self.responses[-1].is_closed)
                self.assertEqual(self.proxy._trials['t'].gate.completion_tokens,before+10)
                self.assertTrue(self.rec.trace()['usage_observation']['output_tokens_complete'])
                self.assertEqual(self.rec.trace()['request_attempts'][-1]['disposition'],'finished')
                self.assertFalse(self.proxy._trials['t'].flight_lock.locked())
                self.assertEqual((await self.call(protocol,'healthy'))[0],200)

    async def test_cancel_while_reading_nonstream_body_keeps_unknown_usage_and_closes(self):
        self.proxy._client.timeout=httpx.Timeout(2,connect=2)
        call=asyncio.create_task(self.call('anthropic','body_cancel'))
        await asyncio.wait_for(self.started.wait(),2)
        # The server writing headers does not mean httpx has received them.
        # Synchronize on the client response to actually test body cancellation.
        await asyncio.wait_for(self.response_received.wait(),2)
        await self.proxy.close();await asyncio.gather(call,return_exceptions=True)
        self.assertTrue(self.responses[-1].is_closed)
        self.assertEqual(self.rec.trace()['request_attempts'][-1]['disposition'],'cancelled')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertFalse(self.proxy._trials['t'].flight_lock.locked())

    async def test_nested_response_failure_is_recorded_as_api_error_and_keeps_usage(self):
        status,_=await self.call('responses','nested_failed');self.assertEqual(status,200)
        event=self.rec.trace()['events'][-1]
        self.assertEqual(event['stop_reason'],'api_error')
        self.assertFalse(event['wire_observation']['complete'])
        self.assertTrue(event['wire_observation']['output_usage_complete'])
        self.assertEqual(self.proxy._trials['t'].gate.completion_tokens,3)
        self.assertEqual(self.rec.messages()[-1]['metadata']['upstream_error']['code'],'server_error')
        self.assertIn('stream_api_error',(Path(self.tmp.name)/'t.errors.jsonl').read_text(encoding='utf8'))

    async def test_nonstream_failed_response_keeps_api_error_and_usage(self):
        status,_=await self.call('responses','nonstream_failed');self.assertEqual(status,200)
        event=self.rec.trace()['events'][-1]
        self.assertEqual(event['stop_reason'],'api_error')
        self.assertFalse(event['wire_observation']['complete'])
        self.assertEqual(self.proxy._trials['t'].gate.completion_tokens,3)
        self.assertIn('nonstream_api_error',(Path(self.tmp.name)/'t.errors.jsonl').read_text(encoding='utf8'))

    async def test_unexpected_forward_exception_marks_attempt_and_releases_queue(self):
        with mock.patch.object(self.proxy,'_forward',side_effect=RuntimeError('intentional fixture fault')):
            self.assertEqual((await self.call('responses','healthy'))[0],500)
        attempt=self.rec.trace()['request_attempts'][-1]
        self.assertEqual(attempt['error_type'],'RuntimeError')
        self.assertEqual(attempt['disposition'],'incomplete_or_http_error')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertEqual((await self.call('responses','healthy'))[0],503)
        self.rec=TrialRecorder(framework='test',trial_id='t')
        self.proxy.new_trial('t',max_output_tokens=3000000,recorder=self.rec,log_dir=Path(self.tmp.name))
        self.assertEqual((await self.call('responses','healthy'))[0],200)

class TestReasoningPayloads(unittest.TestCase):
    def test_terminal_only_output_text_is_kept_for_all_terminal_states(self):
        for state in ('completed','incomplete','failed'):
            agg=OpenAIResponsesStreamAggregator()
            agg.on_chunk({'type':'response.'+state,'response':{'status':state,'output':[
                {'id':'m1','type':'message','content':[{'type':'output_text','text':'第一段'}]},
                {'id':'m2','type':'message','content':[{'type':'output_text','text':'第二段'}]}]}})
            self.assertEqual(''.join(b['text'] for b in agg.message()['content'] if b['type']=='text'),'第一段第二段')

    def test_terminal_full_text_replaces_partial_deltas_without_duplicate(self):
        agg=OpenAIResponsesStreamAggregator()
        agg.on_chunk({'type':'response.output_text.delta','item_id':'m','delta':'partial '})
        agg.on_chunk({'type':'response.output_text.done','item_id':'m','text':'partial complete'})
        item={'id':'m','type':'message','content':[{'type':'output_text','text':'partial complete'}]}
        agg.on_chunk({'type':'response.output_item.done','item':item})
        agg.on_chunk({'type':'response.completed','response':{'status':'completed','output':[item],
            'usage':{'input_tokens':5,'output_tokens':10}}})
        self.assertEqual([b['text'] for b in agg.message()['content'] if b['type']=='text'],['partial complete'])
        self.assertEqual(agg.output_tokens,10)

    def test_item_done_and_text_done_without_deltas_are_kept_once(self):
        agg=OpenAIResponsesStreamAggregator()
        agg.on_chunk({'type':'response.output_text.done','item_id':'m','text':'one'})
        for item_id,text in (('m','one'),('n','two')):
            agg.on_chunk({'type':'response.output_item.done','item':{'id':item_id,'type':'message',
                'content':[{'type':'output_text','text':text}]}})
        self.assertEqual([b['text'] for b in agg.message()['content'] if b['type']=='text'],['onetwo'])

    def test_failed_terminal_without_error_details_is_not_success(self):
        for nonstream in (False,True):
            agg=WireObservation(OpenAIResponsesStreamAggregator())
            if nonstream:agg.on_nonstream({'status':'failed','output':[],'usage':{'output_tokens':3}})
            else:agg.on_chunk({'type':'response.failed','response':{'status':'failed','usage':{'output_tokens':3}}})
            self.assertFalse(agg.message()['metadata']['wire_observation']['complete'])
            self.assertEqual(agg.stop_reason,'api_error')

    def test_large_unicode_thinking_is_exact_and_usage_is_not_double_counted(self):
        text='推理🙂a'*(256*1024)
        for protocol,base in (('anthropic',AnthropicStreamAggregator()),
                              ('responses',OpenAIResponsesStreamAggregator())):
            with self.subTest(protocol=protocol):
                agg=WireObservation(base)
                if protocol=='anthropic':
                    for e in prefix(protocol)[:2]:agg.on_event(e)
                for i in range(0,len(text),2048):
                    part=text[i:i+2048]
                    if protocol=='anthropic':agg.on_event({'type':'content_block_delta','index':0,'delta':{'type':'thinking_delta','thinking':part}})
                    elif protocol=='responses':agg.on_chunk({'type':'response.reasoning_summary_text.delta','item_id':'rs','delta':part})
                    else:agg.on_chunk({'choices':[{'delta':{'reasoning_content':part}}]})
                for e in terminal(protocol):
                    if protocol=='anthropic':agg.on_event(e)
                    else:agg.on_chunk(e)
                message=agg.message()
                actual=''.join(b.get('reasoning','') for b in message['content'] if b['type']=='reasoning')
                self.assertEqual(actual,text)
                self.assertEqual(agg.output_tokens,10)
                self.assertTrue(message['metadata']['wire_observation']['output_usage_complete'])

if __name__=='__main__':unittest.main()
