"""Request admission, observation boundaries and lossless failure evidence."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web, ClientSession, ClientTimeout
from cgbench.bridge_proxy import BridgeProxy, _flush_response_record
from cgbench.budget import BudgetGate
from cgbench.recorder import TrialRecorder, OpenAIResponsesStreamAggregator
from cgbench.wire_observation import WireObservation
from cgbench.progress import ProgressSampler
from cgbench.reporting import _aggregate_results


async def until(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(.01)
    await asyncio.wait_for(wait(), 3)


class TestAdmission(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.release = asyncio.Event()
        self.bodies = []
        self.active = 0
        self.peak = 0
        self.tmp = tempfile.TemporaryDirectory()
        async def backend(request):
            body = await request.json()
            self.bodies.append(body)
            self.active += 1
            self.peak = max(self.peak, self.active)
            response = web.StreamResponse(headers={'Content-Type':'text/event-stream'})
            try:
                await response.prepare(request)
                await response.write(b'data: {"type":"response.created","response":{"id":"r"}}\n\n')
                if body['input'] == 'hold':
                    await self.release.wait()
                event = {'type':'response.completed','response':{'status':'completed',
                    'output':[], 'usage':{'input_tokens':5,'output_tokens':10}}}
                await response.write(('data: '+json.dumps(event)+'\n\n').encode())
                await response.write_eof()
            except (ConnectionError, asyncio.CancelledError):
                pass
            finally:
                self.active -= 1
            return response
        app = web.Application()
        app.router.add_post('/responses',backend)
        self.backend = web.AppRunner(app)
        await self.backend.setup()
        site = web.TCPSite(self.backend,'127.0.0.1',0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.proxy = BridgeProxy(backend_url=f'http://127.0.0.1:{port}',api_key='local',model_name='qwen3.8-flash')
        self.rec = TrialRecorder(framework='test',trial_id='t')
        self.proxy.new_trial('t',max_output_tokens=100000,recorder=self.rec,log_dir=Path(self.tmp.name))
        await self.proxy.start()
        self.url = f'http://127.0.0.1:{self.proxy._port}/openai/v1/responses'
        self.client = ClientSession(timeout=ClientTimeout(total=8))

    async def asyncTearDown(self):
        self.release.set()
        await self.proxy.close()
        await self.client.close()
        await self.backend.cleanup()
        self.tmp.cleanup()

    async def call(self, label, **extra):
        body = {'model':'qwen3.8-flash','input':label,'stream':True,**extra}
        async with self.client.post(self.url,headers={'Authorization':'Bearer trial-t'},json=body) as response:
            text = await response.text()
            return response.status,text

    async def test_fifo_payload_and_wait_timing(self):
        jobs=[asyncio.create_task(self.call('hold'))]
        await until(lambda:len(self.bodies)==1)
        for i,label in enumerate(('B','C','D'),2):
            jobs.append(asyncio.create_task(self.call(label)))
            await until(lambda:len(self.rec.trace()['request_attempts'])==i)
        self.release.set()
        result=await asyncio.gather(*jobs)
        self.assertEqual([r[0] for r in result],[200]*4)
        self.assertEqual([b['input'] for b in self.bodies],['hold','B','C','D'])
        self.assertEqual(self.peak,1)
        self.assertEqual(self.rec.trace()['total_usage']['output_tokens'],40)
        attempts=self.rec.trace()['request_attempts']
        self.assertTrue(all(a['queue_wait_ms']>=0 and a['forwarded'] for a in attempts))
        events=[e for e in self.rec.trace()['events'] if e['action']=='request']
        self.assertEqual([e['request_id'] for e in events],[a['request_id'] for a in attempts])

    async def test_disconnected_waiter_is_never_forwarded(self):
        first=asyncio.create_task(self.call('hold'))
        await until(lambda:len(self.bodies)==1)
        abandoned=asyncio.create_task(self.call('abandoned'))
        await until(lambda:len(self.rec.trace()['request_attempts'])==2)
        next_job=asyncio.create_task(self.call('next'))
        await until(lambda:len(self.rec.trace()['request_attempts'])==3)
        abandoned.cancel()
        await asyncio.gather(abandoned,return_exceptions=True)
        await until(lambda:self.rec.trace()['request_attempts'][1]['disposition']=='client_disconnected_while_queued')
        self.release.set()
        await asyncio.gather(first,next_job)
        self.assertEqual([b['input'] for b in self.bodies],['hold','next'])
        self.assertFalse(self.proxy._trials['t'].flight_lock.locked())

    async def test_stopping_blocks_waiting_and_new_requests(self):
        first=asyncio.create_task(self.call('hold'))
        await until(lambda:len(self.bodies)==1)
        waiting=asyncio.create_task(self.call('waiting'))
        await until(lambda:len(self.rec.trace()['request_attempts'])==2)
        self.proxy.stop_trial('t')
        self.assertEqual((await self.call('new'))[0],503)
        self.release.set()
        self.assertEqual((await waiting)[0],503)
        await first
        self.assertEqual(len(self.bodies),1)
        self.assertEqual(self.rec.trace()['total_usage']['output_tokens'],10)

    async def test_cap_preserves_unsent_tool_results_without_fake_turn(self):
        self.proxy._trials['t'].gate=BudgetGate(10)
        await self.call('normal')
        result={'type':'function_call_output','call_id':'tool_last','output':'UNSENT_RESULT'}
        status,text=await self.call([result])
        self.assertEqual(status,200)
        self.assertIn('CAP REACHED',text)
        self.assertIn('UNSENT_RESULT',json.dumps(self.rec.messages()))
        attempts=self.rec.trace()['request_attempts']
        self.assertEqual(attempts[-1]['disposition'],'output_cap_grace')
        self.assertFalse(attempts[-1]['forwarded'])
        self.assertEqual(len([e for e in self.rec.trace()['events'] if e['action']=='response']),1)
        self.assertEqual(len(self.bodies),1)

    async def test_native_parallel_declaration_true_false_absent(self):
        for value in (True,False,None):
            extra={} if value is None else {'parallel_tool_calls':value}
            await self.call('native',**extra)
            if value is None: self.assertNotIn('parallel_tool_calls',self.bodies[-1])
            else: self.assertIs(self.bodies[-1]['parallel_tool_calls'],value)

    async def test_unregistered_trial_cannot_bypass_gate(self):
        async with self.client.post(self.url,headers={'Authorization':'Bearer trial-unknown'},
                json={'input':'unregistered','model':'qwen3.8-flash'}) as response:
            self.assertEqual(response.status,401)
        self.assertEqual(self.bodies,[])

    async def test_capture_blocks_next_model_but_validation_does_not(self):
        capturing=asyncio.Event(); finish_capture=asyncio.Event(); finish_verify=asyncio.Event()
        async def capture(count):
            if count==10:
                capturing.set(); await finish_capture.wait(); return {'point':10}
        async def verify(snapshot): await finish_verify.wait()
        self.proxy._sample_capture_cb=capture
        self.proxy._sample_cb=verify
        await self.call('first')
        await capturing.wait()
        next_job=asyncio.create_task(self.call('second'))
        # This client can reuse the first HTTP/1 connection: parsing the next
        # request may itself wait until capture returns the first handler.
        await asyncio.sleep(.05)
        self.assertEqual(len(self.bodies),1)
        finish_capture.set()
        await next_job
        self.assertEqual(len(self.bodies),2)
        finish_verify.set()

    async def test_close_cancels_waiters_and_keeps_partial_usage_unknown(self):
        first=asyncio.create_task(self.call('hold'))
        await until(lambda:len(self.bodies)==1)
        waiting=asyncio.create_task(self.call('waiting'))
        await until(lambda:len(self.rec.trace()['request_attempts'])==2)
        await asyncio.wait_for(self.proxy.close(),3)
        await asyncio.gather(first,waiting,return_exceptions=True)
        self.assertEqual(len(self.bodies),1)
        self.assertFalse(self.proxy._trials['t'].flight_lock.locked())
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertFalse(self.proxy._request_tasks)
        self.assertIsNone(self.proxy._server_runner.server)
        self.assertFalse(self.proxy._server_runner.sites)


class TestRecording(unittest.TestCase):
    def test_summary_keeps_known_zero_incomplete_and_old_unknown_distinct(self):
        known = {'usage_observation': {'output_tokens_complete': True}}
        missing = {'completion_tokens': 50,
                   'usage_observation': {'output_tokens_complete': False}}
        self.assertTrue(_aggregate_results([known])['usage_observation']['output_tokens_complete'])
        agg = _aggregate_results([known, missing, {}])
        self.assertEqual(agg['total_completion'], 50)
        self.assertEqual(agg['usage_observation'], {
            'incomplete_output_runs': 1, 'unknown_output_runs': 1,
            'output_tokens_complete': False, 'output_tokens_semantics': 'reported_lower_bound'})

    def test_partial_tool_arguments_keep_raw_json(self):
        agg=OpenAIResponsesStreamAggregator()
        agg.on_chunk({'type':'response.output_item.added','item':{'type':'function_call',
            'id':'i','call_id':'c','name':'exec_command'}})
        agg.on_chunk({'type':'response.function_call_arguments.delta','item_id':'i','delta':'{"cmd":"unfinished'})
        msg=agg.message()
        self.assertIsNone(msg['content'][0]['input'])
        self.assertTrue(msg['content'][0]['input_parse_error'])
        self.assertEqual(msg['tool_calls'][0]['function']['arguments'],'{"cmd":"unfinished')

    def test_final_zero_usage_is_distinct_from_missing_usage(self):
        for terminal in (False,True):
            agg=WireObservation(OpenAIResponsesStreamAggregator())
            if terminal:
                agg.on_chunk({'type':'response.completed','response':{'usage':{'output_tokens':0}}})
            else:
                agg.on_chunk({'type':'response.output_text.delta','delta':'not free'})
            rec=TrialRecorder(framework='test',trial_id='t'); rec.begin_turn()
            gate=BudgetGate(100)
            _flush_response_record(agg,rec,gate,protocol='openai')
            self.assertEqual(gate.completion_tokens,0)
            self.assertIs(rec.trace()['usage_observation']['output_tokens_complete'],terminal)

    def test_recording_failure_does_not_disable_token_gate(self):
        agg=WireObservation(OpenAIResponsesStreamAggregator())
        agg.on_chunk({'type':'response.completed','response':{'usage':{'input_tokens':5,'output_tokens':20}}})
        rec=TrialRecorder(framework='test',trial_id='t'); rec.begin_turn()
        gate=BudgetGate(10)
        with mock.patch.object(rec,'record_response',side_effect=ValueError('fixture recording failure')):
            _flush_response_record(agg,rec,gate,protocol='openai')
        self.assertEqual(gate.completion_tokens,20)
        self.assertEqual(rec.trace()['total_usage']['output_tokens'],20)
        self.assertEqual(rec.trace()['recording_failures'],1)


class LocalSnapshotEnv:
    def __init__(self):
        self.verified=[]
        self.verifier_wait=None
        self.verifier_started=asyncio.Event()
        self.cleanup_calls=0

    async def exec(self,cmd,**kwargs):
        if cmd[1]=='-c' and cmd[2].startswith('# cgbench-snapshot-cleanup'):
            self.cleanup_calls+=1
        if cmd[1]!='-c':
            self.verifier_started.set()
            if self.verifier_wait is not None: await self.verifier_wait.wait()
            self.verified.append(Path(cmd[2]).read_bytes())
            return types.SimpleNamespace(returncode=0,stdout='',stderr='')
        process=await asyncio.create_subprocess_exec(sys.executable,*cmd[1:],
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        out,err=await process.communicate()
        return types.SimpleNamespace(returncode=process.returncode,stdout=out.decode(),stderr=err.decode())




if __name__=='__main__': unittest.main()
