"""HTTP 200 stream errors, local stop boundaries and GLM budget fidelity."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest import mock

import httpx
from aiohttp import ClientSession
from cgbench.bridge_proxy import BridgeProxy
from cgbench.param_policy import apply_param_policy
from cgbench.recorder import TrialRecorder
from cgbench.runners import build_launch
from cgbench.termination import Termination


def sse(event):
    return ('data: '+json.dumps(event)+'\n\n').encode()


class HeldStream(httpx.AsyncByteStream):
    def __init__(self, release, entered, failure=False):
        self.release=release;self.entered=entered;self.failure=failure
        self.cancelled=False;self.closed=False
        self.failure_usage=None

    async def __aiter__(self):
        yield sse({'type':'response.created','response':{'id':'r','status':'in_progress'}})
        self.entered.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled=True
            raise
        if self.failure:
            failed={'id':'r','status':'failed',
                'error':{'code':'server_error','message':'STOP_ENGINE_ERROR'}}
            if self.failure_usage is not None:
                failed['usage']={'input_tokens':2,'output_tokens':self.failure_usage}
            yield sse({'type':'response.failed','response':failed})
        else:
            yield sse({'type':'response.completed','response':{'id':'r','status':'completed',
                'output':[],'usage':{'input_tokens':2,'output_tokens':5}}})

    async def aclose(self):
        self.closed=True


class TestRuntimeBoundaries(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.release=asyncio.Event();self.entered=asyncio.Event()
        self.stream=HeldStream(self.release,self.entered)
        self.calls=[]
        def backend(request):
            self.calls.append(request)
            return httpx.Response(200,headers={'content-type':'text/event-stream'},stream=self.stream)
        self.proxy=BridgeProxy(backend_url='http://mock-only',api_key='test',model_name='qwen3.8-flash')
        await self.proxy._client.aclose()
        self.proxy._client=httpx.AsyncClient(transport=httpx.MockTransport(backend))
        self.rec=TrialRecorder(framework='codex',trial_id='t');self.control=Termination()
        self.proxy.new_trial('t',max_output_tokens=100,recorder=self.rec,
            control=self.control,log_dir=Path(self.tmp.name))
        await self.proxy.start();self.client=ClientSession()

    async def asyncTearDown(self):
        self.release.set()
        await self.proxy.close();await self.client.close();self.tmp.cleanup()

    async def call(self):
        async with self.client.post(f'http://127.0.0.1:{self.proxy._port}/openai/v1/responses',
                headers={'Authorization':'Bearer trial-t'},json={'input':[],'stream':True}) as response:
            return response.status,await response.text()

    def events(self):
        return [json.loads(line) for line in (Path(self.tmp.name)/'t.failures.jsonl').read_text().splitlines()]

    async def test_http_200_failed_event_is_upstream_failure_before_cleanup(self):
        self.stream.failure=True
        task=asyncio.create_task(self.call());await self.entered.wait()
        self.assertIsNone(self.control.get())
        self.release.set();status,body=await task;await self.proxy.drain_trial('t')
        self.assertEqual(status,200);self.assertIn('STOP_ENGINE_ERROR',body)
        terminal=self.control.get()
        self.assertEqual(terminal['reason'],'upstream_api_error')
        self.assertEqual(terminal['origin'],'upstream_response_body')
        self.assertEqual(terminal['http_status'],200)
        self.assertEqual(terminal['upstream_event']['event_type'],'response.failed')
        self.assertFalse(self.proxy._trials['t'].gate.at_cap)
        self.control.set('task_timeout')
        self.assertEqual(self.control.get()['reason'],'upstream_api_error')
        self.proxy.stop_trial('t');await self.proxy.close()
        names=[event['event'] for event in self.events()]
        self.assertLess(names.index('trial_terminated'),names.index('trial_stop_requested'))

    async def test_failed_response_usage_crossing_cap_remains_failure(self):
        self.stream.failure=True;self.stream.failure_usage=101;self.release.set()
        self.assertEqual((await self.call())[0],200)
        self.assertTrue(self.proxy._trials['t'].gate.at_cap)
        self.assertEqual(self.control.get()['reason'],'upstream_api_error')
        self.assertEqual(self.rec.trace()['total_usage']['output_tokens'],101)
        self.assertEqual((await self.call())[0],503)
        self.assertEqual(len(self.calls),1)

    async def test_real_upstream_failure_after_local_boundary_cannot_replace_it(self):
        self.stream.failure=True
        task=asyncio.create_task(self.call());await self.entered.wait()
        self.control.set('task_timeout',evidence='test_activity_deadline');self.proxy.stop_trial('t')
        self.release.set();await task;await self.proxy.drain_trial('t')
        self.assertEqual(self.control.get()['reason'],'task_timeout')
        failures=[e for e in self.events() if e['event']=='additional_failure']
        self.assertEqual(failures[-1]['reason'],'upstream_api_error')
        self.assertEqual(failures[-1]['locked_reason'],'task_timeout')

    async def test_close_cancels_readers_before_closing_transport(self):
        task=asyncio.create_task(self.call());await self.entered.wait()
        self.control.set('output_cap');self.proxy.stop_trial('t')
        client=self.proxy._client;original_close=client.aclose
        async def checked_close():
            self.assertTrue(self.stream.cancelled,'transport closed before relay cancellation')
            await original_close()
        with mock.patch.object(client,'aclose',new=checked_close):
            await self.proxy.close()
        await asyncio.gather(task,return_exceptions=True)
        self.assertEqual(self.control.get()['reason'],'output_cap')
        self.assertFalse(any(e['event'] in ('trial_terminated','additional_failure') for e in self.events()))
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertFalse(self.proxy._request_tasks)

    async def test_cap_blocks_new_provider_call_without_fabricating_api_error(self):
        self.release.set();self.assertEqual((await self.call())[0],200)
        self.proxy._trials['t'].gate.add_usage(output_tokens=95)
        self.assertEqual((await self.call())[0],200)
        self.assertEqual(self.control.get()['reason'],'output_cap')
        self.assertEqual(len(self.calls),1)
        self.assertFalse(any(e['event']=='trial_terminated' for e in self.events()))


class TestGlmBudget(unittest.TestCase):
    def test_policy_and_claude_launch_omit_unenforced_budget(self):
        body=apply_param_policy({'thinking':{'budget_tokens':1}},model='glm-5.3-flash',protocol='anthropic')
        self.assertEqual(body['thinking'],{'type':'enabled'})
        self.assertEqual(body['max_tokens'],128000)
        self.assertEqual(body['output_config']['effort'],'max')
        _,env=build_launch('claude-code',bridge_base_url='http://local',trial_token='test',
                          instruction='test',model_name='glm-5.3-flash')
        self.assertNotIn('MAX_THINKING_TOKENS',env)
        _,qwen=build_launch('claude-code',bridge_base_url='http://local',trial_token='test',
                          instruction='test',model_name='qwen3.8-flash')
        self.assertNotIn('MAX_THINKING_TOKENS',qwen)

    def test_legacy_budget_environment_cannot_reintroduce_budget(self):
        script=('import json; from cgbench.param_policy import apply_param_policy; '
                'from cgbench.runners import build_launch; '
                'body=apply_param_policy({"thinking":{"budget_tokens":65536},"thinking_budget":1024},'
                'model="glm-5.3-flash",protocol="anthropic"); '
                '_,env=build_launch("claude-code",bridge_base_url="http://local",trial_token="test",'
                'instruction="test",model_name="glm-5.3-flash"); '
                'print(json.dumps([body["thinking"],env.get("MAX_THINKING_TOKENS"),"thinking_budget" in body]))')
        for value in ('65536','not-a-number'):
            env={**os.environ,'CG_GLM_THINKING_BUDGET':value}
            result=subprocess.run([sys.executable,'-B','-c',script],env=env,
                                  capture_output=True,text=True,timeout=10,check=True)
            self.assertEqual(json.loads(result.stdout),[{'type':'enabled'},None,False])


if __name__=='__main__':unittest.main()
