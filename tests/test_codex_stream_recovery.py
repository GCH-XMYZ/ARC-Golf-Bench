"""Codex-owned retries: no bridge replay, premature abort, or invented usage."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from aiohttp import ClientSession
import httpx

from cgbench.bridge_proxy import BridgeProxy
from cgbench.recorder import TrialRecorder
from cgbench.runner import _execute_agent
from cgbench.termination import Termination


def sse(event):
    return ('data: '+json.dumps(event)+'\n\n').encode()


class Stream(httpx.AsyncByteStream):
    def __init__(self,error=None,terminal=False,api_error=False,empty=False):
        self.error=error;self.terminal=terminal;self.api_error=api_error
        self.empty=empty

    async def __aiter__(self):
        if self.empty:
            return
        yield sse({'type':'response.created','response':{'id':'r','status':'in_progress'}})
        yield sse({'type':'response.reasoning_text.delta','item_id':'thought','delta':'retained partial thought'})
        if self.api_error:
            yield sse({'type':'response.failed','response':{'status':'failed',
                'error':self.api_error if isinstance(self.api_error, dict) else
                {'code':'invalid_request_error','message':'vendor rejected the request'}}})
        if self.error:
            raise self.error
        if self.terminal:
            yield sse({'type':'response.completed','response':{'id':'r','status':'completed',
                'output':[],'usage':{'input_tokens':10,'output_tokens':5}}})


class TestCodexStreamRecovery(unittest.IsolatedAsyncioTestCase):
    stream_body = staticmethod(lambda action: action)
    transient_limit_error = {'code':'rate_limit_exceeded', 'message':'Try later'}
    retryable_api_error = {'code':'server_error', 'message':
        '<500> InternalError.Algo: An error occurred in model serving, error message is: '
        '[Inference engine abort. Finish reason: [STOP_ENGINE_ERROR].]'}

    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.actions=[];self.calls=0
        def backend(request):
            self.calls+=1
            stream=self.actions.pop(0) if self.actions else Stream(terminal=True)
            if isinstance(stream, httpx.Response):
                return stream
            return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=stream)
        self.proxy=BridgeProxy(backend_url='http://local-fixture',api_key='fixture',model_name='qwen3.8-flash')
        await self.proxy._client.aclose()
        self.proxy._client=httpx.AsyncClient(transport=httpx.MockTransport(backend))
        self.rec=TrialRecorder(framework='codex',trial_id='t')
        self.control=Termination()
        self.proxy.new_trial('t',max_output_tokens=100,recorder=self.rec,control=self.control,
            log_dir=Path(self.tmp.name),allow_native_stream_recovery=True)
        await self.proxy.start();self.client=ClientSession()

    async def asyncTearDown(self):
        await self.client.close();await self.proxy.close();self.tmp.cleanup()

    async def call(self):
        async with self.client.post(f'http://127.0.0.1:{self.proxy._port}/openai/v1/responses',
                headers={'Authorization':'Bearer trial-t'},json={'input':[],'stream':True}) as response:
            body=await response.text()
        await self.proxy.drain_trial('t')
        return body

    def events(self):
        return [json.loads(line) for line in (Path(self.tmp.name)/'t.failures.jsonl').read_text(encoding='utf8').splitlines()]

    async def test_partial_disconnect_is_retained_and_next_cli_request_recovers(self):
        self.actions=[Stream(httpx.RemoteProtocolError('incomplete chunked read'))]
        self.assertIn('retained partial thought',await self.call())
        self.assertIsNone(self.control.get())
        self.assertFalse(self.proxy._trials['t'].stopping)
        self.assertEqual(self.calls,1)  # No transparent bridge replay.
        await self.call()
        self.proxy.finish_stream_recovery('t',agent_exit_code=0)
        self.assertIsNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'recovered')
        trace=self.rec.trace()
        self.assertEqual(trace['total_usage']['output_tokens'],5)
        self.assertFalse(trace['usage_observation']['output_tokens_complete'])
        responses=[e for e in trace['events'] if e['action']=='response']
        self.assertEqual(len(responses),2)
        self.assertFalse(responses[0]['wire_observation']['complete'])
        self.assertTrue(responses[1]['wire_observation']['complete'])
        self.assertNotIn('trial_terminated',[e['event'] for e in self.events()])

    async def test_persistent_failure_is_terminal_only_after_cli_finishes_retries(self):
        self.actions=[Stream(httpx.ReadError('broken')) for _ in range(6)]
        for _ in range(6):
            await self.call()
            self.assertIsNone(self.control.get())
        self.assertEqual(self.calls,6)
        self.proxy.finish_stream_recovery('t',agent_exit_code=1)
        self.assertEqual(self.control.get()['reason'],'upstream_stream_incomplete')
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'cli_exited_without_recovery')

    async def test_zero_cli_exit_cannot_certify_unresolved_stream(self):
        self.actions=[Stream(httpx.ReadTimeout('idle'))]
        await self.call();self.proxy.finish_stream_recovery('t',agent_exit_code=0)
        self.assertEqual(self.control.get()['reason'],'upstream_stream_incomplete')

    async def test_clean_http_eof_without_terminal_can_also_recover(self):
        self.actions=[Stream()]
        await self.call();self.assertIsNone(self.control.get())
        await self.call();self.assertFalse(self.proxy.stream_recovery_status('t')['pending'])

    async def test_empty_sse_is_not_misclassified_as_successful_recovery(self):
        self.actions=[Stream(),Stream(empty=True)]
        await self.call();await self.call()
        self.assertTrue(self.proxy.stream_recovery_status('t')['pending'])
        self.assertEqual(self.proxy.stream_recovery_status('t')['recoveries'],0)
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        await self.call()
        self.assertEqual(self.proxy.stream_recovery_status('t')['recoveries'],1)

    async def test_stop_admission_still_allows_admitted_success_to_settle(self):
        self.actions=[Stream()]
        await self.call()
        # Simulate runner stopping new traffic after CLI zero exit while the
        # admitted success tail is still being recorded.
        self.proxy.stop_trial('t');self.proxy._stream_recovered('t')
        self.proxy.finish_stream_recovery('t',agent_exit_code=0)
        self.assertIsNone(self.control.get())

    async def test_deadline_and_cancel_override_pending_recovery(self):
        self.actions=[Stream()]
        await self.call();self.control.set('task_timeout')
        self.proxy.finish_stream_recovery('t',agent_exit_code=-1)
        self.assertEqual(self.control.get()['reason'],'task_timeout')
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'stopped_by_task_timeout')

    async def test_user_cancellation_does_not_wait_for_retry_exhaustion(self):
        self.actions=[Stream()]
        await self.call();self.control.set('cancelled')
        self.proxy.stop_trial('t')
        await self.call()
        self.assertEqual(self.calls,1)
        self.proxy.finish_stream_recovery('t',agent_exit_code=-1)
        self.assertEqual(self.control.get()['reason'],'cancelled')
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'stopped_by_cancelled')

    async def test_cap_during_recovery_does_not_admit_another_paid_request(self):
        self.actions=[Stream()]
        await self.call();self.proxy._trials['t'].gate.add_usage(0,100)
        await self.call()
        self.assertEqual(self.calls,1)
        self.proxy.finish_stream_recovery('t',agent_exit_code=0)
        self.assertEqual(self.control.get()['reason'],'output_cap')

    async def test_unrecognized_vendor_error_remains_terminal(self):
        self.actions=[Stream(httpx.ReadError('broken after error'),api_error=True)]
        await self.call()
        self.assertEqual(self.control.get()['reason'],'upstream_api_error')
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'],0)

    async def test_typed_error_recovers_on_another_model(self):
        self.proxy._model_name = 'compatible-model'
        self.actions = [Stream(api_error=self.transient_limit_error)]
        await self.call()
        self.assertIsNone(self.control.get())
        pending = self.proxy._trials['t'].pending_stream_failure
        self.assertEqual(pending['error'], self.transient_limit_error)
        await self.call()
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'], 'recovered')

    async def test_stream_error_respects_provider_no_retry_hint(self):
        self.actions = [httpx.Response(200, headers={
            'Content-Type':'text/event-stream', 'x-should-retry':'false'},
            stream=self.stream_body(Stream(api_error=self.retryable_api_error)))]
        await self.call()
        self.assertEqual(self.control.get()['reason'], 'upstream_api_error')
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'], 0)

    async def test_explicit_provider_error_admits_cli_retry(self):
        self.actions = [Stream(api_error=self.retryable_api_error)]
        self.assertIn(self.retryable_api_error['message'], await self.call())
        self.assertIsNone(self.control.get())
        self.assertEqual(self.calls, 1)
        await self.call()
        self.proxy.finish_stream_recovery('t', agent_exit_code=0)
        self.assertEqual(self.calls, 2)
        self.assertIsNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'], 'recovered')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])

    async def test_unrecovered_api_error_keeps_provider_reason_after_cli_exit(self):
        self.actions = [Stream(httpx.ReadError('body closed after error'),
                               api_error=self.retryable_api_error)]
        await self.call()
        self.assertIsNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'], 1)
        self.proxy.finish_stream_recovery('t', agent_exit_code=1)
        self.assertEqual(self.control.get()['reason'], 'upstream_api_error')
        self.assertEqual(self.control.get()['error'], self.retryable_api_error)

    async def test_programming_error_does_not_wait_for_native_retry(self):
        self.actions=[Stream(RuntimeError('program bug'))]
        await self.call()
        self.assertIsNotNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'],0)

    async def test_disabled_native_recovery_policy_is_unchanged(self):
        self.proxy._trials['t'].native_stream_recovery['enabled']=False
        self.actions=[Stream(httpx.ReadError('broken'))]
        await self.call()
        self.assertEqual(self.control.get()['reason'],'upstream_stream_incomplete')

    async def test_runner_waits_while_cli_retries_then_returns_success(self):
        self.actions=[Stream(httpx.ReadError('broken'))]
        async def execute(*args,**kwargs):
            await self.call()
            await asyncio.sleep(.15)  # Cross the runner's control polling tick.
            await self.call()
            return SimpleNamespace(returncode=0)
        env=SimpleNamespace(exec=execute,abort_agent=mock.Mock())
        sampler=SimpleNamespace(request_stop=mock.Mock())
        result,cleanup=await _execute_agent(env,[],{},SimpleNamespace(cancel_event=None,timeout=10),
            self.control,self.proxy,'t',sampler)
        self.assertEqual(result.returncode,0);self.assertIsNone(cleanup)
        env.abort_agent.assert_not_called();sampler.request_stop.assert_not_called()
