"""The same native-recovery contract on Anthropic/Claude Code streams."""
import json
from pathlib import Path
import tempfile

from aiohttp import ClientSession
import httpx

from cgbench.bridge_proxy import BridgeProxy
from cgbench.recorder import TrialRecorder
from cgbench.termination import Termination
from tests import test_codex_stream_recovery as shared


class AnthropicStream(httpx.AsyncByteStream):
    def __init__(self,action):self.action=action

    async def __aiter__(self):
        action=self.action
        if action.empty:return
        yield shared.sse({'type':'message_start','message':{'id':'m','type':'message','role':'assistant',
            'content':[],'usage':{'input_tokens':10,'output_tokens':0}}})
        yield shared.sse({'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':''}})
        yield shared.sse({'type':'content_block_delta','index':0,'delta':{
            'type':'thinking_delta','thinking':'retained partial thought'}})
        if action.api_error:
            yield shared.sse({'type':'error','error':action.api_error
                if isinstance(action.api_error, dict) else {'type':'invalid_request_error','message':'vendor rejected the request'}})
        if action.error:raise action.error
        if action.terminal:
            yield shared.sse({'type':'content_block_stop','index':0})
            yield shared.sse({'type':'message_delta','delta':{'stop_reason':'end_turn'},'usage':{'output_tokens':5}})
            yield shared.sse({'type':'message_stop'})


class BrokenJSON(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"content":['
        raise httpx.RemoteProtocolError('nonstream fallback body broke')


class TestClaudeStreamRecovery(shared.TestCodexStreamRecovery):
    stream_body = AnthropicStream
    retryable_api_error = {'type':'api_error', 'message':'Internal Network Failure'}
    transient_limit_error = {'type':'overloaded_error', 'message':'Try later'}

    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.actions=[];self.calls=0
        def backend(request):
            self.calls+=1
            action=self.actions.pop(0) if self.actions else shared.Stream(terminal=True)
            if isinstance(action,httpx.Response):return action
            return httpx.Response(200,headers={'Content-Type':'text/event-stream'},stream=AnthropicStream(action))
        self.proxy=BridgeProxy(backend_url='http://local-fixture',api_key='fixture',model_name='glm-5.3-flash')
        await self.proxy._client.aclose()
        self.proxy._client=httpx.AsyncClient(transport=httpx.MockTransport(backend))
        self.rec=TrialRecorder(framework='claude-code',trial_id='t')
        self.control=Termination()
        self.proxy.new_trial('t',max_output_tokens=100,recorder=self.rec,control=self.control,
            log_dir=Path(self.tmp.name),allow_native_stream_recovery=True)
        await self.proxy.start();self.client=ClientSession()

    async def call(self, *, stream=True):
        async with self.client.post(f'http://127.0.0.1:{self.proxy._port}/anthropic/v1/messages',
                headers={'Authorization':'Bearer trial-t'},json={'messages':[{'role':'user','content':'test'}],
                'stream':stream,'max_tokens':128000}) as response:
            body=await response.text()
        await self.proxy.drain_trial('t')
        return body

    async def test_nonstream_fallback_can_complete_pending_stream_recovery(self):
        self.actions=[shared.Stream(api_error=self.retryable_api_error),httpx.Response(200,json={
            'id':'m','type':'message','role':'assistant','content':[{'type':'text','text':'OK'}],
            'stop_reason':'end_turn','usage':{'input_tokens':10,'output_tokens':5}})]
        await self.call();await self.call(stream=False)
        self.proxy.finish_stream_recovery('t',agent_exit_code=0)
        self.assertIsNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['client'],'claude_code_native')
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'recovered')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])
        self.assertEqual(self.rec.trace()['total_usage']['output_tokens'],5)
        self.assertEqual(self.rec.trace()['wire_attempts'][0]['client_recovery'],'claude_code_native')

    async def test_broken_nonstream_fallback_still_waits_for_cli_recovery(self):
        self.actions=[shared.Stream(httpx.ReadError('broken SSE')),
            httpx.Response(200,headers={'Content-Type':'application/json'},stream=BrokenJSON())]
        await self.call();await self.call()
        self.assertIsNone(self.control.get())
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'],2)
        await self.call()
        self.assertEqual(self.proxy.stream_recovery_status('t')['outcome'],'recovered')
        self.assertFalse(self.rec.trace()['usage_observation']['output_tokens_complete'])

    async def test_explicit_error_during_nonstream_fallback_remains_pending(self):
        self.actions = [shared.Stream(api_error=self.retryable_api_error),
                        httpx.Response(200, json={'type':'error', 'error':self.retryable_api_error})]
        await self.call()
        await self.call(stream=False)
        self.assertIsNone(self.control.get())
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.proxy.stream_recovery_status('t')['interruptions'], 2)
        self.proxy.finish_stream_recovery('t', agent_exit_code=1)
        self.assertEqual(self.control.get()['reason'], 'upstream_api_error')

    async def test_initial_nonstream_fault_does_not_enable_unsolicited_replay(self):
        self.actions=[httpx.Response(200,headers={'Content-Type':'application/json'},stream=BrokenJSON())]
        await self.call()
        self.assertEqual(self.control.get()['reason'],'upstream_execution_unknown')
        self.assertEqual(self.calls,1)
