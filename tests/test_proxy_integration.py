"""Bridge-proxy integration tests — against a MOCK backend.

No real API, no third-party proxy, no docker: a local aiohttp fake-model server
answers Anthropic / OpenAI-protocol requests with fixed SSE streams and
the proxy (cgbench/bridge_proxy.py) is exercised end-to-end —
interception chain (body guard / single-flight / thinking injection /
budget gate) → same-protocol forwarding → response recording.

Also anchors the messages.json compatibility contract: the recorder's
output must keep the recorded key sets (message keys, content-block types,
reasoning-block fields) captured from a real recorded run.

Run:  python -m unittest tests.test_proxy_integration -v
"""

import asyncio
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# ── Fixed SSE payloads for the fake backend ──────────────────────────────

_ANTHROPIC_STREAM_EVENTS = [
    {"type": "message_start",
     "message": {"id": "msg_fake", "type": "message", "role": "assistant",
                 "content": [], "model": "glm-5.3-flash",
                 "stop_reason": None, "stop_sequence": None,
                 "usage": {"input_tokens": 10, "output_tokens": 0}}},
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "thinking", "thinking": "",
                       "signature": "sig-abc"}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "thinking_delta", "thinking": "let me think"}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "thinking_delta", "thinking": " deeply"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1,
     "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1,
     "delta": {"type": "text_delta", "text": "Hello from fake"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta",
     "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 12}},
    {"type": "message_stop"},
]

_OPENAI_STREAM_CHUNKS = [
    {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
     "model": "deepseek-v4-flash",
     "choices": [{"index": 0, "delta": {"reasoning_content": "thinking "}}]},
    {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
     "model": "deepseek-v4-flash",
     "choices": [{"index": 0, "delta": {"content": "Hi"}}]},
    {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
     "model": "deepseek-v4-flash",
     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
     "model": "deepseek-v4-flash", "choices": [],
     "usage": {"prompt_tokens": 10, "completion_tokens": 8,
               "total_tokens": 18}},
]

#: Field sets captured from a real recorded run (task006/messages.json)
#: — the compatibility contract the recorder must keep.
MESSAGE_KEYS = {"id", "content", "source", "metadata", "internal",
                "perf_metrics", "role"}
REASONING_BLOCK_KEYS = {"internal", "type", "reasoning", "signature",
                        "redacted", "reasoning_tokens"}
BLOCK_TYPES = {"reasoning", "text", "tool_use", "tool_result"}


def _sse(payloads) -> str:
    """Serialize payloads (dicts) into SSE text."""
    return "".join(f"data: {json.dumps(p)}\n\n" for p in payloads)


class _FakeBackend:
    """Local aiohttp fake-model server (Anthropic + OpenAI chat routes)."""

    def __init__(self, *, anthropic_payloads=None, openai_payloads=None,
                 status: int = 200, stream_delay: float = 0.0):
        from aiohttp import web
        self._app = web.Application()
        self._anthropic = anthropic_payloads or _ANTHROPIC_STREAM_EVENTS
        self._openai = openai_payloads or _OPENAI_STREAM_CHUNKS
        self._status = status
        #: > 0 → each Anthropic SSE event is written with this delay
        #: (models a slow upstream whose stream outlives the client).
        self._stream_delay = stream_delay
        self._site = None
        self.port = 0
        self.last_requests: list = []

        # The fake mimics a backend ENDPOINT ROOT: the proxy appends
        # /v1/messages (Anthropic) or /chat/completions|/responses
        # (OpenAI) — same shapes the real endpoints expose.
        self._app.router.add_post("/v1/messages", self._handle_anthropic)
        self._app.router.add_post(
            "/chat/completions", self._handle_openai)
        self._app.router.add_post("/responses", self._handle_responses)

    async def _handle_anthropic(self, request):
        body = await request.json()
        self.last_requests.append(("anthropic", body))
        if self._status != 200:
            return _json_resp({"type": "error",
                               "error": {"type": "api_error",
                                         "message": "fake failure"}},
                              self._status)
        if body.get("stream") is False:
            # Non-streaming Messages body (custom agents) — the proxy
            # must record/account it.
            return _json_resp({
                "id": "msg_ns", "type": "message", "role": "assistant",
                "model": "glm-5.3-flash",
                "content": [{"type": "text", "text": "Hello non-stream"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 6, "output_tokens": 5},
            })
        if self._stream_delay > 0:
            from aiohttp import web
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for p in self._anthropic:
                await resp.write(_sse([p]).encode("utf-8"))
                await asyncio.sleep(self._stream_delay)
            await resp.write_eof()
            return resp
        return _stream_resp(_sse(self._anthropic))

    async def _handle_openai(self, request):
        body = await request.json()
        self.last_requests.append(("openai", body))
        if self._status != 200:
            return _json_resp({"error": {"type": "api_error",
                                         "message": "fake failure"}},
                              self._status)
        if body.get("stream") is False:
            # Non-streaming chat-completions body (custom agents) — the
            # proxy must record/account it.
            return _json_resp({
                "id": "chatcmpl-ns", "object": "chat.completion",
                "model": "deepseek-v4-flash",
                "choices": [{"index": 0,
                             "message": {"role": "assistant",
                                         "content": "Hello non-stream"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 4,
                          "total_tokens": 11},
            })
        return _stream_resp(_sse(self._openai) + "data: [DONE]\n\n")

    async def _handle_responses(self, request):
        body = await request.json()
        self.last_requests.append(("responses", body))
        if self._status != 200:
            return _json_resp({"error": {"type": "api_error",
                                         "message": "fake failure"}},
                              self._status)
        if body.get("stream") is False:
            # Non-streaming Responses body — the proxy must
            # record/account it.
            return _json_resp({
                "id": "resp_ns", "object": "response", "status": "completed",
                "model": "deepseek-v4-flash",
                "output": [{"type": "message", "id": "m1",
                            "role": "assistant",
                            "content": [{"type": "output_text",
                                         "text": "Hello non-stream "
                                                 "responses"}]}],
                "usage": {"input_tokens": 3, "output_tokens": 2,
                          "total_tokens": 5},
            })
        # Full message-item event sequence: real
        # codex+deepseek streams terminate a text item with
        # output_item.added → deltas → output_text.done → output_item.done
        # — the fake models the same shape the proxy's synthetic grace
        # stream now emits.
        _item = {"id": "msg_fake_resp", "type": "message",
                 "role": "assistant",
                 "content": [{"type": "output_text",
                              "text": "Hello from responses",
                              "annotations": []}]}
        events = [
            {"type": "response.created", "response": {"id": "resp_fake"}},
            {"type": "response.output_item.added",
             "output_index": 0, "item": _item},
            {"type": "response.output_text.delta",
             "delta": "Hello from responses"},
            {"type": "response.output_text.done",
             "item_id": "msg_fake_resp", "output_index": 0,
             "text": "Hello from responses"},
            {"type": "response.output_item.done",
             "output_index": 0, "item": _item},
            {"type": "response.completed",
             "response": {"id": "resp_fake",
                          "usage": {"input_tokens": 5, "output_tokens": 3}}},
        ]
        return _stream_resp(_sse(events))

    async def start(self) -> int:
        from aiohttp import web
        runner = web.AppRunner(self._app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self._site = site
        self.port = next(iter(site._server.sockets)).getsockname()[1]
        return self.port

    async def close(self):
        if self._site:
            await self._site.stop()


def _stream_resp(text: str):
    from aiohttp import web
    return web.Response(text=text, status=200,
                        content_type="text/event-stream")


def _json_resp(obj, status=200):
    from aiohttp import web
    return web.json_response(obj, status=status)


async def _setup_proxy(backend: _FakeBackend, *, model="deepseek-v4-flash",
                       max_output_tokens=0, sample_cb=None, log_dir=None):
    """Start fake backend + proxy wired to it; return (proxy, trial_id)."""
    import tempfile
    from pathlib import Path
    from cgbench.bridge_proxy import BridgeProxy
    from cgbench.recorder import TrialRecorder

    if log_dir is None:
        log_dir = Path(tempfile.mkdtemp(prefix="cglog_"))
    port = await backend.start()
    proxy = BridgeProxy(
        backend_url=f"http://127.0.0.1:{port}",
        api_key="test-key", model_name=model,
        max_output_tokens=max_output_tokens,
        sample_cb=sample_cb,
    )
    await proxy.start()
    trial_id = "abc123"
    recorder = TrialRecorder(framework="codex", trial_id=trial_id,
                             model_name=model)
    proxy.new_trial(trial_id, max_output_tokens=max_output_tokens,
                    recorder=recorder, log_dir=log_dir)
    return proxy, trial_id, recorder


class TestProxyAuxRoutes(unittest.TestCase):
    """Aux routes: claude-code startup probes must answer."""

    def test_models_and_count_tokens(self):
        import aiohttp

        async def _go():
            from cgbench.bridge_proxy import BridgeProxy
            from cgbench.recorder import TrialRecorder
            proxy = BridgeProxy(
                backend_url="http://127.0.0.1:1", api_key="k",
                model_name="glm-5.3-flash")
            await proxy.start()
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.get(
                            f"http://127.0.0.1:{proxy._port}/v1/models") as r:
                        self.assertEqual(r.status, 200)
                        data = await r.json()
                        ids = [m["id"] for m in data.get("data", [])]
                        self.assertIn("glm-5.3-flash", ids)
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages/count_tokens",
                            json={"messages": [{"role": "user",
                                                "content": "hi"}]}) as r:
                        self.assertEqual(r.status, 200)
                        body = await r.json()
                        self.assertGreaterEqual(body.get("input_tokens", 0), 1)
            finally:
                await proxy.close()

        asyncio.run(_go())


class TestProxySingleFlight(unittest.TestCase):
    """Single-flight as a SERIALIZER: concurrent requests to one
    trial are queued, not 429-rejected (codex fires its next request
    while the previous response's deepseek thinking tail is still
    draining; a 429 burst exhausts its retry limit and crashes the
    whole run)."""

    def test_concurrent_requests_serialized(self):
        import aiohttp

        async def _go():
            backend = _FakeBackend(stream_delay=0.4)  # ~3.2s per stream
            proxy, trial_id, _ = await _setup_proxy(backend)
            try:
                async def _one():
                    async with aiohttp.ClientSession() as sess:
                        async with sess.post(
                                f"http://127.0.0.1:{proxy._port}"
                                "/anthropic/v1/messages",
                                headers={"x-api-key": f"trial-{trial_id}"},
                                json={"model": "glm-5.3-flash",
                                      "max_tokens": 100,
                                      "messages": [{"role": "user",
                                                    "content": "hi"}]}) as r:
                            return r.status, await r.text()
                # Fire two at once: BOTH must succeed — the second waits
                # for the first (never a 429).
                results = await asyncio.gather(_one(), _one(),
                                               return_exceptions=True)
                statuses = [s for s, _ in results
                            if isinstance(s, int)]
                self.assertEqual(statuses, [200, 200],
                                 f"concurrent requests must be "
                                 f"serialized, got {statuses}")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestProxyForwardAnthropic(unittest.TestCase):
    """Anthropic route: passthrough + thinking injection + recording."""

    def test_forward_and_record(self):
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="deepseek-v4-flash")
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers={"x-api-key": f"trial-{trial_id}"},
                            json={"model": "glm-5.3-flash",
                                  "max_tokens": 32000,
                                  "messages": [{"role": "user",
                                                "content": "hi"}]}) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        # SSE passthrough: fake events reached the client.
                        self.assertIn("thinking_delta", text)
                        self.assertIn("Hello from fake", text)

                # Thinking injection: deepseek + enabled → body carries it.
                _, req_body = backend.last_requests[-1]
                self.assertIn("thinking", req_body)
                self.assertEqual(
                    req_body["thinking"]["type"], "enabled")
                self.assertNotIn('budget_tokens',req_body['thinking'])
                # DeepSeek control layer (2026-10-06): the bridge pins
                # the strength (the client sent none) and ENFORCES the
                # harness cap (the client sent 32000 — overwritten).
                self.assertEqual(req_body["output_config"], {"effort": "max"})
                self.assertNotIn("reasoning_effort", req_body)
                self.assertEqual(req_body["max_tokens"], 128000)

                # Recording: assistant message with reasoning block.
                msgs = recorder.messages()
                self.assertTrue(msgs, "recorder must capture messages")
                asst = [m for m in msgs if m.get("role") == "assistant"]
                self.assertTrue(asst, "assistant message recorded")
                blocks = asst[-1].get("content") or []
                types = {b.get("type") for b in blocks
                         if isinstance(b, dict)}
                self.assertIn("reasoning", types)
                self.assertIn("text", types)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())

    def test_uncategorized_model_no_injection(self):
        """A model outside every policy family (deepseek / glm / qwen)
        must leave the request body untouched — the explicit parameter
        policy (cgbench/param_policy.py) is family-scoped, not a
        blanket rewrite.  (The previous version of this test used a
        glm-* name under the old deepseek-only injection; glm is now
        DELIBERATELY pinned by the policy — see param_policy tests.)"""
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, _ = await _setup_proxy(
                backend, model="mistral-medium")
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers={"x-api-key": f"trial-{trial_id}"},
                            json={"model": "mistral-medium",
                                  "max_tokens": 100,
                                  "messages": [{"role": "user",
                                                "content": "hi"}]}) as r:
                        self.assertEqual(r.status, 200)
                        await r.text()
                _, req_body = backend.last_requests[-1]
                self.assertNotIn("thinking", req_body,
                                 "uncategorized model must not inject")
                self.assertNotIn("temperature", req_body,
                                 "uncategorized model must not inject")
                self.assertNotIn("top_p", req_body,
                                 "uncategorized model must not inject")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestProxyOpenAI(unittest.TestCase):
    """OpenAI chat route: passthrough + recording."""


    def test_responses_route_forward_and_record(self):
        """codex's Responses route (2026-09-01 — previously untested
        end-to-end): same-protocol passthrough + usage accounting into
        the cap gate + recording via the Responses aggregator."""
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="deepseek-v4-flash",
                max_output_tokens=100000)
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/openai/v1/responses",
                            headers={"Authorization":
                                     f"Bearer trial-{trial_id}"},
                            json={"model": "deepseek-v4-flash",
                                  "input": "hi"}) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("Hello from responses", text)
                # The fake completed event reports 5 input / 3 output.
                gate = proxy._trials[trial_id].gate
                self.assertEqual(gate.prompt_tokens, 5)
                self.assertEqual(gate.completion_tokens, 3)
                msgs = recorder.messages()
                asst = [m for m in msgs if m.get("role") == "assistant"]
                self.assertTrue(asst)
                types = {b.get("type") for b in (asst[-1].get("content")
                                                 or [])}
                self.assertIn("text", types)
                # The request side MUST be recorded too
                # — the Responses body carries ``input``, not
                # ``messages``; before the fix codex requests left no
                # trace in messages.json.
                users = [m for m in msgs if m.get("role") == "user"]
                self.assertTrue(users, "Responses request side recorded")
                self.assertEqual(users[-1]["content"], "hi")
                # codex sends no per-call cap at all, so
                # with the field absent the BACKEND default decides
                # (that relay answers 32768 — a quarter of the harness's 128K)
                # and long reasoning turns end status=incomplete.  The
                # bridge pins the harness cap on the way out.
                from cgbench.config import DEFAULT_MAX_TOKENS
                _fwd = backend.last_requests[-1][1]
                self.assertEqual(_fwd["max_output_tokens"],
                                 DEFAULT_MAX_TOKENS)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())

    def test_responses_explicit_cap_not_overwritten(self):
        """The injected cap fills an ABSENT field only — a client that
        pins its own ``max_output_tokens`` (custom agents may) keeps
        it.  Non-matrix family: for the POLICY families (GLM/Qwen,
        DeepSeek since 2026-10-06) the cap is a harness contract and a
        client value is overwritten (see the param_policy tests)."""
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="mistral-medium")
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/openai/v1/responses",
                            headers={"Authorization":
                                     f"Bearer trial-{trial_id}"},
                            json={"model": "mistral-medium",
                                  "input": "hi",
                                  "max_output_tokens": 4096}) as r:
                        self.assertEqual(r.status, 200)
                        await r.text()
                self.assertEqual(
                    backend.last_requests[-1][1]["max_output_tokens"],
                    4096)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestProxyNonStream(unittest.TestCase):
    """Non-streaming requests (custom agents — the shipped
    minimal_agent.py example is non-streaming): the bridge must record
    the response AND account its usage, so messages.json / the cap gate
    / the progress sampler work for the custom-agent path."""


    def test_non_stream_anthropic_recorded_and_accounted(self):
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="glm-5.3-flash", max_output_tokens=100000)
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers={"x-api-key": f"trial-{trial_id}"},
                            json={"model": "glm-5.3-flash",
                                  "stream": False,
                                  "messages": [{"role": "user",
                                                "content": "hi"}]}) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("Hello non-stream", text)
                gate = proxy._trials[trial_id].gate
                self.assertEqual(gate.prompt_tokens, 6)
                self.assertEqual(gate.completion_tokens, 5)
                asst = [m for m in recorder.messages()
                        if m.get("role") == "assistant"]
                self.assertTrue(asst)
                self.assertEqual(
                    asst[-1]["content"][0]["text"], "Hello non-stream")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())

    def test_non_stream_responses_recorded_and_accounted(self):
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="deepseek-v4-flash",
                max_output_tokens=100000)
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/openai/v1/responses",
                            headers={"Authorization":
                                     f"Bearer trial-{trial_id}"},
                            json={"model": "deepseek-v4-flash",
                                  "stream": False,
                                  "input": "hi"}) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("Hello non-stream responses", text)
                gate = proxy._trials[trial_id].gate
                self.assertEqual(gate.prompt_tokens, 3)
                self.assertEqual(gate.completion_tokens, 2)
                asst = [m for m in recorder.messages()
                        if m.get("role") == "assistant"]
                self.assertTrue(asst)
                self.assertEqual(
                    asst[-1]["content"][0]["text"],
                    "Hello non-stream responses")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestProxyOutputCap(unittest.TestCase):
    """Output-token cap on the proxy: grace turn then cutoff.

    The fake backend reports 12 output tokens per Anthropic response, so
    with a cap of 20: request 1 forwarded (12 < 20), request 2 forwarded
    (still 12 < 20 at gate time; reaches 24), request 3 grace
    (24 >= 20), request 4 cutoff.
    """

    def test_grace_then_cutoff(self):
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="glm-5.3-flash", max_output_tokens=20)
            try:
                async with aiohttp.ClientSession() as sess:
                    headers = {"x-api-key": f"trial-{trial_id}"}
                    payload = {"model": "glm-5.3-flash", "max_tokens": 100,
                               "messages": [{"role": "user",
                                             "content": "hi"}]}
                    # Requests 1–2: forwarded (12, then 24 cumulative).
                    for _ in range(2):
                        async with sess.post(
                                f"http://127.0.0.1:{proxy._port}"
                                "/anthropic/v1/messages",
                                headers=headers, json=payload) as r:
                            self.assertEqual(r.status, 200)
                            text = await r.text()
                            self.assertIn("Hello from fake", text)
                    # Request 3: 24 >= 20 → grace (synthetic CAP SSE).
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers=headers, json=payload) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("OUTPUT TOKEN CAP REACHED", text)
                    # Request 4: grace already given → cutoff (429).
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers=headers, json=payload) as r:
                        self.assertEqual(r.status, 429)
                        await r.text()
                # Grace message recorded as an assistant turn.
                msgs = recorder.messages()
                self.assertTrue(any(
                    "OUTPUT TOKEN CAP REACHED" in str(m.get("content"))
                    for m in msgs))
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


    def test_responses_route_grace_shape(self):
        """codex (Responses API) hitting the cap must receive a
        RESPONSES-shaped grace turn — chat-completions SSE would be
        dropped by the Responses parser and the grace message would
        never reach the agent (2026-09-01)."""
        import aiohttp

        async def _go():
            backend = _FakeBackend()
            # Fake responses stream reports 3 output tokens per turn.
            proxy, trial_id, _ = await _setup_proxy(
                backend, model="deepseek-v4-flash", max_output_tokens=5)
            try:
                async with aiohttp.ClientSession() as sess:
                    headers = {"x-api-key": f"trial-{trial_id}"}
                    payload = {"model": "deepseek-v4-flash",
                               "input": "hi"}
                    url = (f"http://127.0.0.1:{proxy._port}"
                           "/openai/v1/responses")
                    # Request 1 (0 < 5 → forward, +3), request 2
                    # (3 < 5 → forward, +6), request 3 (6 >= 5 → grace),
                    # request 4 → cutoff.
                    for _ in range(2):
                        async with sess.post(url, headers=headers,
                                             json=payload) as r:
                            self.assertEqual(r.status, 200)
                            await r.text()
                    async with sess.post(url, headers=headers,
                                         json=payload) as r:
                        self.assertEqual(r.status, 200)
                        text = await r.text()
                        self.assertIn("response.completed", text)
                        self.assertIn("OUTPUT TOKEN CAP REACHED", text)
                        self.assertNotIn("chat.completion", text,
                                         "grace must be Responses-shaped, "
                                         "not chat-shaped")
                        # The message-item event sequence must be
                        # complete (a strict Responses client may treat a
                        # delta-without-item stream as malformed).
                        self.assertIn("response.output_item.added", text)
                        self.assertIn("response.output_text.done", text)
                        self.assertIn("response.output_item.done", text)
                    async with sess.post(url, headers=headers,
                                         json=payload) as r:
                        self.assertEqual(r.status, 429)
                gate = proxy._trials[trial_id].gate
                self.assertTrue(gate.exceeded)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())

    def test_chat_grace_with_dangling_turn_no_false_event(self):
        """The chat-completions grace synthesis
        must NOT emit a response event when the previous stream left the
        turn dangling (incomplete stream → _turn_open still True) — that
        would fabricate a 0/0-token event with a stale latency anchor in
        trace.json.  The anthropic/responses branches pass
        emit_event=False; the chat branch must too."""
        import asyncio

        from cgbench.recorder import TrialRecorder

        async def _go():
            backend = _FakeBackend()
            proxy, trial_id, _ = await _setup_proxy(
                backend, model="glm-5.3-flash", max_output_tokens=5)
            try:
                rec = TrialRecorder(framework="claude-code",
                                    trial_id="t1")
                # Simulate the dangling turn: request recorded, response
                # never flushed (drain timeout / upstream error).
                rec.begin_turn()
                rec.record_request({"model": "glm-5.3-flash",
                                    "messages": [{"role": "user",
                                                  "content": "hi"}]},
                                   protocol="openai")
                sse = proxy._cap_sse(protocol="openai-responses", recorder=rec)
                self.assertIn("OUTPUT TOKEN CAP REACHED", sse)
                evs = rec.trace()["events"]
                self.assertEqual([e["action"] for e in evs], ["request"],
                                 "grace must not pair with the dangling "
                                 "request to fabricate a response event")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestProxyClientDisconnect(unittest.TestCase):
    """codex-style early disconnect: the client closes the connection
    after consuming response content and immediately sends the next
    request.  The bridge must abort the upstream drain and release the
    single-flight so the next request is NOT 429'd (regression: codex +
    deepseek crashed on sustained single-flight 429s while the previous
    response's thinking tail was still draining, 2026-08-31)."""

    def test_next_request_not_rejected_after_disconnect(self):
        import aiohttp

        async def _go():
            # A slow stream (~4s total): without the disconnect-aware
            # relay the upstream drain holds the single-flight long
            # after the client moved on.
            backend = _FakeBackend(stream_delay=0.5)
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="deepseek-v4-flash",
                max_output_tokens=100000)
            try:
                async with aiohttp.ClientSession() as sess:
                    headers = {"x-api-key": f"trial-{trial_id}"}
                    payload = {"model": "deepseek-v4-flash",
                               "max_tokens": 100,
                               "messages": [{"role": "user",
                                             "content": "hi"}]}
                    url = (f"http://127.0.0.1:{proxy._port}"
                           "/anthropic/v1/messages")
                    # Request 1: read the first event, then close the
                    # connection (codex-style early exit).
                    async with sess.post(url, headers=headers,
                                         json=payload) as r:
                        self.assertEqual(r.status, 200)
                        await r.content.read(60)
                    # Let the bridge's disconnect poll (0.2s) fire.
                    await asyncio.sleep(0.5)
                    # Request 2 on a fresh connection: must be
                    # forwarded, not 429'd by a held single-flight.
                    async with sess.post(url, headers=headers,
                                         json=payload) as r2:
                        self.assertEqual(r2.status, 200)
                        text = await r2.text()
                        self.assertIn("Hello from fake", text)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())

    def test_disconnect_drain_still_accounts_usage(self):
        """A codex-style early close must NOT lose the response's usage:
        the relay drains the upstream remainder (2026-09-01) so the
        trailer (message_delta usage, arriving at stream END) still
        reaches the gate — without the drain, this response's output
        tokens silently vanish from the cap and the progress-curve
        x-axis (regression for the primary codex + deepseek path)."""
        import aiohttp

        async def _go():
            backend = _FakeBackend(stream_delay=0.5)
            proxy, trial_id, recorder = await _setup_proxy(
                backend, model="deepseek-v4-flash",
                max_output_tokens=100000)
            try:
                async with aiohttp.ClientSession() as sess:
                    headers = {"x-api-key": f"trial-{trial_id}"}
                    payload = {"model": "deepseek-v4-flash",
                               "max_tokens": 100,
                               "messages": [{"role": "user",
                                             "content": "hi"}]}
                    url = (f"http://127.0.0.1:{proxy._port}"
                           "/anthropic/v1/messages")
                    # Request 1: read the first event, then close the
                    # connection (codex-style early exit).
                    async with sess.post(url, headers=headers,
                                         json=payload) as r:
                        self.assertEqual(r.status, 200)
                        await r.content.read(60)
                # Give the relay time to detect the disconnect and drain
                # the remaining ~5s of upstream (11 events × 0.5s).
                await asyncio.sleep(7.0)
                gate = proxy._trials[trial_id].gate
                self.assertEqual(gate.completion_tokens, 12,
                                 "usage trailer must be counted despite "
                                 "the early client close")
                self.assertTrue(
                    any(m.get("role") == "assistant"
                        for m in recorder.messages()),
                    "assistant message must still be recorded")
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())




class TestProxyUpstreamError(unittest.TestCase):
    """Upstream non-200: shaped error relayed + error record written."""

    def test_upstream_500_relayed(self):
        import aiohttp
        import tempfile
        from pathlib import Path

        async def _go():
            # The bridge-log directory travels with the trial (never a
            # process global — 2026-09-01): the upstream 500 must leave
            # an evidence record there.
            log_dir = Path(tempfile.mkdtemp(prefix="cglog_"))
            backend = _FakeBackend(status=500)
            proxy, trial_id, _ = await _setup_proxy(
                backend, model="glm-5.3-flash", log_dir=log_dir)
            proxy._CONN_RETRIES = 0  # This case checks final-error logging; retry timing has its own tests.
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.post(
                            f"http://127.0.0.1:{proxy._port}"
                            "/anthropic/v1/messages",
                            headers={"x-api-key": f"trial-{trial_id}"},
                            json={"model": "glm-5.3-flash",
                                  "max_tokens": 100,
                                  "messages": [{"role": "user",
                                                "content": "hi"}]}) as r:
                        self.assertEqual(r.status, 500)
                        body = await r.json()
                        self.assertEqual(body["type"], "error")
                _log = log_dir / f"{trial_id}.errors.jsonl"
                self.assertTrue(_log.exists(),
                                "upstream 500 must be recorded in the "
                                "per-trial bridge log")
                _content = _log.read_text(encoding="utf-8")
                self.assertIn("upstream", _content)
            finally:
                await proxy.close()
                await backend.close()

        asyncio.run(_go())


class TestRecorderCompatibility(unittest.TestCase):
    """The messages.json compatibility contract (recorded field sets)."""

    def test_anthropic_aggregation_matches_contract(self):
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="glm-5.3-flash")
        for ev in _ANTHROPIC_STREAM_EVENTS:
            agg.on_event(ev)
        msg = agg.message()
        self.assertEqual(set(msg.keys()), MESSAGE_KEYS,
                         "message keys must match the recorded contract")
        blocks = msg["content"]
        types = {b.get("type") for b in blocks}
        self.assertTrue(types <= BLOCK_TYPES, f"block types {types}")
        rblocks = [b for b in blocks if b.get("type") == "reasoning"]
        self.assertTrue(rblocks)
        self.assertEqual(set(rblocks[0].keys()), REASONING_BLOCK_KEYS,
                         "reasoning block keys must match the recorded shape")
        self.assertEqual(rblocks[0]["reasoning"], "let me think deeply")
        self.assertFalse(rblocks[0]["redacted"])
        self.assertGreaterEqual(rblocks[0]["reasoning_tokens"], 0)

    def test_anthropic_input_tokens_from_message_delta(self):
        """Relay variant shape: ``message_start`` reports
        ``input_tokens: 0`` and the real count — split into uncached +
        cache counters — arrives only on ``message_delta``.  Reading
        only message_start recorded input_tokens=3 for a ~25M-token
        claude-code conversation."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="openai/gpt-5.6-luna")
        agg.on_event({"type": "message_start", "message": {
            "usage": {"input_tokens": 0, "output_tokens": 0}}})
        self.assertEqual(agg.input_tokens, 0)
        agg.on_event({"type": "message_delta", "usage": {
            "input_tokens": 3, "cache_creation_input_tokens": 42020,
            "cache_read_input_tokens": 0, "output_tokens": 5}})
        self.assertEqual(agg.input_tokens, 42023)
        self.assertEqual(agg.output_tokens, 5)

    def test_anthropic_input_tokens_include_cache_counters(self):
        """Anthropic semantics: ``input_tokens`` EXCLUDES the cache
        counters (deepseek: input_tokens=21 + cache_read=40064 for a
        40085-token prompt) — the prompt total is their sum, which is
        also what the OpenAI path reports as ``prompt_tokens``."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="deepseek-v4-flash")
        agg.on_event({"type": "message_start", "message": {
            "usage": {"input_tokens": 21,
                      "cache_read_input_tokens": 40064,
                      "output_tokens": 0}}})
        self.assertEqual(agg.input_tokens, 40085)
        agg.on_event({"type": "message_delta", "usage": {
            "input_tokens": 21, "cache_read_input_tokens": 40064,
            "output_tokens": 16}})
        self.assertEqual(agg.input_tokens, 40085)

    def test_anthropic_delta_without_input_keeps_start_value(self):
        """A ``message_delta`` carrying only output usage must not
        clobber the input count read from ``message_start``."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="m")
        agg.on_event({"type": "message_start", "message": {
            "usage": {"input_tokens": 40, "output_tokens": 0}}})
        agg.on_event({"type": "message_delta",
                      "usage": {"output_tokens": 7}})
        self.assertEqual(agg.input_tokens, 40)
        self.assertEqual(agg.output_tokens, 7)


    def test_redacted_thinking_normalized(self):
        from cgbench.recorder import normalize_request_message
        msg = normalize_request_message(
            {"role": "assistant",
             "content": [{"type": "redacted_thinking",
                          "data": "secret", "signature": "s1"}]},
            protocol="anthropic")
        blocks = msg["content"]
        self.assertEqual(blocks[0]["type"], "reasoning")
        self.assertTrue(blocks[0]["redacted"])
        self.assertEqual(blocks[0]["signature"], "s1")

    def test_request_thinking_tokens_extracted(self):
        """Request-side Anthropic thinking blocks
        carry ``thinking_tokens`` on backends that echo it (deepseek) —
        the normalized reasoning block must keep it (it used to be
        dropped, making CoT token metadata asymmetric with the response
        side)."""
        from cgbench.recorder import normalize_request_message
        msg = normalize_request_message(
            {"role": "assistant",
             "content": [{"type": "thinking", "thinking": "hmm",
                          "signature": "s9",
                          "thinking_tokens": 42}]},
            protocol="anthropic")
        blk = msg["content"][0]
        self.assertEqual(blk["type"], "reasoning")
        self.assertEqual(blk["reasoning"], "hmm")
        self.assertEqual(blk["signature"], "s9")
        self.assertEqual(blk["reasoning_tokens"], 42)

    def test_responses_input_item_normalized(self):
        """codex requests carry ``input`` items — each
        shape must land in the recorded message shape so the tool-call chain
        survives."""
        from cgbench.recorder import normalize_responses_item
        # message item (input_text block → text block)
        m = normalize_responses_item(
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "solve"}]})
        self.assertEqual(m["role"], "user")
        self.assertEqual(m["content"][0]["type"], "text")
        self.assertEqual(m["content"][0]["text"], "solve")
        # plain role object without "type" (API tolerates it)
        p = normalize_responses_item({"role": "user", "content": "hi"})
        self.assertEqual(p["role"], "user")
        self.assertEqual(p["content"], "hi")
        # function_call → assistant tool_use + top-level tool_calls
        fc = normalize_responses_item(
            {"type": "function_call", "call_id": "call_1",
             "name": "Bash", "arguments": '{"cmd": "ls"}'})
        self.assertEqual(fc["role"], "assistant")
        self.assertEqual(fc["content"][0]["type"], "tool_use")
        self.assertEqual(fc["content"][0]["name"], "Bash")
        self.assertEqual(fc["content"][0]["input"], {"cmd": "ls"})
        self.assertEqual(fc["tool_calls"][0]["function"]["name"], "Bash")
        # function_call_output → tool message with call id
        fo = normalize_responses_item(
            {"type": "function_call_output", "call_id": "call_1",
             "output": "file.py"})
        self.assertEqual(fo["role"], "tool")
        self.assertEqual(fo["tool_call_id"], "call_1")
        self.assertEqual(fo["content"], "file.py")
        # reasoning summary → reasoning block
        r = normalize_responses_item(
            {"type": "reasoning",
             "summary": [{"type": "summary_text", "text": "think"}]})
        self.assertEqual(r["role"], "assistant")
        self.assertEqual(r["content"][0]["type"], "reasoning")
        self.assertEqual(r["content"][0]["reasoning"], "think")
        # unknown item type preserved verbatim (lossless rule)
        u = normalize_responses_item({"type": "weird", "x": 1})
        self.assertEqual(u["content"], [{"type": "weird", "x": 1}])

    def test_record_request_responses_input(self):
        """record_request with protocol='openai-responses' reads ``input``
        (string or item list) — the old messages-only read recorded
        nothing on the codex path."""
        from cgbench.recorder import TrialRecorder
        rec = TrialRecorder(framework="codex", trial_id="t1")
        rec.record_request({"input": "hi"}, protocol="openai-responses")
        msgs = rec.messages()
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[0]["content"], "hi")
        # item list incl. tool-call chain
        rec2 = TrialRecorder(framework="codex", trial_id="t2")
        rec2.record_request(
            {"input": [
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "solve"}]},
                {"type": "function_call", "call_id": "c1", "name": "Bash",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1",
                 "output": "ok"},
            ]},
            protocol="openai-responses")
        m2 = rec2.messages()
        self.assertEqual([m["role"] for m in m2],
                         ["user", "assistant", "tool"])
        self.assertEqual(m2[1]["content"][0]["name"], "Bash")
        self.assertEqual(m2[2]["tool_call_id"], "c1")

    def test_trace_shape(self):
        from cgbench.recorder import TrialRecorder
        rec = TrialRecorder(framework="codex", trial_id="t1",
                            model_name="m")
        rec.add_usage(10, 5)
        t = rec.trace()
        self.assertEqual(
            set(t.keys()),
            {"framework", "strategy", "environment", "max_steps",
             "trial_id", "total_usage", "events", "request_attempts",
             "usage_observation", "recording_failures", "wire_attempts"})
        self.assertEqual(t["total_usage"]["input_tokens"], 10)
        self.assertEqual(t["total_usage"]["output_tokens"], 5)

    def test_trace_response_events_carry_tokens_and_latency(self):
        """trace.json events include a per-turn
        RESPONSE event with usage + latency (the README documents these
        per-step fields; the events used to hold only 'request' steps)."""
        from cgbench.recorder import TrialRecorder
        rec = TrialRecorder(framework="codex", trial_id="t1")
        rec.begin_turn()
        rec.record_request({"messages": [{"role": "user",
                                          "content": "hi"}]},
                           protocol="openai")
        rec.record_response(TrialRecorder.make_message_for_text("ok"),
                            input_tokens=5, output_tokens=3)
        evs = rec.trace()["events"]
        self.assertEqual([e["action"] for e in evs],
                         ["request", "response"])
        resp = evs[-1]
        self.assertEqual(resp["tokens"],
                         {"input_tokens": 5, "output_tokens": 3})
        self.assertIsInstance(resp["latency_ms"], (int, float))
        self.assertGreaterEqual(resp["latency_ms"], 0)
        # synthetic grace turn: the message is recorded but no event is
        # emitted — there is no request to pair it with.
        rec2 = TrialRecorder(framework="claude-code", trial_id="t2")
        rec2.record_response(TrialRecorder.make_message_for_text("CAP"))
        self.assertEqual(rec2.trace()["events"], [])

    def test_redacted_thinking_stream_aggregated(self):
        """Response-side redacted_thinking blocks are
        aggregated (they used to be silently dropped — request-side
        normalization already handled them)."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="m")
        for ev in [
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "redacted_thinking",
                               "signature": "s1", "data": "AAAA"}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "redacted_thinking_delta",
                       "data": "BBBB"}},
            {"type": "content_block_stop", "index": 0},
        ]:
            agg.on_event(ev)
        msg = agg.message()
        rblocks = [b for b in msg["content"]
                   if b.get("type") == "reasoning"]
        self.assertEqual(len(rblocks), 1)
        self.assertTrue(rblocks[0]["redacted"])
        self.assertEqual(rblocks[0]["reasoning"], "AAAABBBB")
        self.assertEqual(rblocks[0]["signature"], "s1")

    def test_non_stream_anthropic_body_recorded(self):
        """A non-streaming Messages body feeds the
        Anthropic aggregator (text / thinking / tool_use blocks +
        usage)."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="m")
        agg.on_nonstream({
            "content": [
                {"type": "thinking", "thinking": "plan",
                 "signature": "sig", "thinking_tokens": 7},
                {"type": "text", "text": "answer"},
            ],
            "usage": {"input_tokens": 11, "output_tokens": 9},
        })
        self.assertEqual(agg.input_tokens, 11)
        self.assertEqual(agg.output_tokens, 9)
        types = [b.get("type") for b in agg.message()["content"]]
        self.assertEqual(types, ["reasoning", "text"])
        r = agg.message()["content"][0]
        self.assertEqual(r["reasoning"], "plan")
        self.assertEqual(r["signature"], "sig")
        self.assertEqual(r["reasoning_tokens"], 7)

    def test_non_stream_anthropic_usage_sums_cache(self):
        """The non-stream path shares the prompt-token rule: a cached
        non-streaming body must not report just the uncached remainder."""
        from cgbench.recorder import AnthropicStreamAggregator
        agg = AnthropicStreamAggregator(model="m")
        agg.on_nonstream({
            "content": [{"type": "text", "text": "answer"}],
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 995,
                      "output_tokens": 2},
        })
        self.assertEqual(agg.input_tokens, 1000)
        self.assertEqual(agg.output_tokens, 2)


    def test_non_stream_responses_body_recorded(self):
        """A non-streaming Responses body feeds the
        Responses aggregator (output items + usage)."""
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        agg.on_nonstream({
            "output": [
                {"type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "think"}]},
                {"type": "message", "id": "m1", "role": "assistant",
                 "content": [{"type": "output_text", "text": "ans"}]},
                {"type": "function_call", "id": "fc1", "call_id": "c1",
                 "name": "Bash", "arguments": "{\"cmd\": \"ls\"}"},
            ],
            "usage": {"input_tokens": 4, "output_tokens": 6},
        })
        self.assertEqual(agg.input_tokens, 4)
        self.assertEqual(agg.output_tokens, 6)
        msg = agg.message()
        types = [b.get("type") for b in msg["content"]]
        self.assertEqual(types, ["reasoning", "text", "tool_use"])
        self.assertEqual(msg["content"][2]["input"], {"cmd": "ls"})


    def test_record_request_system_and_tools(self):
        """The Anthropic `system` field is recorded
        as a system-role message, and the turn's toolset (visible tools
        + architecture-stripped names) lands on the trace request
        event."""
        from cgbench.recorder import TrialRecorder
        from cgbench.wire import strip_spawn_tools, stripped_tool_names
        # Mirror the handler flow: stripped_tools from the PRE-strip
        # body, tools recorded from the POST-strip body (what the model
        # actually sees).
        _raw = {"system": "You are solving a code golf task.",
                "tools": [{"name": "Bash"}, {"name": "WebSearch"}],
                "messages": [{"role": "user", "content": "hi"}]}
        rec = TrialRecorder(framework="claude-code", trial_id="t1")
        rec.begin_turn()
        rec.record_request(
            strip_spawn_tools(_raw), protocol="anthropic",
            stripped_tools=stripped_tool_names(_raw))
        msgs = rec.messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "You are solving a code golf task.")
        self.assertEqual(msgs[1]["role"], "user")
        ev = rec.trace()["events"][-1]
        self.assertEqual(ev["tools"], ["Bash"])
        self.assertEqual(ev["stripped_tools"], ["WebSearch"])
        # system as a block list (Anthropic text blocks)
        rec2 = TrialRecorder(framework="claude-code", trial_id="t2")
        rec2.begin_turn()
        rec2.record_request(
            {"system": [{"type": "text", "text": "sys text"}],
             "messages": []},
            protocol="anthropic")
        self.assertEqual(rec2.messages()[0]["content"][0]["text"],
                         "sys text")

    def test_record_request_responses_instructions(self):
        """The Responses `instructions` field is
        recorded as a system-role message on the codex path."""
        from cgbench.recorder import TrialRecorder
        rec = TrialRecorder(framework="codex", trial_id="t1")
        rec.begin_turn()
        rec.record_request({"instructions": "solve it", "input": "hi"},
                           protocol="openai-responses")
        msgs = rec.messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "solve it")
        self.assertEqual(msgs[1]["role"], "user")

    def test_normalize_openai_reasoning_history(self):
        """OpenAI-style reasoning in request
        history — a `reasoning` content block and a top-level
        `reasoning_content` — is normalized to the recorded reasoning
        shape."""
        from cgbench.recorder import normalize_request_message
        # reasoning content block
        m = normalize_request_message(
            {"role": "assistant",
             "content": [{"type": "reasoning", "reasoning": "think"},
                         {"type": "text", "text": "ans"}]},
            protocol="openai")
        self.assertEqual(m["content"][0]["type"], "reasoning")
        self.assertEqual(m["content"][0]["reasoning"], "think")
        # top-level reasoning_content (deepseek chat history)
        m2 = normalize_request_message(
            {"role": "assistant", "content": "ans",
             "reasoning_content": "deep think"},
            protocol="openai")
        self.assertEqual(m2["content"][0]["type"], "reasoning")
        self.assertEqual(m2["content"][0]["reasoning"], "deep think")
        self.assertEqual(m2["content"][1]["type"], "text")


if __name__ == "__main__":
    unittest.main(verbosity=2)
