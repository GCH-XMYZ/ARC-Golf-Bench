"""Regression tests for the 2.1.1 reasoning/compaction audit (no vendor API)."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path


class TestRecordingRegressions(unittest.TestCase):
    def test_raw_and_summary_are_not_double_counted(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        agg.on_chunk({"type": "response.reasoning_text.delta", "item_id": "rs", "delta": "same"})
        agg.on_chunk({"type": "response.reasoning_summary_text.delta", "item_id": "rs", "delta": "same"})
        msg = agg.message()
        self.assertEqual(msg["content"][0]["reasoning"], "same")
        self.assertEqual(msg["metadata"]["reasoning_text_channel"], "reasoning_text")

    def test_terminal_response_output_recovers_reasoning(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        agg.on_chunk({"type": "response.completed", "response": {"status": "completed", "output": [
            {"id": "rs", "type": "reasoning", "summary": [{"type": "summary_text", "text": "terminal"}]}]}})
        self.assertEqual(agg.message()["content"][0]["reasoning"], "terminal")

    def test_history_preserves_encrypted_reasoning(self):
        from cgbench.recorder import normalize_responses_item
        item = {"type": "reasoning", "id": "rs_test", "summary": [],
                "encrypted_content": "opaque-test-ciphertext"}
        msg = normalize_responses_item(item)
        self.assertEqual((msg.get("metadata") or {}).get("wire_item"), item)

    def test_latency_uses_monotonic_clock(self):
        from unittest.mock import patch
        from cgbench.recorder import TrialRecorder
        rec = TrialRecorder(framework="codex", trial_id="clock")
        with patch("cgbench.recorder.time.time", side_effect=[100, 100, 99, 99]), \
             patch("cgbench.recorder.time.monotonic", side_effect=[10, 10.25]):
            rec.begin_turn()
            rec.record_response(rec.make_message_for_text("ok"))
        self.assertEqual(rec.trace()["events"][-1]["latency_ms"], 250.0)

    def test_terminal_reasoning_only_is_recovered(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        item = {"type": "reasoning", "id": "rs_test", "summary": [],
                "content": [{"type": "reasoning_text", "text": "terminal thought"}],
                "encrypted_content": "opaque-test-ciphertext"}
        agg.on_chunk({"type": "response.output_item.done", "item": item})
        msg = agg.message()
        self.assertEqual(msg["content"][0]["reasoning"], "terminal thought")
        self.assertEqual(msg["metadata"]["reasoning_items"], [item])

    def test_terminal_summary_not_duplicated(self):
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = OpenAIResponsesStreamAggregator()
        agg.on_chunk({"type": "response.reasoning_summary_text.delta",
                      "item_id": "rs1", "summary_index": 0, "delta": "sum"})
        agg.on_chunk({"type": "response.reasoning_summary_text.done",
                      "item_id": "rs1", "summary_index": 0, "text": "summary"})
        agg.on_chunk({"type": "response.output_item.done", "item": {
            "type": "reasoning", "id": "rs1", "summary": [
                {"type": "summary_text", "text": "summary"}]}})
        msg = agg.message()
        self.assertEqual(msg["content"][0]["reasoning"], "summary")

class TestObservation(unittest.TestCase):
    def test_http_200_with_error_event_is_not_a_success(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = WireObservation(OpenAIResponsesStreamAggregator())
        agg.on_chunk({"error": {"message": "unsupported effort"}, "status_code": 400})
        msg = agg.message()
        self.assertFalse(msg["metadata"]["wire_observation"]["complete"])
        self.assertEqual(agg.stop_reason, "api_error")
        self.assertIn("upstream_error", msg["metadata"])

    def test_user_mentions_summary_is_not_a_compaction_request(self):
        from analysis.context import request_context
        info = request_context({"messages": [{"role": "user", "content":
            "If asked to summarize the conversation, preserve this task."}]}, protocol="anthropic")
        self.assertFalse(info["summary_prompt_detected"])

    def test_unfinished_stream_keeps_partial_text_and_unknown_usage(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = WireObservation(OpenAIResponsesStreamAggregator())
        agg.on_chunk({"type": "response.reasoning_text.delta", "delta": "partial"})
        msg = agg.message()
        self.assertEqual(msg["content"][0]["reasoning"], "partial")
        self.assertFalse(msg["metadata"]["wire_observation"]["complete"])
        self.assertIsNone(msg["metadata"]["wire_observation"]["reported_output_tokens"])

    def test_summary_and_hidden_tokens_are_separate(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = WireObservation(OpenAIResponsesStreamAggregator(), clock=lambda: 10)
        agg.on_chunk({"type": "response.reasoning_summary_text.delta", "delta": "摘要"})
        agg.on_chunk({"type": "response.completed", "response": {"usage": {
            "output_tokens": 100, "output_tokens_details": {"reasoning_tokens": 90}}}})
        from analysis.observations import analyze_message
        info = analyze_message(agg.message())
        self.assertEqual(info["wire_channels"], ["reasoning_summary_text"])
        self.assertEqual(info["visible_chars"], 2)
        self.assertEqual(info["visible_utf8_bytes"], 6)
        self.assertEqual(info["reported_reasoning_tokens"], 90)

    def test_missing_token_count_is_null_and_zero_is_zero(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        agg = WireObservation(OpenAIResponsesStreamAggregator())
        self.assertIsNone(agg.message()["metadata"]["wire_observation"]["reported_reasoning_tokens"])
        agg.on_chunk({"type": "response.completed", "response": {"usage": {
            "output_tokens_details": {"reasoning_tokens": 0}}}})
        self.assertEqual(agg.message()["metadata"]["wire_observation"]["reported_reasoning_tokens"], 0)

    def test_observed_span_is_not_server_compute_time(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import OpenAIResponsesStreamAggregator
        tick = [10.0]
        agg = WireObservation(OpenAIResponsesStreamAggregator(), clock=lambda: tick[0])
        tick[0] = 10.1
        agg.on_chunk({"type": "response.reasoning_text.delta", "delta": "first"})
        tick[0] = 10.4
        agg.on_chunk({"type": "response.reasoning_text.delta", "delta": "last"})
        tick[0] = 10.5
        agg.on_chunk({"type": "response.output_text.delta", "delta": "ok"})
        from analysis.observations import analyze_message
        metrics = analyze_message(agg.message())
        self.assertEqual(metrics["reasoning_observed_span_ms"], 300)
        self.assertEqual(metrics["timing"]["time_to_first_output_ms"], 500)
        self.assertIsNone(metrics["server_reasoning_ms"])

    def test_redacted_bytes_not_counted_as_visible_reasoning(self):
        from cgbench.wire_observation import WireObservation
        from cgbench.recorder import AnthropicStreamAggregator
        agg = WireObservation(AnthropicStreamAggregator())
        agg.on_nonstream({"content": [{"type": "redacted_thinking", "data": "opaque"}],
                          "usage": {"output_tokens": 11}})
        from analysis.observations import analyze_message
        info = analyze_message(agg.message())
        self.assertEqual(info["visible_chars"], 0)
        self.assertIn("redacted_thinking", info["opaque_payloads"])


class TestCompactionProxy(unittest.TestCase):
    def test_stream_api_error_is_saved_even_with_http_200(self):
        async def run():
            import aiohttp
            from tests.test_proxy_integration import _FakeBackend, _setup_proxy
            with tempfile.TemporaryDirectory() as tmp:
                backend = _FakeBackend(anthropic_payloads=[{"type": "error", "error": {
                    "type": "invalid_request_error", "message": "bad effort"}, "status_code": 400}])
                proxy, trial, rec = await _setup_proxy(backend, log_dir=Path(tmp))
                try:
                    async with aiohttp.ClientSession() as client:
                        async with client.post(f"http://127.0.0.1:{proxy._port}/anthropic/v1/messages",
                            headers={"x-api-key": "trial-"+trial}, json={"model": "deepseek-flash",
                            "max_tokens": 128000, "messages": [{"role": "user", "content": "hello"}],
                            "stream": True}) as reply:
                            self.assertEqual(reply.status, 200)
                            await reply.read()
                    event = rec.trace()["events"][-1]
                    self.assertEqual(event["stop_reason"], "api_error")
                    self.assertFalse(event["wire_observation"]["complete"])
                    errors = (Path(tmp)/(trial+".errors.jsonl")).read_text(encoding="utf-8")
                    self.assertIn('"mode": "stream_api_error"', errors)
                finally:
                    await proxy.close()
                    await backend.close()
        asyncio.run(run())

    def test_compact_passthrough_and_accounting(self):
        async def run():
            from aiohttp import web, ClientSession
            from cgbench.bridge_proxy import BridgeProxy
            from cgbench.recorder import TrialRecorder
            seen = []
            response = {"id": "cmp_test", "object": "response.compaction",
                        "output": [{"type": "compaction", "encrypted_content": "opaque"}],
                        "usage": {"input_tokens": 1000, "output_tokens": 10}}

            async def compact(request):
                seen.append(await request.json())
                return web.json_response(response)

            app = web.Application()
            app.router.add_post("/responses/compact", compact)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            proxy = BridgeProxy(backend_url=f"http://127.0.0.1:{port}",
                                api_key="test", model_name="gpt-5.6-luna")
            rec = TrialRecorder(framework="codex", trial_id="audit")
            proxy.new_trial("audit", max_output_tokens=100, recorder=rec)
            await proxy.start()
            try:
                body = {"model": "gpt-5.6-luna", "input": [{"role": "user", "content": "hello"}]}
                async with ClientSession() as client:
                    async with client.post(f"http://127.0.0.1:{proxy._port}/openai/v1/responses/compact",
                                           json=body, headers={"Authorization": "Bearer trial-audit"}) as reply:
                        self.assertEqual(reply.status, 200)
                        self.assertEqual(await reply.json(), response)
                self.assertEqual(seen, [body])  # no generation-only parameter injection
                self.assertEqual(rec.trace()["total_usage"]["output_tokens"], 10)
                self.assertEqual(rec.trace()["events"][0]["request_kind"], "compaction")
                self.assertEqual(rec.messages()[-1]["metadata"]["compaction_items"], response["output"])
            finally:
                await proxy.close()
                await runner.cleanup()
        asyncio.run(run())




if __name__ == "__main__":
    unittest.main()
