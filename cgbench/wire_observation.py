"""Record provider fields and stream arrival times; interpret them after the run."""
import time


class WireObservation:
    """Wrap a protocol aggregator without classifying reasoning or compaction."""

    def __init__(self, aggregator, *, clock=None):
        self._aggregator = aggregator
        self._clock = clock or time.monotonic
        self._start = self._clock()
        self._first_event = None
        self._first_reasoning = None
        self._last_reasoning = None
        self._first_output = None
        self._reported_tokens = None
        self._block_tokens = {}
        self._reported_output_tokens = None
        self._final_output_usage_seen = False
        self._model_echo = None
        self._response_config = {}
        self._streamed = False
        self._terminal_seen = False
        self.upstream_error = None
        self.upstream_error_status = None
        self.upstream_error_context = None
        self.complete = True

    def __getattr__(self, name):
        return getattr(self._aggregator, name)

    def _usage(self, usage):
        if not isinstance(usage, dict):
            return
        output = usage.get("output_tokens", usage.get("completion_tokens"))
        if isinstance(output, int) and output >= 0:
            self._reported_output_tokens = output
        for source in (usage, usage.get("output_tokens_details") or {},
                       usage.get("completion_tokens_details") or {}):
            for key in ("reasoning_tokens", "thinking_tokens"):
                value = source.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    self._reported_tokens = value
                    return

    def _observe(self, event):
        now = self._clock()
        if self._first_event is None:
            self._first_event = now
        response = event.get("response") or event.get("message") or {}
        if not isinstance(response, dict):
            response = {}
        error = event.get("error") or response.get("error")
        if event.get("type") == "error" and not isinstance(error, dict):
            # Responses also sends flat error events with code/message/param.
            error = {key: event[key] for key in ("type", "code", "message", "param") if key in event}
        if isinstance(error, dict):
            self.upstream_error = error
            self.upstream_error_status = (event.get("status_code") or response.get("status_code")
                                          or error.get("status_code"))
        elif event.get("type") == "response.failed" or response.get("status") == "failed":
            self.upstream_error = {"type": "response_failed"}
        if self.upstream_error and self.upstream_error_context is None:
            self.upstream_error_context = {'event_type': event.get('type'),
                'response_status': response.get('status'), 'observed_at': time.time(),
                'elapsed_ms': round((now-self._start)*1000,3)}
        for key in ("reasoning", "thinking", "output_config", "max_output_tokens", "max_tokens"):
            if key in response:
                self._response_config[key] = response[key]
        self._usage(event.get("usage"))
        self._usage(response.get("usage"))
        self._model_echo = response.get("model") or event.get("model") or self._model_echo
        kind = event.get("type", "")
        if kind == "message_delta" or kind in ("response.completed", "response.incomplete", "response.failed"):
            usage = (event.get("usage") or response.get("usage") or {})
            value = usage.get("output_tokens", usage.get("completion_tokens"))
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self._final_output_usage_seen = True
        if kind in ("message_stop", "response.completed", "response.incomplete", "response.failed"):
            self._terminal_seen = True
        delta = event.get("delta") or {}
        reasoning = kind.startswith(("response.reasoning_text.", "response.reasoning_summary_text."))
        output = kind in ("response.output_text.delta", "response.function_call_arguments.delta",
                          "response.custom_tool_call_input.delta")
        if kind == "content_block_delta" and isinstance(delta, dict):
            reasoning = delta.get("type") == "thinking_delta"
            output = delta.get("type") in ("text_delta", "input_json_delta")
        if kind == "content_block_start":
            block = event.get("content_block") or {}
            value = block.get("thinking_tokens")
            if isinstance(value, int) and value >= 0:
                self._block_tokens[event.get("index", 0)] = value
        if reasoning:
            if self._first_reasoning is None:
                self._first_reasoning = now
            self._last_reasoning = now
        if output and self._first_output is None:
            self._first_output = now

    def on_event(self, event):
        self._streamed = True
        self._observe(event)
        self._aggregator.on_event(event)

    def start_stream(self):
        # Even a 200/SSE body containing zero events needs a terminal event.
        self._streamed = True

    def on_chunk(self, event):
        self._streamed = True
        self._observe(event)
        self._aggregator.on_chunk(event)

    def on_nonstream(self, body):
        if isinstance(body.get("error"), dict):
            self.upstream_error = body["error"]
            self.upstream_error_status = body.get("status_code") or self.upstream_error.get("status_code")
        elif body.get("status") == "failed":
            self.upstream_error = {"type": "response_failed"}
        if self.upstream_error:
            self.upstream_error_context = {'event_type': 'nonstream_response',
                'response_status': body.get('status'), 'observed_at': time.time()}
        self._usage(body.get("usage"))
        self._final_output_usage_seen = self._reported_output_tokens is not None
        self._model_echo = body.get("model")
        for i, block in enumerate(body.get("content") or []):
            if isinstance(block, dict) and isinstance(block.get("thinking_tokens"), int):
                self._block_tokens[i] = block["thinking_tokens"]
        for key in ("reasoning", "thinking", "output_config", "max_output_tokens", "max_tokens"):
            if key in body:
                self._response_config[key] = body[key]
        self._aggregator.on_nonstream(body)

    def message(self):
        message = self._aggregator.message()
        metadata = dict(message.get("metadata") or {})
        tokens = self._reported_tokens
        token_source = "provider_usage" if tokens is not None else "not_reported"
        if tokens is None and self._block_tokens:
            tokens = sum(self._block_tokens.values())
            token_source = "provider_content_blocks"
        metadata["wire_observation"] = {
            "reported_reasoning_tokens": tokens,
            "reported_output_tokens": self._reported_output_tokens,
            "output_usage_complete": bool(self._final_output_usage_seen and self.complete and
                (not self._streamed or self._terminal_seen)),
            "reasoning_token_source": token_source,
            "terminal_event_received": self._terminal_seen if self._streamed else None,
            "transport_complete": self.complete,
            "complete": bool(self.complete and not self.upstream_error and
                             (not self._streamed or self._terminal_seen)),
        }
        if self._model_echo:
            metadata["model_echo"] = self._model_echo
        if self._response_config:
            metadata["response_config"] = self._response_config
        if self.upstream_error:
            metadata["upstream_error"] = self.upstream_error
            metadata['upstream_error_context'] = self.upstream_error_context
        message["metadata"] = metadata

        def elapsed(value):
            return round((value - self._start) * 1000, 3) if value is not None else None

        message["perf_metrics"] = {
            "time_to_first_event_ms": elapsed(self._first_event),
            "time_to_first_reasoning_ms": elapsed(self._first_reasoning),
            "last_reasoning_event_ms": elapsed(self._last_reasoning),
            "time_to_first_output_ms": elapsed(self._first_output),
            "upstream_observed_ms": elapsed(self._clock()),
            "timing_scope": "proxy_observed_stream" if self._streamed else "nonstream_response",
        }
        return message

    @property
    def stop_reason(self):
        return "api_error" if self.upstream_error else getattr(self._aggregator, "stop_reason", None)
