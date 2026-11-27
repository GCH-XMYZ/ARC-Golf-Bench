"""Thin bridge proxy — the host-side interception layer for each trial.

Same-protocol passthrough with interception, not translation:

    CLI (Anthropic / OpenAI protocol)
      → proxy: body guard → wire tool stripping → single-flight →
               output-token cap gate → parameter policy
      → httpx streaming forward to --api-url backend (same protocol)
      → response stream: SSE passthrough + aggregator (recording) +
                         token accounting (cap) + progress sampling +
                         connection retry
      → back to CLI

The proxy owns the evaluation-integrity layer: single-flight
serialization, robust body parsing, protocol aux routes, parameter
policy, upstream failure logging, stream-idle hygiene, and
connection-level retry for transient APIConnectionError (one transient
connection blip must not cost the trial a whole-request CLI retry).
"""

import asyncio
import json
import ssl
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from aiohttp import web
from aiohttp.client_exceptions import ClientConnectionResetError as _ClientReset

from .bridge_guard import (_MAX_BODY_BYTES, _bad_body_response,
                           _trial_id_from_auth)
from .budget import CAP_MESSAGE, BudgetGate
from .config import DEFAULT_MAX_TOKENS, is_anthropic_backend_url
from .logging_utils import log
from .param_policy import apply_param_policy
from .recorder import (AnthropicStreamAggregator,
                       OpenAIResponsesStreamAggregator,
                       TrialRecorder, make_text_block)
from .trial_log import record_upstream_error
from .evidence import EventSink, body_excerpt, clean, exception_record, public_url
from .retry_policy import (BackendHealth, RetryPolicy, RETRY_HTTP, FATAL_ACCOUNT_CODES,
                           PERMANENT_ERROR_CODES, provider_error_codes, retry_after,
                           retryable_body_error)
from .termination import Termination
from .wire import (ensure_max_output_tokens,
                   strip_spawn_tools, stripped_tool_names)

# ── SSL: trust the OS store in addition to certifi ───────────────────────
# (The host's TLS-interception workaround: a TLS-inspecting antivirus
# presents its own CA, which breaks httpx/certifi verification.)


def _augment_ssl_with_system_store() -> None:
    """Patch ``ssl.create_default_context`` to also load the OS trust
    store (idempotent).

    Why the patch is needed: httpx builds its context as
    ``ssl.create_default_context(cafile=certifi.where())`` (httpx 0.28,
    ``_config.create_ssl_context``) — passing ``cafile`` makes CPython
    load ONLY that bundle and SKIP ``load_default_certs()``, so certifi
    alone must cover every issuer in the chain.  Behind TLS interception
    (AVG Web Shield) the chain is signed by the AV product's root, which
    lives in the OS store and never in certifi — the handshake then dies
    with "unable to get local issuer certificate" (reproduced
    against the DeepSeek backend: certifi-only FAIL, certifi + OS store
    OK, three consecutive probes in one process).

    Fix: the win32 branch used to call
    ``ctx.load_windows_certs()`` — a method that does not exist on
    ``ssl.SSLContext``.  The AttributeError was swallowed by the
    ``except`` below, so the patch was a silent no-op on the one
    platform it was written for.  ``load_default_certs()`` is the
    platform-correct call for the OS store on Windows too (it reads the
    Windows cert store).
    """
    import ssl as _ssl

    if getattr(_ssl.create_default_context, "_cg_system_store", False):
        return
    _orig = _ssl.create_default_context

    def _patched(*args, **kwargs):
        ctx = _orig(*args, **kwargs)
        try:
            ctx.load_default_certs()
        except Exception:
            pass
        return ctx

    _patched._cg_system_store = True
    _ssl.create_default_context = _patched


#: Install the patch at IMPORT time — not only in ``BridgeProxy.start()``.
#: httpx builds a client's SSL context EAGERLY, in
#: ``AsyncHTTPTransport.__init__`` → ``_config.create_ssl_context``, and
#: ``BridgeProxy.__init__`` creates the shared client BEFORE ``start()``
#: runs — so a patch applied in ``start()`` arrives one client too late
#: and the certifi-only context survives (observed as a second,
#: ordering-only failure after the ``load_windows_certs`` fix
#: above).  ``main.py`` imports runner → bridge_proxy at startup, so
#: anything built later in the process — the bridge's own client and
#: ``probe.probe_responses_support``'s client included — inherits the
#: patched context.  The patch is idempotent.
_augment_ssl_with_system_store()


# ── Protocol-shaped error helpers ────────────────────────────────────────


def _busy_body(message: str, *, anthropic: bool) -> Dict[str, Any]:
    """Shape of the 429 single-flight rejection (rejects a concurrent request)."""
    if anthropic:
        return {"type": "error",
                "error": {"type": "rate_limit_error", "message": message}}
    return {"error": {"type": "rate_limit_error", "message": message}}


def _upstream_failure_body(message: str, *, anthropic: bool) -> Dict[str, Any]:
    """Shape of the 502 after retries are exhausted."""
    if anthropic:
        return {"type": "error",
                "error": {"type": "api_error", "message": message}}
    return {"error": {"type": "api_error", "message": message}}


# ── Per-trial state ──────────────────────────────────────────────────────


class _TrialState:
    __slots__ = ("gate", "recorder", "in_flight", "idle_event",
                 "flight_lock", "stopping", "stop_recorded", "last_eof_warn", "log_dir", "control", "sink", "recovery_failures", "recovery_wait", "native_stream_recovery", "pending_stream_failure")

    def __init__(self, gate: BudgetGate, recorder: TrialRecorder,
                 log_dir=None, control=None, sink=None, allow_native_stream_recovery=False) -> None:
        self.gate = gate
        self.recorder = recorder
        self.in_flight = 0
        self.flight_lock = asyncio.Lock()
        self.stopping = False
        self.stop_recorded = False
        #: Drain notification only; FIFO admission uses flight_lock.
        self.idle_event = asyncio.Event()
        self.idle_event.set()
        #: Timestamp of the last rate-limited "client closed before
        #: write_eof" WARN for an INCOMPLETE relay (monotonic; 0 = never —
        #: see _forward; the routine completed-relay case is DEBUG).
        self.last_eof_warn = 0.0
        #: Per-trial bridge-log directory (travels with the call, never
        #: module-global; see trial_log module docstring).
        self.log_dir = log_dir
        self.control = control or Termination()
        self.sink = sink or EventSink(None)
        self.recovery_failures = 0
        self.recovery_wait = 0.
        self.native_stream_recovery = {'enabled':bool(allow_native_stream_recovery),
            'interruptions':0,'recoveries':0,'outcome':'not_needed'}
        self.pending_stream_failure = None


# ── SSE line feeding ─────────────────────────────────────────────────────

def _feed_sse_line(line: bytes, aggregator: Any, *, protocol: str) -> None:
    """Feed one decoded ``data: {...}`` line to the aggregator (best-effort)."""
    try:
        text = line.decode("utf-8", errors="replace").strip()
    except Exception:
        return
    if not text.startswith("data:"):
        return
    payload = text[len("data:"):].strip()
    if not payload or payload == "[DONE]":
        return
    try:
        event = json.loads(payload)
    except Exception:
        return
    if protocol == "anthropic" and isinstance(event, dict):
        aggregator.on_event(event)
    elif protocol == "openai" and isinstance(event, dict):
        aggregator.on_chunk(event)


def _flush_response_record(aggregator: Any, recorder: TrialRecorder,
                           gate: Optional[BudgetGate], *,
                           protocol: str) -> None:
    """After a stream ends: record the assistant message + account usage."""
    try:
        _in = aggregator.input_tokens
        _out = aggregator.output_tokens
        # tokens ride on the record so trace.json's response event can
        # carry per-step usage.
        if gate is not None:
            gate.add_usage(_in, _out)
        recorder.add_usage(_in, _out)
        msg = aggregator.message()
        recorder.record_response(msg, input_tokens=_in, output_tokens=_out,
                                 stop_reason=getattr(aggregator,
                                                     "stop_reason", None))
    except Exception as exc:
        recorder.recording_failed()
        log("warn", f"response recording failed: {exc!r}")


# ── Client-disconnect-aware stream relay ──────────────────────────────────

#: Idle timeout for the post-disconnect DRAIN mode (see _relay_stream).
#: After a client (codex) closes the connection mid-stream, the relay
#: keeps reading the upstream tail — the usage trailer arrives at stream
#: END, so aborting the drain would silently lose that response's
#: output-token accounting (cap gate + progress-curve x-axis).  A
#: backend that goes silent after the client left is done sending: 600s
#: with no chunk ends the drain (incomplete, like the old abort).
#: 60→600s: the silent period of deep thinking (>300s without a byte —
#: same origin as the httpx read-timeout note) can occur in the drain
#: phase too; under server load / rate limiting a tail gap >60s would
#: drop that response's usage trailer → output tokens undercounted → the
#: cap turns slack and the curve's x-axis compresses (combination curves
#: look "more efficient", polluting cross-combination comparisons).
#: 600s covers observed-level silence; the worst case is a truly dead
#: backend holding the single-flight queue a few minutes longer (the
#: codex client tolerates minute-level silence itself, no timeout risk).
_DRAIN_IDLE_TIMEOUT = 600.0


async def _watch_disconnect(request: Any, evt: asyncio.Event) -> None:
    """Poll the request's transport; set ``evt`` when the client's
    connection is closing/closed.

    Agents like codex consume response content early and close the
    connection (observed: codex + deepseek).  aiohttp's
    ``web.Request`` exposes the underlying asyncio transport via the
    ``transport`` property (3.13); ``is_closing()`` is the reliable
    "client is gone" signal — the payload-based ``is_disconnected()``
    does not exist on this aiohttp version.
    """
    while True:
        _t = getattr(request, "transport", None)
        if _t is None or _t.is_closing():
            evt.set()
            return
        await asyncio.sleep(0.2)


async def _relay_stream(request: Any, upstream: Any, aggregator: Any, *,
                        response: Any, protocol: str,
                        trial_id: str, initially_disconnected: bool = False) -> tuple:
    """Relay upstream SSE chunks to the client; after a client
    disconnect, DRAIN the remainder (read + feed the aggregator, never
    write to the dead client) so usage accounting stays complete.
    Returns ``(completed, buf)``.

    Why the disconnect watch: holding the single-flight while draining
    a long upstream tail after the client is gone 429s the client's
    NEXT request until its retry limit → the whole run crashes (codex +
    deepseek-v4-flash: thinking tails run 30s+; codex acts on response
    content immediately and moves on).  The upstream read
    is raced against the disconnect event as a TASK — never
    ``asyncio.wait_for``-cancelled mid-read, which can drop a chunk
    that arrived at the timeout boundary and corrupt the SSE stream.

    Drain instead of abort: codex's early-close turns used to lose
    their usage trailer entirely (``completed=False`` → the
    gate, the recorder and the progress sampler were all skipped) —
    undercounting the output-token cap and the progress-curve x-axis
    on the primary path.  A disconnect now switches the relay to DRAIN
    mode: read-only feeding until the stream ends naturally
    (``completed=True`` → usage is counted) or the idle timeout
    (``_DRAIN_IDLE_TIMEOUT``) fires (incomplete, like the old abort).
    The single-flight stays held until the drain ends — the next
    request waits in the queue, which is the serialization semantics
    unchanged.  A write to the dead transport surfaces as
    ClientConnectionResetError and propagates to the caller's handler.
    """
    _disconn = asyncio.Event()
    _watch = asyncio.create_task(_watch_disconnect(request, _disconn))
    # ONE waiter task per relay, reused across loop iterations
    # (asyncio.wait may wait on the same pending task repeatedly).  A
    # per-iteration Event.wait() task would stay pending forever when
    # the client never disconnects → abandoned at GC → asyncio spams
    # "Task was destroyed but it is pending!" (observed in real runs).
    _disconn_task = asyncio.create_task(_disconn.wait())
    buf = b""
    completed = False
    draining = initially_disconnected
    _first_chunk = True
    _next = None
    try:
        _it = upstream.aiter_bytes()
        while True:
            if draining:
                # DRAIN mode: read-only — feed the aggregator, never
                # write to the dead client.  Bounded by the idle
                # timeout: a backend that goes silent after the client
                # left is done sending.
                try:
                    chunk = await asyncio.wait_for(
                        _next if _next is not None else _it.__anext__(),
                        timeout=_DRAIN_IDLE_TIMEOUT)
                    _next = None
                except StopAsyncIteration:
                    completed = True
                    break
                except asyncio.TimeoutError:
                    log("warn", f"bridge: drain idle timeout after "
                                f"client disconnect — dropping remainder "
                                f"(trial={trial_id})")
                    break
                if _first_chunk:
                    _first_chunk = False
                    log("debug", f"bridge: first upstream chunk "
                                 f"{len(chunk)}B: {chunk[:120]!r} "
                                 f"(trial={trial_id})")
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    _feed_sse_line(line, aggregator, protocol=protocol)
                continue

            _next = asyncio.ensure_future(_it.__anext__())
            await asyncio.wait(
                [_next, _disconn_task],
                return_when=asyncio.FIRST_COMPLETED)
            if _disconn.is_set():
                # Client is gone — switch to DRAIN mode instead of
                # aborting: the usage trailer (stream end) must not be
                # lost from the gate / sampler accounting.  ROUTINE for
                # codex — debug level, not WARN.
                draining = True
                log("debug", f"bridge: client disconnected mid-stream — "
                             f"draining remainder for usage accounting "
                             f"(trial={trial_id})")
                # Digest a chunk that raced in with the disconnect, or
                # keep its pending read for the drain. Cancelling __anext__
                # can close the iterator and lose the usage trailer.
                if _next.done():
                    try:
                        chunk = _next.result()
                    except StopAsyncIteration:
                        completed = True
                        break
                    _next = None
                    if _first_chunk:
                        _first_chunk = False
                        log("debug", f"bridge: first upstream chunk "
                                     f"{len(chunk)}B: {chunk[:120]!r} "
                                     f"(trial={trial_id})")
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        _feed_sse_line(line, aggregator, protocol=protocol)
                else:
                    # Keep ownership of the pending read. Cancelling __anext__
                    # here can close httpx's generator and lose the usage tail.
                    # The drain branch awaits this same task before reading again.
                    pass
                continue
            try:
                chunk = _next.result()
            except StopAsyncIteration:
                completed = True
                break
            _next = None
            if _first_chunk:
                _first_chunk = False
                log("debug", f"bridge: first upstream chunk "
                             f"{len(chunk)}B: {chunk[:120]!r} "
                             f"(trial={trial_id})")
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                _feed_sse_line(line, aggregator, protocol=protocol)
            try:
                await response.write(chunk)
            except (_ClientReset, ConnectionResetError) as exc:
                # The dead client's transport rejects the write — the
                # disconnect poll (0.2s) is slower than aiohttp's error
                # path, so a write failure is the EARLIER signal.  Same
                # drain switch as the poll path: keep reading the tail
                # so the usage trailer is not lost.
                draining = True
                log("debug", f"bridge: client closed stream early — "
                             f"draining remainder for usage accounting "
                             f"({exc!r}, trial={trial_id})")
    finally:
        # Cancel and AWAIT every task we spawned — a cancelled-but-
        # unawaited task can still be GC'd while pending and trigger
        # the "Task was destroyed" warning (the handler may also be
        # cancelled externally mid-relay, leaving _next pending).
        _watch.cancel()
        _disconn_task.cancel()
        if _next is not None and not _next.done():
            _next.cancel()
        await asyncio.gather(_watch, _disconn_task,
                             return_exceptions=True)
        if _next is not None:
            await asyncio.gather(_next, return_exceptions=True)
    return completed, buf


# ── The proxy ────────────────────────────────────────────────────────────

class BridgeProxy:
    """Thin same-protocol proxy with interception, recording and
    output-token capping.

    One instance serves all concurrent trials (distinguished by the
    ``trial-<hex>`` auth token the runner injects); each trial carries
    its own cap gate + recorder.
    """

    #: Additional attempts are bounded by RetryPolicy and the per-trial
    #: unresolved incident counter. Post-send ambiguity is never replayed.
    _CONN_RETRIES = 3

    def __init__(self, *, backend_url: str, api_key: str, model_name: str,
                 max_output_tokens: int = 0, sample_cb=None,
                 sample_capture_cb=None, retry_policy=None, backend_health=None) -> None:
        self._backend_url = (backend_url or "").rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._retry_policy = retry_policy or RetryPolicy()
        self._health = backend_health or BackendHealth()
        self._active_wires = {}
        self._secrets = (api_key, backend_url if public_url(backend_url) != backend_url else '')
        #: Async ``cb(completion_tokens)`` invoked after every response
        #: stream completes — the progress-curve sampler
        #: (progress.ProgressSampler) records the current best solution
        #: at each interval boundary.
        self._sample_cb = sample_cb
        self._sample_capture_cb = sample_capture_cb
        self._request_tasks = set()
        self._sample_tasks = set()
        # Single source (config.is_anthropic_backend_url): the same
        # classifier drives the CLI pairing guard and the probe gating —
        # a duplicated ad-hoc check here could drift (case / query
        # handling) and silently change the request headers below.
        self._is_anthropic_backend = is_anthropic_backend_url(
            self._backend_url)
        self._trials: Dict[str, _TrialState] = {}
        self._port = 0
        self._site = None
        self._server_runner = None
        #: close() idempotence: the runner closes
        #: the proxy early on an agent timeout (to block the orphaned
        #: CLI's post-timeout accounting) and the finally block closes
        #: it again — the second close must be a no-op.
        self._closed = False
        self._app = web.Application(client_max_size=_MAX_BODY_BYTES)
        #: ONE shared httpx client for all forwarding: a per-request
        #: AsyncClient re-did the DNS+TLS handshake on every
        #: call of a long conversation — real overhead that scales with
        #: parallelism.  httpx's AsyncClient is safe for concurrent
        #: streams on one event loop (pooled connections, per-request
        #: headers are passed explicitly).
        import httpx as _httpx
        self._client = _httpx.AsyncClient(
            timeout=_httpx.Timeout(7200.0, connect=15.0), trust_env=True)
        self._register_routes()

    # ── Lifecycle ───────────────────────────────────────────────────
    async def start(self) -> int:
        """Start the aiohttp server on an ephemeral port; returns the port.

        Listens on BOTH stacks with the SAME port: inside the container
        ``host.docker.internal`` may resolve to IPv6 first (Docker
        Desktop), and an IPv4-only listener would refuse that connection
        — the agent CLI then fails before ever reaching the proxy.
        """
        _augment_ssl_with_system_store()
        runner = web.AppRunner(self._app)
        self._server_runner = runner
        await runner.setup()
        site4 = web.TCPSite(runner, "0.0.0.0", 0)
        await site4.start()
        self._site = site4
        # Extract the bound port from the IPv4 socket.
        for sock in site4._server.sockets:  # type: ignore[attr-defined]
            self._port = sock.getsockname()[1]
            break
        # Same port on IPv6 (best-effort — some hosts lack IPv6).
        try:
            site6 = web.TCPSite(runner, "::", self._port)
            await site6.start()
            self._site6 = site6
        except OSError:
            self._site6 = None
        log("info", f"bridge proxy listening on 0.0.0.0[+::]:{self._port} "
                    f"(backend={public_url(self._backend_url)}, "
                    f"model={self._model_name})")
        return self._port

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for trial_id, state in self._trials.items():
            self.stop_trial(trial_id)
            state.sink.emit('proxy_close_started', termination=state.control.get())
        if getattr(self, "_site6", None) is not None:
            await self._site6.stop()
        if self._site is not None:
            await self._site.stop()
        tasks = [task for task in self._request_tasks | self._sample_tasks
                 if task is not asyncio.current_task() and not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Cancel relays first. Closing their transport while they are reading
        # can manufacture ReadError/stream failures during intentional cleanup.
        try:
            await self._client.aclose()
        except Exception:
            pass
        # Stopping listening sites alone leaves accepted keepalive transports
        # alive. Release them too before the per-task event loop goes away.
        if self._server_runner is not None:
            await self._server_runner.cleanup()

    def stop_trial(self, trial_id: str) -> None:
        """Reject new/waiting calls without aborting an admitted usage drain."""
        state = self._trials.get(trial_id)
        if state is not None:
            state.stopping = True
            if not state.stop_recorded:
                state.stop_recorded = True
                state.sink.emit('trial_stop_requested', termination=state.control.get())

    async def drain_trial(self, trial_id: str) -> None:
        """Wait for admitted traffic under the existing stream/drain idle limits."""
        state = self._trials.get(trial_id)
        if state is not None:
            await state.idle_event.wait()

    # ── Runner-facing API ───────────────────────────────────────────
    def new_trial(self, trial_id: str, *, max_output_tokens: int,
                  recorder: TrialRecorder, log_dir=None, control=None,
                  allow_native_stream_recovery=False) -> None:
        # max_output_tokens <= 0 → no cap: no gate (handlers already
        # tolerate a None gate).
        gate = None
        if max_output_tokens > 0:
            gate = BudgetGate(max_output_tokens)
        sink = EventSink(log_dir / f'{trial_id}.failures.jsonl' if log_dir is not None else None,
                         identity={'trial_id': trial_id}, secrets=self._secrets)
        self._trials[trial_id] = _TrialState(gate, recorder, log_dir=log_dir, control=control, sink=sink,
            allow_native_stream_recovery=allow_native_stream_recovery)

    def stream_recovery_status(self, trial_id):
        state = self._trials.get(trial_id)
        return ({**state.native_stream_recovery,'pending':state.pending_stream_failure is not None}
                if state is not None else {})

    def finish_stream_recovery(self, trial_id, *, agent_exit_code):
        """Called only after CLI exit, without overriding a deadline/cap/cancel."""
        state = self._trials.get(trial_id)
        if state is None or state.pending_stream_failure is None:
            return
        terminal = state.control.get()
        outcome = ('stopped_by_'+terminal['reason'] if terminal else 'cli_exited_without_recovery')
        state.native_stream_recovery['outcome'] = outcome
        state.sink.emit('native_stream_recovery_finished',outcome=outcome,
                        agent_exit_code=agent_exit_code)
        if terminal is None:
            failure = state.pending_stream_failure
            self._fatal(trial_id, failure['reason'], agent_exit_code=agent_exit_code,
                        **{key: value for key, value in failure.items() if key != 'reason'})

    def _defer_stream_failure(self, trial_id, reason='upstream_stream_incomplete', **details):
        state = self._trials.get(trial_id)
        if (state is None or not state.native_stream_recovery['enabled']
                or state.stopping or state.control.get() is not None):
            return False
        active = self._active_wires.get(trial_id)
        clients = {'/responses':'codex_native','/v1/messages':'claude_code_native'}
        if active is None or active[0].get('path') not in clients:
            return False
        # Forward what was observed and let the CLI own any paid retry.
        details = clean(details,self._secrets)
        state.pending_stream_failure = {'reason': reason, **details}
        state.native_stream_recovery['interruptions'] += 1
        state.native_stream_recovery['outcome'] = 'awaiting_native_retry'
        client = clients[active[0]['path']]
        state.native_stream_recovery['client'] = client
        active[0]['client_recovery'] = client
        state.sink.emit('native_stream_recovery_pending',
            request_id=active[0].get('request_id'),
            client=client,interruption=state.native_stream_recovery['interruptions'],
            **state.pending_stream_failure)
        return True

    def _upstream_api_failure(self, trial_id, path, aggregator, upstream, *, streaming):
        error = aggregator.upstream_error
        details = dict(error=error, origin='upstream_response_body', http_status=upstream.status_code,
                       upstream_event=aggregator.upstream_error_context)
        state = self._trials.get(trial_id)
        fallback = (path == '/v1/messages' and state is not None
                    and state.pending_stream_failure is not None)
        if ((streaming or fallback) and retryable_body_error(
                path, error, reported_status=aggregator.upstream_error_status,
                retry_hint=upstream.headers.get('x-should-retry'))
                and self._defer_stream_failure(trial_id, 'upstream_api_error', **details)):
            delay = retry_after(upstream.headers.get('retry-after'))
            if delay:
                self._health.defer(delay)
            return True
        self._fatal(trial_id, 'upstream_api_error', **details)
        return False

    def _stream_recovered(self, trial_id):
        state = self._trials.get(trial_id)
        if state is not None and state.pending_stream_failure is not None:
            if self._closed or state.control.get() is not None:
                return
            state.pending_stream_failure = None
            state.native_stream_recovery['recoveries'] += 1
            state.native_stream_recovery['outcome'] = 'recovered'
            state.sink.emit('native_stream_recovery_succeeded',
                            interruption=state.native_stream_recovery['interruptions'])

    def endpoint_url(self) -> str:
        """Bare host-side base URL for the agent CLI env (the runners
        append the protocol suffix: ``/anthropic`` or ``/openai/v1``).
        Container reaches the host via ``host.docker.internal``."""
        return f"http://host.docker.internal:{self._port}"

    # ── Routing ─────────────────────────────────────────────────────
    def _register_routes(self) -> None:
        self._app.router.add_post(
            "/anthropic/v1/messages", self._handle_anthropic_messages)
        self._app.router.add_post(
            "/anthropic/v1/messages/count_tokens",
            self._handle_count_tokens)
        self._app.router.add_post(
            "/openai/v1/chat/completions", self._handle_openai_chat)
        self._app.router.add_post(
            "/openai/v1/responses", self._handle_openai_responses)
        self._app.router.add_post(
            "/openai/v1/responses/compact", self._handle_responses_compact)
        # claude-code probes {base}/v1/models with base=<bridge>/anthropic
        # → /anthropic/v1/models; OpenAI-style clients use /v1/models.
        self._app.router.add_get("/v1/models", self._handle_models)
        self._app.router.add_get("/anthropic/v1/models", self._handle_models)

    def _trial(self, request) -> tuple:
        """``(trial_id, state_or_None)`` — unknown trials are tolerated
        (forwarded unguarded) with a warning, so a misconfigured agent
        cannot take the whole run down."""
        trial_id = _trial_id_from_auth(request)
        state = self._trials.get(trial_id)
        if state is None and trial_id != "?":
            log("warn", f"bridge: request for unregistered trial '{trial_id}'")
        return trial_id, state

    # ── Interception chain ──────────────────────────────────────────
    async def _read_body(self, request, trial_id: str,
                         log_dir=None) -> Optional[dict]:
        try:
            return await request.json()
        except Exception as exc:
            await _bad_body_response(request, exc, trial_id=trial_id,
                                     log_dir=log_dir)
            return None

    async def _acquire_flight(self, state: Optional[_TrialState], request=None) -> bool:
        """Single-flight (serializer): one in-flight request per trial —
        FIFO by parsed-body arrival at this lock, independently per trial.

        Overlapping requests now QUEUE instead of being rejected with a
        429: codex fires its next request while the previous response's
        deepseek thinking tail is still draining (measured: the tool_use
        arrives in ~2s, the stream runs tens of seconds longer) — a burst
        of 429s exhausts codex's retry limit and crashes the whole run
        (measured: one batch lost all three tasks).  Serializing
        preserves exactly the evaluation defense of "at most one model
        call at a time"; an out-of-band overlapping request (e.g. a
        second CLI launched from Bash) queues — tool stripping remains
        the primary defense.  A client disconnect while waiting cancels
        the handler, so the slot never leaks.
        """
        if state is None:
            return False
        if request is None:
            await state.flight_lock.acquire()
        else:
            def disconnected():
                transport = request.transport
                return transport is None or transport.is_closing()
            if disconnected():
                return False
            acquired = asyncio.create_task(state.flight_lock.acquire())
            gone = asyncio.Event()
            monitor = asyncio.create_task(_watch_disconnect(request, gone))
            waiter = asyncio.create_task(gone.wait())
            taken = False
            try:
                await asyncio.wait((acquired, waiter), return_when=asyncio.FIRST_COMPLETED)
                if acquired.done() and not acquired.cancelled():
                    taken = acquired.result()
                if not taken or disconnected():
                    acquired.cancel()
                    await asyncio.gather(acquired, return_exceptions=True)
                    if not taken and not acquired.cancelled():
                        taken = acquired.result()
                    if taken:
                        state.flight_lock.release()
                    acquired = None
                    taken = False
                monitor.cancel()
                waiter.cancel()
                await asyncio.gather(monitor, waiter, return_exceptions=True)
            except BaseException:
                monitor.cancel()
                waiter.cancel()
                if acquired is not None:
                    acquired.cancel()
                await asyncio.gather(monitor, waiter, *([acquired] if acquired is not None else []),
                                     return_exceptions=True)
                if acquired is not None and not acquired.cancelled() and acquired.result():
                    state.flight_lock.release()
                raise
            if not taken:
                return False
        state.in_flight = 1
        state.idle_event.clear()
        return True

    def _release_flight(self, state: Optional[_TrialState]) -> None:
        if state is not None and state.in_flight > 0:
            state.in_flight -= 1
            if state.in_flight == 0:
                state.idle_event.set()
                state.flight_lock.release()

    # ── Forwarding core ─────────────────────────────────────────────
    def _target_url(self, path_suffix: str) -> str:
        return self._backend_url + path_suffix

    def _backend_headers(self, path_suffix: str = "") -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._is_anthropic_backend:
            headers["x-api-key"] = self._api_key
            headers.setdefault("anthropic-version", "2023-06-01")
        return headers

    def _fatal(self, trial_id, reason, **details):
        state = self._trials.get(trial_id)
        if state is not None:
            previous = state.control.get()
            terminal = state.control.set(reason, **clean(details, self._secrets))
            state.stopping = True
            state.sink.emit('trial_terminated' if previous is None else 'additional_failure',
                            reason=reason, locked_reason=terminal['reason'], **details)

    def _body_failure(self, trial_id, reason, exc, *, allow_native_recovery=False,
                      already_deferred=False):
        active = self._active_wires.get(trial_id)
        if active:
            wire, sink = active
            wire.update(clean(exception_record(exc), self._secrets))
            sink.emit('wire_body_error', **wire)
        if already_deferred or (allow_native_recovery and self._defer_stream_failure(
                trial_id, **exception_record(exc))):
            return
        self._fatal(trial_id, reason, **exception_record(exc))

    async def _send_with_recovery(self, trial_id, payload, path_suffix, recorder, request=None):
        import httpx
        state = self._trials.get(trial_id)
        sink = state.sink if state is not None else EventSink(None, secrets=self._secrets)
        owner = uuid.uuid4().hex
        waited = state.recovery_wait if state is not None else 0.
        policy = self._retry_policy
        parent = recorder._current_attempt if recorder is not None else None
        if parent is not None:
            parent['wire_output_resolved'] = True

        async def wait(seconds, kind):
            nonlocal waited
            if waited + seconds > policy.max_wait:
                self._fatal(trial_id, 'upstream_unavailable', message='recovery wait budget exhausted')
                return False
            sink.emit('recovery_wait', request_id=(parent or {}).get('request_id'),
                      kind=kind, scheduled_seconds=seconds, waited_seconds=waited)
            start = time.monotonic()
            try:
                deadline = start + seconds
                while time.monotonic() < deadline:
                    if self._closed or (state is not None and state.stopping):
                        raise asyncio.CancelledError
                    if request is not None and hasattr(request, 'transport') and request.transport is None:
                        raise asyncio.CancelledError
                    await asyncio.sleep(min(.25, max(0., deadline - time.monotonic())))
            finally:
                actual = time.monotonic() - start
                waited += actual
                if state is not None:
                    state.recovery_wait = waited
                sink.emit('recovery_wait_finished', kind=kind, actual_seconds=actual, waited_seconds=waited)
            return True

        last_error = None
        try:
            count = min(self._CONN_RETRIES, len(policy.delays)) + 1
            for index in range(count):
                if state is not None and state.recovery_failures >= count:
                    self._health.failed(owner)
                    self._fatal(trial_id, 'upstream_unavailable', message='retry incident budget exhausted')
                    return None, 'retry incident budget exhausted'
                while True:
                    delay, epoch, fatal = self._health.admission(owner)
                    if fatal:
                        self._fatal(trial_id, 'backend_configuration_error', message=fatal)
                        return None, fatal
                    if not delay:
                        break
                    if not await wait(delay, 'shared_cooldown'):
                        return None, 'recovery wait budget exhausted'
                if self._closed or (state is not None and state.stopping):
                    raise asyncio.CancelledError
                if request is not None and hasattr(request, 'transport') and request.transport is None:
                    raise asyncio.CancelledError
                if index and state is not None and state.gate is not None and state.gate.at_cap:
                    state.control.set('output_cap', evidence='reported_failed_attempt_usage')
                    state.stopping = True
                    return None, 'output budget reached during recovery'
                wire = {'attempt_id': uuid.uuid4().hex, 'request_id': (parent or {}).get('request_id'),
                        'attempt_number': index + 1, 'started_at': time.time(),
                        'path': path_suffix, 'phase': 'sending', 'transport_complete': False}
                if recorder is not None:
                    recorder._wire_attempts.append(wire)
                sink.emit('wire_attempt_started', **wire)
                upstream = None
                retryable = False
                retry_delay = 0.
                try:
                    req = self._client.build_request('POST', self._target_url(path_suffix),
                        headers=self._backend_headers(path_suffix), content=payload)
                    upstream = await self._client.send(req, stream=True)
                    wire.update(status=upstream.status_code, headers_received_at=time.time(),
                        response_headers={k: upstream.headers[k] for k in
                          ('retry-after', 'x-should-retry', 'x-request-id', 'request-id',
                           'x-amzn-requestid', 'x-ratelimit-reset') if k in upstream.headers})
                    if upstream.status_code == 200:
                        if state is not None:
                            state.recovery_failures = 0
                            state.recovery_wait = 0.
                        self._health.succeeded(owner, epoch)
                        if parent is not None:
                            parent['wire_output_resolved'] = False
                        wire['phase'] = 'response_body'
                        self._active_wires[trial_id] = (wire, sink)
                        sink.emit('wire_response_headers', **wire)
                        return upstream, None
                    pieces = []
                    received = 0
                    limited = False
                    async for chunk in upstream.aiter_bytes():
                        keep = max(0, 1024*1024-received)
                        pieces.append(chunk[:keep])
                        received += len(chunk)
                        if received >= 1024*1024:
                            limited = True
                            break
                    raw = b''.join(pieces)
                    status = upstream.status_code
                    headers = {k: v for k, v in upstream.headers.items() if k in
                        ('content-type', 'retry-after', 'x-should-retry', 'x-request-id',
                         'request-id', 'x-amzn-requestid', 'x-ratelimit-reset')}
                    original_request = upstream.request
                    await upstream.aclose()
                    upstream = httpx.Response(status, headers=headers, content=raw, request=original_request)
                    wire.update(body_excerpt(raw), phase='http_error',
                                received_body_bytes=received, body_read_limited=limited)
                    known_usage = False
                    codes = set()
                    try:
                        parsed = json.loads(raw)
                        error = parsed.get('error') or {}
                        codes = provider_error_codes(error)
                        usage = parsed.get('usage') or {}
                        output = usage.get('output_tokens', usage.get('completion_tokens'))
                        if type(output) is int and output >= 0:
                            prompt = usage.get('input_tokens', usage.get('prompt_tokens', 0))
                            prompt = prompt if type(prompt) is int and prompt >= 0 else 0
                            if path_suffix == '/v1/messages':
                                prompt += sum(v for k in ('cache_creation_input_tokens', 'cache_read_input_tokens')
                                              if type(v := usage.get(k)) is int and v >= 0)
                            wire.update(reported_usage=usage, reported_output_tokens=output,
                                        reported_input_tokens=prompt)
                            if recorder is not None:
                                recorder.add_usage(prompt, output)
                            if state is not None and state.gate is not None:
                                state.gate.add_usage(prompt, output)
                            known_usage = True
                    except (ValueError, AttributeError):
                        pass
                    if not known_usage and recorder is not None:
                        recorder.unknown_wire_output(wire['attempt_id'])
                    retryable = (upstream.status_code in RETRY_HTTP
                                 and not codes & PERMANENT_ERROR_CODES
                                 and upstream.headers.get('x-should-retry') != 'false')
                    if retryable and state is not None:
                        state.recovery_failures += 1
                    retry_delay = retry_after(upstream.headers.get('Retry-After')) or 0.
                    if retryable and retry_delay:
                        self._health.defer(retry_delay)
                    last_error = f'upstream HTTP {upstream.status_code}'
                    if not retryable or index + 1 == count or (state is not None and state.recovery_failures >= count):
                        fatal_scope = last_error if upstream.status_code in (401, 403) or codes & FATAL_ACCOUNT_CODES else None
                        self._health.failed(owner, fatal=fatal_scope)
                        self._fatal(trial_id, 'upstream_unavailable' if retryable else 'upstream_rejected',
                                    message=last_error, status=upstream.status_code, request_id=wire['request_id'])
                        return upstream, last_error
                except asyncio.CancelledError:
                    wire['phase'] = 'cancelled'
                    if upstream is None and recorder is not None:
                        recorder.unknown_wire_output(wire['attempt_id'])
                    if upstream is not None:
                        await upstream.aclose()
                    raise
                except Exception as exc:
                    retryable = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
                    if retryable and state is not None:
                        state.recovery_failures += 1
                    wire.update(phase='connect_error' if retryable else 'execution_unknown', **exception_record(exc))
                    if not retryable and recorder is not None:
                        recorder.unknown_wire_output(wire['attempt_id'])
                    last_error = f'{type(exc).__name__}: {exc}'
                    if upstream is not None:
                        await upstream.aclose()
                    if not retryable or index + 1 == count or (state is not None and state.recovery_failures >= count):
                        self._health.failed(owner)
                        self._fatal(trial_id, 'upstream_unavailable' if retryable else
                                    'upstream_execution_unknown' if isinstance(exc, httpx.HTTPError) else 'host_exception',
                                    **exception_record(exc))
                        return None, last_error
                finally:
                    sanitized = clean(wire, self._secrets)
                    if 'body_excerpt' in sanitized:
                        sanitized['excerpt_sha256'] = __import__('hashlib').sha256(
                            sanitized['body_excerpt'].encode('utf-8')).hexdigest()
                    wire.clear()
                    wire.update(sanitized)
                    if trial_id not in self._active_wires:
                        wire.update(finished_at=time.time(), waited_seconds=waited)
                        sink.emit('wire_attempt_finished', **wire)
                    if upstream is not None and trial_id not in self._active_wires:
                        await upstream.aclose()
                if retryable and index + 1 < count:
                    # Delay and shared Retry-After overlap; admission then checks
                    # any remaining cooldown, without counting the same time twice.
                    delay_index = min((state.recovery_failures - 1) if state is not None else index, len(policy.delays)-1)
                    delay = max(policy.delay(delay_index), retry_delay)
                    self._health.defer(delay)
                    if not await wait(delay, 'retry_backoff'):
                        self._health.failed(owner)
                        return None, 'recovery wait budget exhausted'
            return None, last_error
        finally:
            self._health.release(owner)

    async def _forward(self, request, **kwargs):
        trial_id = kwargs['trial_id']
        try:
            response, completed = await self._forward_impl(request, **kwargs)
            active = self._active_wires.get(trial_id)
            deferred = active is not None and active[0].get('client_recovery') in ('codex_native','claude_code_native')
            if not completed and not deferred:
                self._fatal(trial_id, 'upstream_response_incomplete', message='upstream response did not complete')
            return response, completed
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fatal(trial_id, 'host_exception', **exception_record(exc))
            raise
        finally:
            active = self._active_wires.pop(trial_id, None)
            if active is not None:
                wire, sink = active
                wire.update(finished_at=time.time(), phase='finished',
                            transport_complete=bool(locals().get('completed', False)))
                sink.emit('wire_attempt_finished', **wire)

    async def _forward_impl(self, request: web.Request, *, trial_id: str,
                       body: Dict[str, Any], path_suffix: str,
                       protocol: str, anthropic: bool,
                       recorder: Optional[TrialRecorder],
                       gate: Optional[BudgetGate],
                       trial_log_dir=None) -> web.Response:
        """Stream the request to the backend with retry, interception of
        the response stream (recording + usage) and SSE passthrough.

        Returns ``(response, completed)`` — ``completed`` is True only
        when the upstream stream ran to its natural end (so the caller
        knows usage was accounted and may run the progress sampler
        AFTER releasing the single-flight).  ``trial_log_dir`` is the
        per-trial bridge-log directory (see trial_log module docstring).
        """
        import httpx

        from .wire_observation import WireObservation
        if protocol == "anthropic":
            base_aggregator = AnthropicStreamAggregator(model=self._model_name)
        elif path_suffix.startswith("/responses"):
            base_aggregator = OpenAIResponsesStreamAggregator()
        else:
            raise ValueError("unsupported upstream protocol")
        aggregator = WireObservation(base_aggregator)

        url = self._target_url(path_suffix)
        payload = json.dumps(body).encode("utf-8")
        log("debug", f"bridge→backend POST {path_suffix} "
                     f"body={len(payload)}B head="
                     f"{payload[:200]!r} (trial={trial_id})")
        # READ timeout must exceed the backend's longest silent thinking
        # gap: deepseek-v4-flash can go >300s without emitting a byte
        # while thinking (it streams only once done), so the old 300s
        # raised ReadTimeout → 502 → claude retried, burning 5min+ and
        # tens of thousands of tokens per round (measured: a single
        # request ran ~28min at most; 2 of 6 tasks burned through the
        # output-token cap on retries).  Mid-stream it never fires as long
        # as chunks keep arriving.
        # 1h→2h: the proxy (1h) used to fire before claude's own 2h
        # stream watchdog — a silent thought >1h made the proxy 502 first
        # and claude retry the whole request, burning tokens; at the
        # watchdog's own level (7200s), either layer can fail first;
        # the CLI may retry the request. Codex also has a 7200s SSE
        # event-idle timeout (runners.py). These are idle limits, not a
        # per-response wall clock; TASK_TIMEOUT caps the whole agent run.
        # The client is SHARED (self._client) — pooled
        # connections, no per-request TLS handshake.
        upstream, last_exc = await self._send_with_recovery(trial_id, payload, path_suffix, recorder, request=request)
        if upstream is None:
            record_upstream_error(
                trial_id, exc=last_exc, status=None,
                message=f"backend request did not complete: "
                        f"{last_exc!r}", mode="request_recovery",
                log_dir=trial_log_dir, secrets=self._secrets)
            return web.json_response(
                _upstream_failure_body(
                    clean(f"backend request failed: {last_exc}", self._secrets),
                    anthropic=anthropic),
                status=502), False

        # Non-stream responses (stream=false — custom agents, e.g. the
        # shipped minimal_agent.py): relay the body verbatim AND record
        # it — a non-streaming 200 reply is an assistant turn with a
        # usage trailer, and skipping it would empty messages.json and
        # disable the cap gate / progress sampler for the whole
        # custom-agent path.
        if upstream.status_code != 200 or (
                "text/event-stream"
                not in upstream.headers.get("Content-Type", "")):
            try:
                try:
                    body_bytes = await upstream.aread()
                except httpx.HTTPError as exc:
                    state = self._trials.get(trial_id)
                    # CC falls back from a broken SSE response to a non-stream
                    # request. Let that same CLI finish its native recovery if
                    # this fallback's response body also breaks; never replay it
                    # here. Initial non-stream faults retain the old policy.
                    fallback = (path_suffix == '/v1/messages' and state is not None
                        and state.pending_stream_failure is not None
                        and isinstance(exc,(httpx.ReadError,httpx.ConnectError,
                                            httpx.RemoteProtocolError,httpx.ReadTimeout)))
                    self._body_failure(trial_id, 'upstream_execution_unknown', exc,
                                       allow_native_recovery=fallback)
                    # Headers can arrive promptly while a non-stream fallback
                    # continues thinking. A body timeout is an upstream failure,
                    # not an unhandled 500 or a known zero-token completion.
                    record_upstream_error(trial_id, exc=exc, status=None,
                        message=f"non-stream response body read failed: {type(exc).__name__}",
                        mode="nonstream_read", log_dir=trial_log_dir, secrets=self._secrets)
                    return web.json_response(_upstream_failure_body(
                        f"upstream response body read failed: {type(exc).__name__}",
                        anthropic=anthropic), status=502), False
                if upstream.status_code != 200:
                    record_upstream_error(
                        trial_id, exc=None, status=upstream.status_code,
                        message=clean(body_bytes.decode('utf-8', 'replace'), self._secrets)[:400],
                        mode="upstream", log_dir=trial_log_dir, secrets=self._secrets)
                    return web.Response(
                        status=upstream.status_code,
                        body=clean(body_bytes.decode('utf-8', 'replace'), self._secrets).encode('utf-8'),
                        headers={k: upstream.headers[k] for k in ('retry-after', 'x-request-id', 'request-id') if k in upstream.headers},
                        content_type=upstream.headers.get("Content-Type", "application/json")
                            .split(";")[0].strip()), False
                _usage_accounted = False
                if recorder is not None:
                    try:
                        aggregator.on_nonstream(json.loads(body_bytes.decode("utf-8", errors="replace")))
                        _flush_response_record(aggregator, recorder, gate, protocol=protocol)
                        _usage_accounted = True
                    except Exception as exc:
                        self._body_failure(trial_id, 'upstream_protocol_error', exc)
                        log("warn", f"bridge: non-stream response recording failed ({exc!r}, trial={trial_id})")
                if aggregator.upstream_error:
                    self._upstream_api_failure(trial_id, path_suffix, aggregator, upstream, streaming=False)
                    record_upstream_error(trial_id,
                        status=aggregator.upstream_error_status or 200,
                        message=json.dumps(aggregator.upstream_error, ensure_ascii=False),
                        mode="nonstream_api_error", log_dir=trial_log_dir, secrets=self._secrets)
                elif _usage_accounted and aggregator.message()['metadata']['wire_observation']['complete']:
                    self._stream_recovered(trial_id)
                return web.Response(
                    status=upstream.status_code, body=body_bytes,
                    content_type=upstream.headers.get("Content-Type", "application/json")
                        .split(";")[0].strip()), _usage_accounted
            finally:
                await upstream.aclose()

        # Streaming: pass chunks through while feeding the aggregator.
        aggregator.start_stream()
        response = web.StreamResponse(
            status=200,
            # NO charset suffix: Anthropic SDKs match the Content-Type
            # exactly ("text/event-stream") — a "; charset=utf-8" makes
            # claude-code reject the stream and retry forever.
            headers={"Content-Type": "text/event-stream",
                     "Cache-Control": "no-cache",
                     "X-Accel-Buffering": "no"})
        client_ready = True
        try:
            await response.prepare(request)
        except (_ClientReset, ConnectionResetError):
            # The client may have timed out while the model was still waiting
            # to send headers. Read the paid response for usage, even though
            # preparing a response on that closed transport is impossible.
            client_ready = False
            log("debug", f"bridge: client disconnected before upstream headers; draining usage (trial={trial_id})")
        except BaseException:
            await upstream.aclose()
            raise
        # The OpenAI protocols pick their aggregator by path:
        # chat-completions and responses have completely different SSE
        # event shapes — a responses stream carries no choices[0].delta
        # and no usage.prompt_tokens, so the chat aggregator would see 0
        # usage (gate stuck at 0, cap/sampling inert) and empty messages
        # (measured: codex + deepseek).
        buf = b""
        # ``completed`` is bound by the relay's tuple unpacking below —
        # when _relay_stream RAISES (upstream stream break / client early
        # close), that assignment never runs and the except blocks below
        # fall through to ``return response, completed`` — an unbound
        # local would crash the handler AFTER the error was already
        # logged+recorded (observed: UnboundLocalError on mid-flight
        # upstream ReadError).  False = "stream did not complete": usage
        # was NOT accounted — the caller skips recording + sampling.
        completed = False
        try:
            # Relay with client-disconnect awareness: codex closes the
            # connection after consuming response content and fires the
            # next request immediately; the drain must not hold the
            # single-flight behind a dead client (see _relay_stream).
            completed, buf = await _relay_stream(
                request, upstream, aggregator,
                response=response, protocol=protocol, trial_id=trial_id,
                initially_disconnected=not client_ready)
            if completed and buf:
                _feed_sse_line(buf, aggregator, protocol=protocol)
            # Record the aggregated assistant message + account usage
            # ONLY on a completed relay — a disconnect-aborted response
            # is incomplete (gate may be None on no-cap trials —
            # recording still applies).
            if completed and recorder is not None:
                _flush_response_record(aggregator, recorder, gate,
                                       protocol=protocol)
            if aggregator.upstream_error:
                self._upstream_api_failure(trial_id, path_suffix, aggregator, upstream, streaming=True)
                record_upstream_error(
                    trial_id, status=aggregator.upstream_error_status or 200,
                    message=json.dumps(aggregator.upstream_error, ensure_ascii=False),
                    mode="stream_api_error", log_dir=trial_log_dir, secrets=self._secrets)
            elif completed and not aggregator.message()['metadata']['wire_observation']['complete']:
                if not self._defer_stream_failure(trial_id,message='stream ended without valid terminal event'):
                    self._fatal(trial_id, 'upstream_protocol_error', message='stream ended without valid terminal event')
            elif completed:
                self._stream_recovered(trial_id)
            # NOTE: progress sampling moved OUT of the
            # response path — the handler runs it AFTER releasing the
            # single-flight, so a long verify-scan can never hold the
            # trial's next request (see the handlers' finally blocks).
        except asyncio.CancelledError:
            aggregator.complete = False
            if recorder is not None:
                _flush_response_record(aggregator, recorder, gate, protocol=protocol)
            raise
        except (httpx.ReadError, httpx.ConnectError, httpx.ReadTimeout,
                httpx.RemoteProtocolError) as exc:
            deferred_api_error = bool(aggregator.upstream_error and self._upstream_api_failure(
                trial_id, path_suffix, aggregator, upstream, streaming=True))
            self._body_failure(trial_id, 'upstream_stream_incomplete', exc,
                               allow_native_recovery=not aggregator.upstream_error,
                               already_deferred=deferred_api_error)
            # Stream broke mid-flight — record the failure, stop writing.
            log("warn", f"bridge: upstream stream broke mid-flight "
                        f"({exc!r}, trial={trial_id})")
            record_upstream_error(
                trial_id, exc=exc, status=None,
                message=f"upstream stream broke mid-flight: {exc!r}",
                mode="stream", log_dir=trial_log_dir, secrets=self._secrets)
        except (_ClientReset, ConnectionResetError) as exc:
            # Client (e.g. codex) closed the response stream early — the
            # streamed body already reached it; NOT an upstream error, so
            # never record it into upstream_errors.jsonl (would pollute
            # the postmortem with routine client behavior).
            log("warn", f"bridge: client closed stream early "
                        f"({exc!r}, trial={trial_id})")
        except Exception as exc:
            self._body_failure(trial_id, 'upstream_stream_incomplete', exc)
            log("warn", f"bridge: stream forwarding error ({exc!r}, "
                        f"trial={trial_id})")
            record_upstream_error(
                trial_id, exc=exc, status=None,
                message=f"stream forwarding error: {exc!r}", mode="stream",
                log_dir=trial_log_dir, secrets=self._secrets)
        finally:
            await upstream.aclose()
        if not completed and recorder is not None:
            # Preserve already received reasoning/tool text after a broken stream.
            # Its metadata explicitly marks the observation incomplete; missing
            # usage must not be interpreted as a measured zero-token response.
            aggregator.complete = False
            _flush_response_record(aggregator, recorder, gate, protocol=protocol)
        if not client_ready:
            return response, completed
        try:
            await response.write_eof()
        except (_ClientReset, ConnectionResetError) as exc:
            # Client already gone — nothing more can be written.  ROUTINE
            # for codex (it closes the connection as soon as it has the
            # answer): when the relay ran to its natural end (completed —
            # usage already accounted via the drain), the failed EOF is
            # purely cosmetic → DEBUG, so a normal run cannot drown real
            # errors in WARN.  Only when the relay did NOT complete (drain
            # idle timeout / upstream break — the accounting-loss case,
            # which the relay itself already WARNs about) does this stay
            # a rate-limited WARN (1 per trial per 60s).
            if completed:
                log("debug", f"bridge: client closed before write_eof "
                             f"(routine early close, stream completed — "
                             f"{exc!r}, trial={trial_id})")
            else:
                _st = self._trials.get(trial_id)
                _now = time.monotonic()
                if _st is None or _now - _st.last_eof_warn >= 60.0:
                    if _st is not None:
                        _st.last_eof_warn = _now
                    log("warn", f"bridge: client closed before write_eof "
                                f"(incomplete relay — accounting may be "
                                f"partial; {exc!r}, trial={trial_id})")
        except Exception as exc:
            log("warn", f"bridge: write_eof failed ({exc!r}, "
                        f"trial={trial_id})")
        return response, completed

    # ── Synthetic grace turn (output-token cap) ─────────────────────
    def _cap_sse(self, *, protocol: str,
                 recorder: Optional[TrialRecorder]) -> str:
        """Synthetic OUTPUT TOKEN CAP REACHED response in the request's
        protocol — ``"anthropic"`` |
        ``"openai-responses"`` (Responses API).  Synthetic turn is NOT
        billed: usage 0, never fed to the gate or recorder totals (the
        previous len//4 estimate fabricated an uncounted usage
        value)."""
        if protocol == "anthropic":
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            _tokens = 0
            events = [
                {"type": "message_start",
                 "message": {"id": msg_id, "type": "message",
                             "role": "assistant", "content": [],
                             "model": self._model_name,
                             "stop_reason": None, "stop_sequence": None,
                             "usage": {"input_tokens": 0,
                                       "output_tokens": 0}}},
                {"type": "content_block_start", "index": 0,
                 "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "text_delta", "text": CAP_MESSAGE}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta",
                 "delta": {"stop_reason": "end_turn",
                           "stop_sequence": None},
                 "usage": {"output_tokens": _tokens}},
                {"type": "message_stop"},
            ]
            if recorder is not None:
                # emit_event=False: the synthetic
                # turn must never pair with a half-open request (a
                # dangling _turn_open after an incomplete stream would
                # fabricate a 0/0-token response event in trace.json).
                recorder.record_response(
                    recorder.make_message_for_text(CAP_MESSAGE),
                    emit_event=False)
            return "".join(
                f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
                for e in events)
        if protocol == "openai-responses":
            # OpenAI Responses-API shape (codex): created → output_item
            # added → output_text delta → output_text done → output_item
            # done → completed.  The chat-completions shape below would
            # be silently dropped by a Responses parser — the grace
            # message never reaching the agent.
            # output_item events included for stream fidelity: real
            # codex+deepseek streams terminate a message item with
            # output_item.added/done (observed) — a strict Responses
            # client may treat a delta-without-item stream as malformed.
            _resp_id = f"resp_{uuid.uuid4().hex[:16]}"
            _item_id = f"msg_{uuid.uuid4().hex[:16]}"
            _usage = {"input_tokens": 0, "output_tokens": 0}
            _item = {"id": _item_id, "type": "message", "role": "assistant",
                     "content": [{"type": "output_text",
                                  "text": CAP_MESSAGE, "annotations": []}]}
            events = [
                {"type": "response.created",
                 "response": {"id": _resp_id, "status": "in_progress",
                              "usage": _usage}},
                {"type": "response.output_item.added",
                 "output_index": 0, "item": _item},
                {"type": "response.output_text.delta",
                 "delta": CAP_MESSAGE},
                {"type": "response.output_text.done",
                 "item_id": _item_id, "output_index": 0,
                 "text": CAP_MESSAGE},
                {"type": "response.output_item.done",
                 "output_index": 0, "item": _item},
                {"type": "response.completed",
                 "response": {"id": _resp_id, "status": "completed",
                              "usage": _usage}},
            ]
            if recorder is not None:
                # emit_event=False: the synthetic
                # turn must never pair with a half-open request (a
                # dangling _turn_open after an incomplete stream would
                # fabricate a 0/0-token response event in trace.json).
                recorder.record_response(
                    recorder.make_message_for_text(CAP_MESSAGE),
                    emit_event=False)
            return "".join(
                f"data: {json.dumps(e)}\n\n" for e in events)
        raise ValueError("unsupported cap protocol")

    # Anthropic / OpenAI Responses paths differ only in
    # the wire shape (cap/record protocol tag, forward path, error-body
    # shape, parameter policy).  A single interception chain keeps
    # the body guard → single-flight → cap gate → tool/parameter policy →
    # record → forward/account → capture → release → verify sequence from being maintained in
    # triplicate.
    async def _handle_request(self, request: web.Request, **kwargs):
        task = asyncio.current_task()
        self._request_tasks.add(task)
        try:
            return await self._handle_request_impl(request, **kwargs)
        finally:
            self._request_tasks.discard(task)

    async def _handle_request_impl(self, request: web.Request, *,
                              cap_protocol: str, forward_protocol: str,
                              path_suffix: str, anthropic: bool,
                              inject_output_cap: bool = False,
                              is_compaction: bool = False):
        trial_id, state = self._trial(request)
        if state is None:
            return web.json_response(_busy_body("unregistered trial", anthropic=anthropic), status=401)
        body = await self._read_body(
            request, trial_id,
            log_dir=state.log_dir if state is not None else None)
        if body is None:
            return await _bad_body_response(request, ValueError("empty"),
                                            trial_id=trial_id,
                                            log_dir=(state.log_dir
                                                     if state is not None
                                                     else None))
        # Evidence of the architecture-level tool removal (pre-strip
        # view — the model never sees these definitions) before the
        # strip.
        recorder = state.recorder
        attempt = recorder.record_attempt(body, protocol=cap_protocol,
            path=path_suffix) if recorder is not None else None
        if self._closed or state.stopping:
            if recorder is not None:
                recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="trial_stopping")
            return web.json_response(_busy_body("trial stopping", anthropic=anthropic), status=503)
        # Serialize (wait for the previous request) instead of 429 —
        # see _acquire_flight.  Cancellation while waiting propagates
        # (the client is gone; no slot is taken).
        try:
            acquired = await self._acquire_flight(state, request)
        except asyncio.CancelledError:
            if recorder is not None:
                recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="cancelled_while_queued")
            raise
        if not acquired:
            if recorder is not None:
                recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="client_disconnected_while_queued")
            return web.Response(status=499)
        completed = False
        sample = None
        observed_count = None
        try:
            gate = state.gate if state is not None else None
            if recorder is not None:
                recorder.admit_attempt(attempt)
            if self._closed or state.stopping:
                if recorder is not None:
                    recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="trial_stopping")
                return web.json_response(_busy_body("trial stopping", anthropic=anthropic), status=503)
            if gate is not None:
                if is_compaction and gate.at_cap:
                    if recorder is not None:
                        recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="output_cap_compaction")
                    return web.json_response(
                        {"error": {"message": "output token cap reached"}}, status=429)
                decision = gate.decide()
                if decision == "cutoff":
                    state.control.set('output_cap', evidence='local_cap_cutoff')
                    if recorder is not None:
                        recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="output_cap_cutoff")
                    return web.json_response(
                        _busy_body("output token cap reached",
                                   anthropic=anthropic),
                        status=429)
                if decision == "grace":
                    state.control.set('output_cap', evidence='local_cap_grace')
                    if recorder is not None:
                        recorder.block_attempt(attempt, body, protocol=cap_protocol, reason="output_cap_grace")
                    text = self._cap_sse(protocol=cap_protocol,
                                         recorder=recorder)
                    return web.Response(text=text, status=200,
                                        content_type="text/event-stream")
            _stripped = stripped_tool_names(body)
            body = strip_spawn_tools(body)
            # The experiment configuration owns model identity on every route,
            # including compaction. The container's credential authenticates a
            # trial, not a particular executable inside that container.
            body = {**body, 'model': self._model_name}
            if inject_output_cap:
                # Responses route only (codex): a request without
                # ``max_output_tokens`` leaves the per-call ceiling to
                # the backend, and one relay endpoint answers 32768 — a
                # quarter of the harness's 128K cap, which silently cut
                # long reasoning turns.  See wire.ensure_max_output_tokens
                # for the measurements.
                body = ensure_max_output_tokens(body, DEFAULT_MAX_TOKENS)
            # Explicit parameter policy (the "no defaults" control
            # layer, 2026-10-03): GLM/Qwen requests get every controlled
            # parameter pinned to the register's fixed value — thinking
            # (canonical ``enabled``), thinking strength, sampling
            # (temperature/top_p), chat-route output cap — no matter
            # what the CLI chose to send or omit.  See
            # cgbench/param_policy.py and
            # docs/glm_qwen_parameter_register.md §3.  Runs on ALL routes.
            if not is_compaction:
                body = apply_param_policy(
                    body, model=self._model_name,
                    protocol=("openai-responses"
                              if path_suffix == "/responses"
                              else "anthropic"))
            if recorder is not None:
                recorder.begin_turn(kind="compaction" if is_compaction else "generation", attempt=attempt)
                recorder.record_request(body, protocol=cap_protocol,
                                        stripped_tools=_stripped)
            resp, completed = await self._forward(
                request, trial_id=trial_id, body=body,
                path_suffix=path_suffix, protocol=forward_protocol,
                anthropic=anthropic, recorder=recorder, gate=gate,
                trial_log_dir=(state.log_dir if state is not None
                               else None))
            if recorder is not None:
                recorder.finish_attempt(attempt, status=resp.status, transport_complete=completed)
            if completed and gate is not None:
                observed_count = gate.completion_tokens
                if self._sample_capture_cb is not None:
                    try:
                        sample = await self._sample_capture_cb(observed_count)
                    except Exception as exc:
                        log("warn", f"bridge: snapshot capture failed: {exc!r}")
            return resp
        except asyncio.CancelledError:
            if recorder is not None:
                if attempt is not None and attempt.get("disposition") == "finished":
                    attempt["observation_cancelled"] = True
                else:
                    recorder.finish_attempt(attempt, cancelled=True)
            raise
        except Exception as exc:
            # Keep attempt and usage state honest even if a non-network bug
            # escapes forwarding. Do not fabricate a successful model response.
            if recorder is not None:
                recorder.finish_attempt(attempt, transport_complete=False,
                                        error_type=type(exc).__name__)
            self._fatal(trial_id, 'host_exception', **exception_record(exc))
            raise
        finally:
            self._release_flight(state)
            # Progress-curve sampling AFTER the single-flight is
            # released: a long verify-scan must never hold
            # the trial's next request in the queue.
            if completed and gate is not None \
                    and self._sample_cb is not None:
                if self._sample_capture_cb is None or sample is not None:
                    argument = observed_count if self._sample_capture_cb is None else sample
                    task = asyncio.create_task(self._sample_cb(argument))
                    self._sample_tasks.add(task)
                    def finished(done):
                        self._sample_tasks.discard(done)
                        if not done.cancelled() and done.exception() is not None:
                            log("warn", f"bridge: progress sampling failed: {done.exception()!r}")
                    task.add_done_callback(finished)

    async def _handle_anthropic_messages(self, request: web.Request):
        return await self._handle_request(
            request, cap_protocol="anthropic",
            forward_protocol="anthropic", path_suffix="/v1/messages",
            anthropic=True)

    async def _handle_openai_chat(self, request: web.Request):
        trial_id, state = self._trial(request)
        if state is None:
            return web.json_response({'error': {'message': 'unknown trial'}}, status=401)
        self._fatal(trial_id, 'unsupported_protocol', message='Chat Completions removed; use Responses')
        return web.json_response({'error': {'type': 'unsupported_protocol',
            'message': 'Chat Completions removed; use /responses'}}, status=410)

    async def _handle_openai_responses(self, request: web.Request):
        # Responses endpoint: relayed verbatim (same-protocol); no
        # parameter policy (codex's reasoning is its own config), but
        # the per-call output cap IS injected (codex sends none, so the
        # backend's default — 32768 on some relays — would apply instead
        # of the harness's 128K) — everything else runs the shared
        # interception chain.
        return await self._handle_request(
            request, cap_protocol="openai-responses",
            forward_protocol="openai", path_suffix="/responses",
            anthropic=False,
            inject_output_cap=True)

    async def _handle_responses_compact(self, request: web.Request):
        """Same-protocol compaction; generation parameters are not valid here."""
        return await self._handle_request(
            request, cap_protocol="openai-responses", forward_protocol="openai",
            path_suffix="/responses/compact", anthropic=False,
            is_compaction=True)

    async def _handle_count_tokens(self, request: web.Request):
        """Aux route: advisory token estimate for the CLI probe."""
        trial_id, _ = self._trial(request)
        try:
            body = await request.json()
            estimate = max(1, len(json.dumps(body, ensure_ascii=False)) // 4)
        except Exception:
            estimate = 128
        return web.json_response({"input_tokens": estimate})

    async def _handle_models(self, request: web.Request):
        """Aux route: model list for the CLI startup probe."""
        names: List[str] = []
        # Prefer the model of an active trial session when available.
        for state in self._trials.values():
            try:
                m = getattr(state.recorder, "_model_name", "") or ""
                if m:
                    names.append(m)
                    break
            except Exception:
                pass
        if not names and self._model_name:
            names.append(self._model_name)
        return web.json_response({"data": [{"id": n} for n in names]})
