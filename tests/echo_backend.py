"""Local test-only Anthropic/Responses backend; no supplier calls."""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

#: Header names whose VALUES are masked before hitting the capture file
#: (the observation target is parameter fidelity, not credentials).
_MASKED_HEADERS = frozenset({
    "authorization", "x-api-key", "api-key", "anthropic-auth-token",
    "x-goog-api-key", "proxy-authorization",
})

#: Body keys surfaced on the console line / record summary — the audit's
#: parameter inventory.  ``thinking`` covers the DeepSeek/GLM shape,
#: ``enable_thinking`` the DashScope shape (see the GLM/Qwen register).
_INTERESTING_KEYS = (
    "model", "max_tokens", "max_output_tokens", "temperature", "top_p",
    "top_k", "thinking", "enable_thinking", "reasoning_effort",
    "tool_choice", "stream", "stream_options", "stop", "incremental_output",
)


def _mask(value: str) -> str:
    v = str(value or "")
    return "***" if len(v) <= 8 else v[:6] + "…"


def _count_occurrences(haystack: str, needle: str) -> int:
    return haystack.count(needle)


def summarize_body(body: Any) -> Dict[str, Any]:
    """The observation summary for one request body (pure).

    Keys: the interesting parameter values (present ones only), tool /
    message counts, system-layer char count, and the number of
    ``cache_control`` occurrences (prompt-caching blocks the CLI may be
    sending).  Malformed (non-dict) bodies yield ``{}``."""
    if not isinstance(body, dict):
        return {}
    out: Dict[str, Any] = {}
    for k in _INTERESTING_KEYS:
        if k in body:
            out[k] = body[k]
    tools = body.get("tools")
    if isinstance(tools, list):
        out["n_tools"] = len(tools)
    msgs = body.get("messages")
    if isinstance(msgs, list):
        out["n_messages"] = len(msgs)
    inp = body.get("input")
    if isinstance(inp, list):
        out["n_input_items"] = len(inp)
    elif isinstance(inp, str):
        out["n_input_items"] = 1
    sys_field = body.get("system") or body.get("instructions")
    if isinstance(sys_field, str):
        out["system_chars"] = len(sys_field)
    elif isinstance(sys_field, list):
        out["system_chars"] = sum(
            len(b.get("text") or "") for b in sys_field
            if isinstance(b, dict))
    text = json.dumps(body, ensure_ascii=False)
    cc = _count_occurrences(text, "cache_control")
    if cc:
        out["cache_control_count"] = cc
    return out


# ── Minimal valid replies (the CLI must be able to finish a turn) ────────

_ECHO_TEXT = "ok"


def _anthropic_sse(model: str) -> str:
    events = [
        {"type": "message_start",
         "message": {"id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message",
                     "role": "assistant", "content": [], "model": model,
                     "stop_reason": None, "stop_sequence": None,
                     "usage": {"input_tokens": 1, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "text_delta", "text": _ECHO_TEXT}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta",
         "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
                   for e in events)


def _anthropic_json(model: str) -> Dict[str, Any]:
    return {"id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message",
            "role": "assistant", "model": model,
            "content": [{"type": "text", "text": _ECHO_TEXT}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def _responses_sse(model: str) -> str:
    """Responses-API stream (codex) — same shape the bridge's cap-grace
    synthesis uses, so a strict Responses client parses it."""
    resp_id = f"resp_{uuid.uuid4().hex[:16]}"
    item_id = f"msg_{uuid.uuid4().hex[:16]}"
    # ``total_tokens`` is REQUIRED by codex's strict serde (observed:
    # "failed to parse ResponseCompleted: missing field `total_tokens`"
    # → reconnect loop) — keep the echo faithful to real endpoints.
    usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    item = {"id": item_id, "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": _ECHO_TEXT,
                         "annotations": []}]}
    events = [
        {"type": "response.created",
         "response": {"id": resp_id, "status": "in_progress",
                      "model": model, "usage": usage}},
        {"type": "response.output_item.added",
         "output_index": 0, "item": item},
        {"type": "response.output_text.delta", "delta": _ECHO_TEXT},
        {"type": "response.output_text.done", "item_id": item_id,
         "output_index": 0, "text": _ECHO_TEXT},
        {"type": "response.output_item.done",
         "output_index": 0, "item": item},
        {"type": "response.completed",
         "response": {"id": resp_id, "status": "completed",
                      "model": model, "usage": usage}},
    ]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


def _classify(path: str, method: str) -> Optional[str]:
    """Route classification by path suffix — the server accepts any
    prefix (``/v1/…``, ``/anthropic/v1/…``, ``/openai/v1/…``), so both a
    bare CLI and the bridge can point at it unchanged (pure)."""
    if path.endswith("/count_tokens"):
        return "count_tokens"
    if path.endswith("/responses"):
        return "responses"
    if path.endswith("/messages"):
        return "anthropic"
    if path.endswith("/models") and method == "GET":
        return "models"
    return None


class EchoBackend:
    """Capture server: logs every request, answers minimally.

    ``exit_after > 0`` stops the server cleanly once that many requests
    were captured — scripted one-shot observations (start, run the CLI
    once, read the JSONL) need no manual shutdown.
    """

    def __init__(self, *, log_dir: str, model: str = "echo-model",
                 exit_after: int = 0) -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._log_dir / "requests.jsonl"
        self._model = model
        self._exit_after = int(exit_after or 0)
        self._count = 0
        self._port = 0
        self._runner = None
        self._done = asyncio.Event()

    # ── Lifecycle ───────────────────────────────────────────────────
    def _build_app(self):
        from aiohttp import web
        app = web.Application(client_max_size=8 * 1024 * 1024)
        app.router.add_route("*", "/{tail:.*}", self._handle)
        return app

    async def start(self, host: str = "0.0.0.0", port: int = 0) -> int:
        from aiohttp import web
        self._runner = web.AppRunner(self._build_app())
        await self._runner.setup()
        site = web.TCPSite(self._runner, host, port)
        await site.start()
        for sock in site._server.sockets:  # type: ignore[attr-defined]
            self._port = sock.getsockname()[1]
            break
        return self._port

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def wait_done(self) -> None:
        """Resolves when ``exit_after`` requests were captured (or never,
        for the default unlimited server)."""
        await self._done.wait()

    # ── Capture ─────────────────────────────────────────────────────
    async def _handle(self, request):
        from aiohttp import web

        raw = await request.read()
        body: Any = None
        if raw:
            try:
                body = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                body = {"_raw": raw.decode("utf-8", errors="replace")[:2000]}
        route = _classify(request.path, request.method)

        self._count += 1
        summary = summarize_body(body)
        headers = {k: (_mask(v) if k.lower() in _MASKED_HEADERS else v)
                   for k, v in request.headers.items()}
        record = {
            "ts": time.time(),
            "n": self._count,
            "method": request.method,
            "path": request.path,
            "query": request.query_string,
            "route": route,
            "model_field": (body or {}).get("model") if isinstance(body, dict) else None,
            "summary": summary,
            "headers": headers,
            "body": body,
        }
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:  # never take the server down for logging
            print(f"[echo] WARN capture write failed: {exc!r}")

        print(f"[echo] #{self._count} {request.method} {request.path} "
              f"route={route} bytes={len(raw)} {summary}")

        if self._exit_after and self._count >= self._exit_after:
            self._done.set()

        model = (body or {}).get("model") if isinstance(body, dict) else None
        model = model or self._model

        if route == "count_tokens":
            est = max(1, len(json.dumps(body, ensure_ascii=False)) // 4)
            return web.json_response({"input_tokens": est})
        if route == "models":
            return web.json_response({"data": [{"id": self._model}]})

        stream = True
        if isinstance(body, dict) and body.get("stream") is False:
            stream = False
        if route == "anthropic":
            if stream:
                return web.Response(text=_anthropic_sse(model),
                                    content_type="text/event-stream")
            return web.json_response(_anthropic_json(model))
        if route == "responses":
            return web.Response(text=_responses_sse(model),
                                content_type="text/event-stream")
        # Unknown route: still captured (the miss itself is a signal).
        return web.json_response(
            {"error": {"type": "not_found",
                       "message": f"echo backend: no route for {request.path}"}},
            status=404)
