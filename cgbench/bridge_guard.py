"""Robust body-parse helpers.

The bridge must answer an empty / truncated request body with a shaped
400, never a bare aiohttp 500 that crashes the agent CLI (claude-code
retry-POSTs a consumed body stream).  The bridge handlers call these
directly — the earlier harness's monkey-patch that shared them is gone.
"""

import os
from typing import Any

from .logging_utils import log
from .trial_log import record_upstream_error

#: aiohttp's default request-body cap is 1 MiB (1024**2) — far below what a
#: long claude-code session sends: the CLI resends the FULL history every
#: turn, so a ~330k-token parent context serializes past 1 MiB (Chinese-heavy
#: text ≈ 3 B/token) and aiohttp refuses the request with
#: HTTPRequestEntityTooLarge BEFORE reading any byte
#: ("API Error: 400 request body is not valid JSON", Content-Length=1056763,
#: got=0B).  ``Application._make_request`` reads ``app._client_max_size`` per
#: request, so raising it after app creation is enough.
_MAX_BODY_BYTES = int(os.environ.get("CG_BRIDGE_MAX_BODY_MB") or 64) * 1024 * 1024


def _trial_id_from_auth(request) -> str:
    """Best-effort trial id from the request's auth token (``trial-<id>``)."""
    try:
        _h = (request.headers.get("Authorization")
              or request.headers.get("x-api-key") or "")
        _tok = _h.split()[-1] if _h else ""
        if _tok.startswith("trial-"):
            return _tok[len("trial-"):]
    except Exception:
        pass
    return "?"


async def _bad_body_response(request, exc, *, trial_id: str = "?",
                             log_dir=None) -> Any:
    """Shaped 400 for an unparseable / too-large request body.

    Shared by the robust body-parse guard:
    one per-trial error record (``"mode": "parse"``) for postmortem,
    and a PROTOCOL-SHAPED error body — Anthropic routes get the
    ``{"type": "error", ...}`` shape their SDKs expect, OpenAI routes
    get the ``{"error": {...}}`` shape theirs expect (same branching as
    the single-flight gate's ``_busy_body``).  The body is read back for
    the log line (best-effort — the stream may already be consumed).
    ``log_dir`` is the per-trial bridge-log directory (travels with the
    call, never global state).  Never raises.
    """
    from aiohttp import web as _aiohttp_web
    from aiohttp.web_exceptions import (
        HTTPRequestEntityTooLarge as _TooLarge,
    )
    _raw = b""
    try:
        _raw = await request.read()
    except Exception:
        pass
    _len = request.headers.get("Content-Length")
    _first = _raw[:60]
    log("error", f"bridge handler received an unparseable body "
                 f"({type(exc).__name__}): Content-Length={_len!r} "
                 f"got={len(_raw)}B first={_first!r} — answering 400")
    record_upstream_error(
        trial_id, exc=exc, status=400,
        message=f"unparseable request body "
                f"(Content-Length={_len!r}, got {len(_raw)}B, "
                f"first={_first!r}): {str(exc)[:120]}",
        mode="parse", log_dir=log_dir)
    _too_large = isinstance(exc, _TooLarge)
    _msg = ("request body too large "
            f"(aiohttp client_max_size cap={_MAX_BODY_BYTES}B)"
            if _too_large else "request body is not valid JSON")
    if "anthropic" in request.path:
        return _aiohttp_web.json_response(
            {"type": "error",
             "error": {"type": "invalid_request_error", "message": _msg}},
            status=400)
    return _aiohttp_web.json_response(
        {"error": {"type": "invalid_request_error", "message": _msg}},
        status=400)
