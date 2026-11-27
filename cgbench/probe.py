"""Startup probes for backend capability gates (2026-09-01).

``probe_responses_support`` answers "does this OpenAI-format endpoint
actually speak the Responses API?" — the protocol codex speaks.  A codex
run against a chat-only endpoint would otherwise fail mid-task (the 404
relayed to the CLI, burning retries and tokens) or degrade silently;
the probe stops that at STARTUP with a clear error.

``probe_anthropic_support`` (2026-10-06) is the mirror for the
Anthropic-format side: claude-code (or a custom anthropic-protocol
agent) talks Anthropic Messages, and an ``--api-url`` that does not
serve ``/v1/messages`` 404s on every turn.  Measured on DeepSeek:
``https://api.deepseek.com/anthropic`` serves it; the OpenAI-format
``https://api.deepseek.com/v1`` answers 404 for ``/v1/messages`` (and
for ``/v1/v1/messages`` after the bridge's path join) — exactly the
misconfiguration the startup probe catches before any tokens burn.

Probe semantics: POST a minimal body to ``<url>/responses``.
  * 404 / 405 / 501 → the route does not exist → ``"unsupported"``
  * any other HTTP response (400 / 422 / 200 …) → the route exists →
    ``"ok"`` (real endpoints reject the minimal body with a 4xx BEFORE
    any model inference, so the probe costs no tokens)
  * connection failure / timeout → ``"error"`` (transient — the caller
    decides; we WARN and proceed rather than stop a run on a blip)

Pure and offline-testable via ``httpx.MockTransport``.
"""


def probe_responses_support(api_url: str, api_key: str, model_name: str,
                            timeout: float = 15.0,
                            transport=None) -> str:
    """Probe ``<api_url>/responses``; returns ``"ok"`` | ``"unsupported"``
    | ``"error"``.  Never raises."""
    import httpx

    url = (api_url or "").rstrip("/") + "/responses"
    client = httpx.Client(
        timeout=httpx.Timeout(timeout, connect=10.0),
        transport=transport,
        trust_env=True,
    )
    try:
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={"model": model_name},
        )
    except Exception:
        return "error"
    finally:
        client.close()
    if resp.status_code in (404, 405, 501):
        return "unsupported"
    return "ok"


def probe_anthropic_support(api_url: str, api_key: str, model_name: str,
                            timeout: float = 15.0,
                            transport=None) -> str:
    """Probe ``<api_url>/v1/messages``; returns ``"ok"`` |
    ``"unsupported"`` | ``"error"``.  Never raises.

    Minimal body ``{"model": …}`` — real endpoints reject it with a 4xx
    validation error before any inference (DeepSeek: 422 "missing field
    `messages`", 2026-10-06), so the probe costs no tokens.  Headers
    mirror the bridge's anthropic-backend shape (``x-api-key`` +
    ``anthropic-version``)."""
    import httpx

    url = (api_url or "").rstrip("/") + "/v1/messages"
    client = httpx.Client(
        timeout=httpx.Timeout(timeout, connect=10.0),
        transport=transport,
        trust_env=True,
    )
    try:
        resp = client.post(
            url,
            headers={"x-api-key": api_key,
                     "anthropic-version": "2023-06-01",
                     "Content-Type": "application/json"},
            json={"model": model_name},
        )
    except Exception:
        return "error"
    finally:
        client.close()
    if resp.status_code in (404, 405, 501):
        return "unsupported"
    return "ok"


def probe_reasoning_effort_support(api_url: str, api_key: str,
                                   model_name: str, effort: str,
                                   timeout: float = 15.0,
                                   transport=None) -> str:
    """Probe whether *model_name* accepts ``reasoning.effort=effort`` on
    ``<api_url>/responses``; returns ``"ok"`` | ``"unsupported"`` |
    ``"error"``.  Never raises.

    Why this exists (2026-10-11): the GPT family's strength pin is
    ``max``, the top rung of the Responses effort grid — but the grid
    is PER MODEL, not per family.  Measured: ``gpt-5.6-luna`` answers
    "Supported values are: 'none', 'low', 'medium', 'high', 'xhigh',
    and 'max'", while the older ``gpt-5`` generation tops out at
    ``high``.  A pin outside a model's grid 400s on EVERY turn, so the
    run burns its whole budget on retries; this probe turns that into
    a startup error that names the accepted values.

    **The probe is free by construction** — no inference is billed in
    either outcome.  It sends ``input`` (so validation reaches the
    reasoning block at all; without it a missing-input error wins and
    the grid is never checked — measured) TOGETHER WITH a
    ``temperature`` the GPT family rejects outright.  Measured
    validation order on api.openai.com: ``reasoning.effort`` is checked
    BEFORE ``temperature``, so

      * a value outside the grid    → 400 whose error names
        ``reasoning.effort`` and lists the accepted values → the run
        stops with the real grid in hand;
      * a value inside the grid     → 400 whose error names
        ``temperature`` → the request is rejected before inference, so
        nothing is billed.

    Only the third case — a lenient endpoint that accepts BOTH
    parameters — would run a real call; ``max_output_tokens`` is
    therefore pinned to a 16-token ceiling to bound that (a relay may
    still bill a handful of tokens in that case, which is why the
    caller treats "error" as a warning rather than a stop).
    """
    import httpx

    url = (api_url or "").rstrip("/") + "/responses"
    client = httpx.Client(
        timeout=httpx.Timeout(timeout, connect=10.0),
        transport=transport,
        trust_env=True,
    )
    try:
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            json={"model": model_name,
                  "input": "ok",
                  "max_output_tokens": 16,
                  # The deliberate second error — see the docstring.
                  "temperature": 0.7,
                  "reasoning": {"effort": effort}},
        )
    except Exception:
        return "error"
    finally:
        client.close()
    if resp.status_code == 200:
        return "ok"  # lenient endpoint — both parameters accepted
    if resp.status_code in (404, 405, 501):
        return "unsupported"
    # A grid violation is identified by the error's OWN param/field, not
    # by a substring sweep: the accepted-values list must be reported
    # against reasoning.effort specifically, or an unrelated 400 that
    # merely happens to contain both words would look like a reject.
    _param = ""
    _text = ""
    try:
        _text = resp.text or ""
        _body = resp.json()
        if isinstance(_body, dict):
            _err = _body.get("error")
            if isinstance(_err, dict):
                _param = str(_err.get("param") or "")
    except Exception:
        pass
    if _param in ("reasoning.effort", "reasoning"):
        return "unsupported"
    if not _param and "reasoning" in _text and "effort" in _text:
        return "unsupported"
    return "ok"
