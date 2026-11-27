"""Derive text lengths and observed spans from saved messages, offline only."""


def analyze_message(message):
    metadata = message.get("metadata") or {}
    wire = metadata.get("wire_observation") or metadata.get("reasoning_observation") or {}
    content = message.get("content")
    blocks = [block for block in content if isinstance(block, dict) and
              block.get("type") == "reasoning"] if isinstance(content, list) else []
    visible = "".join(block.get("reasoning") or "" for block in blocks if not block.get("redacted"))
    channels = {key for key, value in (metadata.get("reasoning_channels") or {}).items() if value}
    opaque = set()
    if any(block.get("redacted") for block in blocks):
        opaque.add("redacted_thinking")
    for item in metadata.get("reasoning_items") or []:
        if item.get("encrypted_content"):
            opaque.add("encrypted_content")
        if item.get("summary"):
            channels.add("reasoning_summary_text")
        if item.get("content"):
            channels.add("reasoning_text")
    legacy = metadata.get("reasoning_text_kind")
    if not channels and legacy:
        channels.add("reasoning_text" if legacy == "raw" else "reasoning_summary_text")
    if visible and not channels:
        channels.add("thinking_or_reasoning_content")
    timing = dict(message.get("perf_metrics") or {})
    first, last = timing.get("time_to_first_reasoning_ms"), timing.get("last_reasoning_event_ms")
    span = round(last - first, 3) if first is not None and last is not None else timing.get("reasoning_observed_span_ms")
    return {
        "visible_chars": len(visible), "visible_utf8_bytes": len(visible.encode("utf-8")),
        "wire_channels": sorted(channels), "opaque_payloads": sorted(opaque),
        "text_semantics": "not_inferred_from_field_name",
        "reported_reasoning_tokens": wire.get("reported_reasoning_tokens"),
        "reported_output_tokens": wire.get("reported_output_tokens"),
        "complete": wire.get("complete"),
        "token_source": wire.get("reasoning_token_source", wire.get("token_source", "not_reported")),
        "reasoning_observed_span_ms": span,
        "server_reasoning_ms": None,
        "timing": timing,
    }
