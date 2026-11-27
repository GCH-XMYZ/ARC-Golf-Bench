"""Export observed reasoning separately from answers and tool behavior, offline."""
import argparse
import json
from pathlib import Path


def split_message(message):
    metadata = message.get("metadata") or {}
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    reasoning, opaque, answers, calls = [], [], [], []
    segments = metadata.get("reasoning_segments")
    if segments is not None:
        reasoning = [dict(s) for s in segments if s.get("text")]
    else:
        # Older files retain full items even when the convenience text lost a
        # summary-only item. Recover each item's selected text where possible.
        for item in metadata.get("reasoning_items") or []:
            channels = {name: "".join(p.get("text") or "" for p in item.get(field) or []
                        if isinstance(p, dict) and p.get("type") == typename)
                        for name, field, typename in (
                            ("reasoning_text", "content", "reasoning_text"),
                            ("reasoning_summary_text", "summary", "summary_text"))}
            selected = "reasoning_text" if channels["reasoning_text"] else "reasoning_summary_text"
            if channels[selected]:
                reasoning.append({"item_id": item.get("id"), "channels": channels,
                                  "selected_channel": selected, "text": channels[selected]})
        if not reasoning:
            for index, block in enumerate(blocks):
                if isinstance(block, dict) and block.get("type") == "reasoning" and not block.get("redacted"):
                    text = block.get("reasoning") or ""
                    if text:
                        reasoning.append({"block_index": index, "text": text,
                            "selected_channel": metadata.get("reasoning_text_channel", "thinking_or_reasoning"),
                            "channels": metadata.get("reasoning_channels") or {"thinking_or_reasoning": text}})
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "reasoning" and block.get("redacted"):
            opaque.append({"kind": "redacted_thinking", "block_index": index, "data": block.get("reasoning")})
        elif kind == "text":
            answers.append({"block_index": index, "text": block.get("text") or ""})
        elif kind == "tool_use":
            calls.append(block)
    if isinstance(content, str):
        answers.append({"text": content})
    for item in metadata.get("reasoning_items") or []:
        if item.get("encrypted_content"):
            opaque.append({"kind": "encrypted_content", "item_id": item.get("id"),
                           "data": item["encrypted_content"]})
    signatures = [{"block_index": i, "signature": b["signature"]} for i, b in enumerate(blocks)
                  if isinstance(b, dict) and b.get("type") == "reasoning" and b.get("signature")]
    return {"reasoning": reasoning, "opaque_reasoning": opaque, "signatures": signatures,
            "signature_events": metadata.get("signature_events") or [],
            "answer": answers, "tool_calls": calls,
            "compaction": metadata.get("compaction_items") or []}


def extract_trial(folder):
    folder = Path(folder)
    paths = {name: folder / name for name in ("messages.json", "trace.json")}
    from cgbench.message_store import load_messages
    messages = load_messages(folder)
    trace = json.loads(paths["trace.json"].read_text(encoding="utf-8"))
    responses, errors, seen = [], [], set()
    for event in trace.get("events", []):
        if event.get("action") != "response":
            continue
        index = event.get("response_message_index")
        if type(index) is not int or not 0 <= index < len(messages):
            errors.append({"step": event.get("step"), "error": "missing_or_invalid_response_index"})
            continue
        if index in seen:
            errors.append({"step": event.get("step"), "error": "duplicate_response_index", "index": index})
            continue
        seen.add(index)
        message = messages[index]
        if message.get("role") != "assistant":
            errors.append({"index": index, "error": "response_is_not_assistant"})
            continue
        wire = (message.get("metadata") or {}).get("wire_observation") or event.get("wire_observation") or {}
        stop = event.get("stop_reason")
        split = split_message(message)
        responses.append({"step": event.get("step"), "response_message_index": index,
            "transport_complete": wire.get("complete"), "stop_reason": stop,
            "generation_complete": (False if stop in ("max_tokens", "max_output_tokens", "incomplete", "failed", "api_error")
                or wire.get("complete") is False else True if wire.get("complete") is True
                and stop in ("completed", "end_turn", "tool_use", "stop") else None),
            "reported_reasoning_tokens": wire.get("reported_reasoning_tokens"),
            "reasoning_visibility": "text" if split["reasoning"] else "opaque_only" if split["opaque_reasoning"] else "none_observed",
            **split})
    from cgbench.artifacts import file_record
    if hasattr(messages, 'path'):
        paths[messages.path.name] = messages.path
    return {"schema_version": 1, "source": str(folder.resolve()),
            "source_sha256": {name: file_record(path)['sha256'] for name, path in paths.items()},
            "index_complete": not errors, "errors": errors, "responses": responses,
            "text_semantics": "API-visible content; internal chain completeness not certified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = extract_trial(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not result["index_complete"]:
        raise SystemExit("Extraction has index errors; see output")


if __name__ == "__main__":
    main()
