"""Analyze saved trace/messages files without importing or calling the runner."""
import argparse
import json
from pathlib import Path

from .context import request_context
from .observations import analyze_message


def analyze_trial(folder):
    folder = Path(folder)
    trace = json.loads((folder / "trace.json").read_text(encoding="utf-8"))
    from cgbench.message_store import load_messages
    messages = load_messages(folder)
    # Modern traces have explicit response indices; avoid retaining a second
    # copy of every historical assistant reply just for legacy fallback.
    observed = ([m for m in messages if isinstance(m, dict) and any(
        key in (m.get("metadata") or {}) for key in ("wire_observation", "reasoning_observation"))]
        if any(e.get('action') == 'response' and e.get('response_message_index') is None
               for e in trace.get('events', [])) else [])
    responses, requests = [], []
    pointer, observed_index = 0, 0
    for event in trace.get("events", []):
        if event.get("action") == "request":
            bounds = event.get("request_message_range")
            if bounds is not None:
                snapshot = messages[bounds[0]:bounds[1]]
                pointer = bounds[1]
            elif (event.get("context") or {}).get("input_items") is not None:
                # Read-only support for pre-separation captures.
                count = event["context"]["input_items"]
                count += int(pointer < len(messages) and messages[pointer].get("role") == "system")
                snapshot = messages[pointer:pointer+count]
                pointer += count
            else:
                snapshot = []
            derived = request_context({"messages": snapshot}, protocol="normalized")
            requests.append({"step": event.get("step"), "wire_request_kind": event.get("request_kind"),
                             "local_compaction_inferred": derived["summary_prompt_detected"],
                             "classification_basis": derived["classification_basis"],
                             "request_json_bytes": event.get("request_json_bytes",
                                 (event.get("context") or {}).get("request_json_bytes"))})
        elif event.get("action") == "response":
            index = event.get("response_message_index")
            if index is not None:
                message = messages[index]
                pointer = index + 1
            else:
                message = observed[observed_index] if observed_index < len(observed) else {}
                pointer += 1
            observed_index += 1
            info = analyze_message(message)
            content = message.get("content") or []
            tools = [block for block in content if isinstance(block, dict) and block.get("type") == "tool_use"]
            terminal_names = {"Bash", "exec", "exec_command", "shell", "shell_command"}
            responses.append({"step": event.get("step"), **info,
                              "terminal_tool_calls": sum(t.get("name") in terminal_names for t in tools),
                              "stop_reason": event.get("stop_reason")})
    stdout = (folder / "stdout.txt").read_text(encoding="utf-8", errors="replace") if (folder / "stdout.txt").exists() else ""
    tool_messages = [m for m in messages if m.get("role") == "tool" or
        (isinstance(m.get("content"), list) and any(isinstance(b, dict) and b.get("type") == "tool_result"
                                                  for b in m["content"]))]
    reported = [r["reported_reasoning_tokens"] for r in responses if r["reported_reasoning_tokens"] is not None]
    return {"source": str(folder), "framework": trace.get("framework"), "requests": requests,
            "responses": responses, "local_compactions_inferred": sum(r["local_compaction_inferred"] for r in requests),
            "terminal_tool_calls": sum(r["terminal_tool_calls"] for r in responses),
            "reported_reasoning_tokens": sum(reported) if responses and len(reported) == len(responses) else None,
            "visible_reasoning_chars": sum(r["visible_chars"] for r in responses),
            "final_marker_seen": "CG_AUDIT_DONE" in stdout,
            "tool_result_marker_seen": any("CG_AUDIT_TOOL_OK" in json.dumps(m) for m in tool_messages),
            "total_usage": trace.get("total_usage")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folders = [args.input] if (args.input / "trace.json").exists() else sorted({p.parent for p in args.input.rglob("trace.json")})
    result = [analyze_trial(folder) for folder in folders]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Analyzed {len(result)} saved trials -> {args.output}")


if __name__ == "__main__":
    main()
