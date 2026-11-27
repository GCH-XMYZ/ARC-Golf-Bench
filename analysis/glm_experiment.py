"""Offline summary of GLM experiment artifacts."""
import json
import argparse
from pathlib import Path

def summarize(group):
    """Read small trace/hook artifacts, never the full transcript."""
    from collections import Counter
    from analysis.diagnose_failures import _tail, classify
    stops, caps, failures = Counter(), Counter(), []
    for path in group.rglob("trace.json"):
        trace = json.loads(path.read_text(encoding="utf-8"))
        for event in trace.get("events", []):
            if event.get("action") == "response":
                stops[event.get("stop_reason") or "unknown"] += 1
            elif event.get("action") == "request":
                cap = (event.get("params") or {}).get("max_tokens")
                if cap is not None:
                    caps[cap] += 1
    for path in group.rglob("hook_result.json"):
        hook = json.loads(path.read_text(encoding="utf-8"))
        if hook.get("agent_crashed"):
            failures.append(dict(task=str(path.parent.relative_to(group)),
                                 exit_code=hook.get("agent_exit_code"),
                                 reason=classify(_tail(path.parent / "agent_stdout.txt")
                                                 + _tail(path.parent / "agent_stderr.txt"))))
    summaries = sorted(group.glob("summary_*.json"))
    result = json.loads(summaries[-1].read_text(encoding="utf-8")) if summaries else {}
    return dict(benchmark_summary_available=bool(result),
                request_cap_counts=dict(caps), response_stop_reasons=dict(stops),
                cli_failures=failures, token_usage=result.get("token_usage"),
                passed=result.get("passed"), failed=result.get("failed"),
                error=result.get("error"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = json.loads((args.input/"groups.json").read_text(encoding="utf-8"))
    result = [{**group, **summarize(Path(group["output_dir"]))} for group in groups]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Analyzed {len(result)} saved groups -> {args.output}")


if __name__ == "__main__":
    main()
