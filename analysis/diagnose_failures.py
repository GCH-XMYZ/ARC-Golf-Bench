"""Audit pure_data/runs.csv using bounded reads of original CLI logs.

Usage: python -m analysis.diagnose_failures PATH/TO/pure_data --output audit.json
Reads the source_dir paths relative to pure_data's parent (or --source-root).
Does not load the potentially enormous messages.json transcripts.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def _tail(path: Path, limit: int = 16384) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def classify(text: str) -> str:
    if "max_output_tokens" in text or "output token maximum" in text:
        return "per_call_output_limit"
    if "速率限制" in text or "rate_limit_exceeded" in text:
        return "account_rate_limit"
    if "Request timed out" in text:
        return "request_timeout"
    return "unclassified"


def audit(data_dir: Path, source_root: Path) -> dict:
    totals = Counter()
    counts = defaultdict(Counter)
    failures = []
    with (data_dir / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            setting = row["setting"]
            totals[setting] += 1
            if row["agent_crashed"].lower() not in ("true", "1"):
                continue
            source = source_root / row["source_dir"]
            stdout = _tail(source / "agent_stdout.txt")
            stderr = _tail(source / "agent_stderr.txt")
            cap = row["output_cap_reached"].lower() in ("true", "1")
            reason = "task_output_cap" if cap else classify(stdout + "\n" + stderr)
            counts[setting][reason] += 1
            failures.append({
                "setting": setting, "task": row["task"],
                "run_idx": row["run_idx"], "source_dir": row["source_dir"],
                "reason": reason, "completion_tokens": row["completion_tokens"],
                "logs_available": any((source / n).is_file() for n in
                                      ("agent_stdout.txt", "agent_stderr.txt")),
            })
    return {"runs": dict(totals),
            "failure_counts": {s: dict(counts[s]) for s in totals},
            "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.data_dir, args.source_root or args.data_dir.parent)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("runs", "failure_counts")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
