#!/usr/bin/env python3
"""Minimal custom agent — the reference example for `--agent custom`.

The benchmark's `--agent custom` mode treats your binary as a BLACK BOX
— there is no benchmark-specific API you must implement.  The contract
is exactly three things:

  1. Your binary receives the task instruction as its LAST positional
     argument (the runner appends it).
  2. Your API calls are routed through the bridge via environment
     variables, depending on `--agent-protocol`:
         openai-responses → OPENAI_BASE_URL + OPENAI_API_KEY
         anthropic → ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN
     Point your HTTP client at those, and every call is forwarded
     as-is (same protocol) to the configured backend model.
  3. Your solution must land in `workdir/Final.py` (the harness hooks
     verify/salvage exactly this file).

This example is the smallest possible agent: read the instruction, make
ONE Responses call through the bridge, and write a trivial
workdir/Final.py.  A real agent would loop Thought → Action →
Observation, but the wiring shown here — env vars → bridge → backend —
is the entire integration surface.

Run (Docker mode) — pre-installed in the repo image
(Dockerfile.agent COPYs this file to /usr/local/bin/minimal-agent):
    docker build -f Dockerfile.agent -t code-golf-agent:latest .
    python run.py --agent custom --agent-cmd minimal-agent \
        --agent-protocol openai-responses --max-output-tokens 3000000 --limit 3
"""

import json
import os
import sys
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("CG_MODEL", "qwen-plus")

if not BASE_URL:
    print("minimal-agent: OPENAI_BASE_URL not set (bridge env missing)",
          file=sys.stderr)
    sys.exit(1)


def respond(instruction):
    """One Responses call; errors and incomplete output are never answers."""
    req = urllib.request.Request(
        BASE_URL + "/responses",
        data=json.dumps({
            "model": MODEL,
            "instructions": "Solve the Code Golf task. Reply only with Python source defining p(grid).",
            "input": instruction,
            "max_output_tokens": 128000,
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = json.loads(resp.read())
    if payload.get('status') != 'completed':
        raise RuntimeError('Responses did not complete: '+str(payload.get('error') or payload.get('incomplete_details')))
    text=''.join(part.get('text','') for item in payload.get('output',[]) if item.get('type')=='message'
                 for part in item.get('content',[]) if part.get('type')=='output_text')
    if not text:raise RuntimeError('Responses returned no output text')
    return text


def main():
    # The task instruction is the last positional argument.
    instruction = sys.argv[-1]
    os.makedirs("workdir", exist_ok=True)

    reply = respond(instruction)

    with open("workdir/Final.py", "w", encoding="utf-8") as f:
        f.write(reply)
    print("minimal-agent: wrote workdir/Final.py")


if __name__ == "__main__":
    main()
