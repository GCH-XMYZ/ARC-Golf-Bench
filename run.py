#!/usr/bin/env python3
"""
Code Golf Benchmark — Agent Bridge Runner 2.2.0.

Runs Code Golf tasks through the self-hosted thin bridge proxy in Docker
(the only mode).  Three agent paths:

  ┌──────────────┐     ┌───────────────┐     ┌──────────────────┐
  │  Agent CLI    │────▶│  Bridge Proxy  │────▶│  Backend Model    │
  │  (claude-code │     │  (same-        │     │  (qwen-plus,      │
  │   / codex /   │◀────│   protocol)    │◀────│   deepseek, ...)  │
  │   custom)     │     └───────────────┘     └──────────────────┘
  └──────┬───────┘
         │
         ▼
  ┌──────────────────────────────────────────────┐
  │  Environment                                   │
  │  Docker container isolation (the only mode)     │
  └──────────────────────────────────────────────┘

The implementation lives in the ``cgbench`` package (config / dataset /
budget / progress / salvage / environments / runner / bridge_guard /
trial_log / wire / tracing / reporting / logging_utils / cli / main) —
this file is a thin entry point.

Usage:
    python run.py --max-output-tokens 3000000 --limit 3
    python run.py --agent codex --max-output-tokens 3000000 --all
    python run.py --agent custom --agent-cmd my-agent --max-output-tokens 3000000 --limit 3
    python run.py --max-output-tokens 3000000 --tasks 1,2,3
    python run.py --max-output-tokens 3000000 --difficulty medium --limit 10
    python run.py --max-output-tokens 3000000 --repeat 3 --limit 2
    python run.py --max-output-tokens 3000000 --prompt /path/to/custom_prompt.md --all

Requirements:
    pip install -r requirements.txt
    docker build -f Dockerfile.agent -t code-golf-agent:latest .
"""

from cgbench.main import main

if __name__ == "__main__":
    main()
