"""Analyze saved Anthropic SSE from output-cap experiments, without API calls."""
import argparse
import json
from pathlib import Path

from cgbench.recorder import AnthropicStreamAggregator


class Observation:
    def __init__(self):
        self.aggregator = AnthropicStreamAggregator()
        self.terminal_seen = False
        self.error = None
        self.events = 0
        self.reported_input_tokens = None
        self.reported_output_tokens = None

    def feed(self, line):
        # No event-count cutoff: a 128K response can exceed 128K SSE events.
        if not line.startswith("data:"):
            return
        try:
            event = json.loads(line[5:].strip())
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        self.events += 1
        for usage in (event.get("usage") or {}, (event.get("message") or {}).get("usage") or {}):
            if isinstance(usage.get("input_tokens"), int):
                self.reported_input_tokens = usage["input_tokens"]
            if isinstance(usage.get("output_tokens"), int):
                self.reported_output_tokens = usage["output_tokens"]
        if event.get("error"):
            self.error = event["error"]
        if event.get("type") == "message_stop":
            self.terminal_seen = True
        self.aggregator.on_event(event)

    def result(self):
        agg = self.aggregator
        parts = agg.message()["content"]
        reasoning_chars = sum(len(p.get("reasoning") or "") for p in parts
                              if p.get("type") == "reasoning")
        text_chars = sum(len(p.get("text") or "") for p in parts
                         if p.get("type") == "text")
        tool_calls = sum(p.get("type") == "tool_use" for p in parts)
        return dict(input_tokens=self.reported_input_tokens, output_tokens=self.reported_output_tokens,
                    usage_missing=self.reported_output_tokens is None,
                    stop_reason=agg.stop_reason, terminal_seen=self.terminal_seen,
                    events=self.events, stream_error=self.error,
                    reasoning_chars=reasoning_chars, text_chars=text_chars,
                    tool_calls=tool_calls,
                    normal_completion=(self.terminal_seen and not self.error
                                       and agg.stop_reason in ("end_turn", "tool_use")
                                       and bool(text_chars or tool_calls)))


def analyze_prefix(prefix):
    prefix = Path(prefix)
    observation = Observation()
    for line in prefix.with_suffix('.sse').read_text(encoding='utf-8').splitlines():
        observation.feed(line)
    path = prefix.with_suffix('.execution.json')
    if not path.exists():
        path = prefix.with_suffix('.result.json')
    execution = json.loads(path.read_text(encoding='utf-8'))
    result = {**execution, **observation.result()}
    result['normal_completion'] &= (execution.get('http_status') == 200
                                    and 'transport_error' not in execution)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = [analyze_prefix(p.with_suffix('')) for p in sorted(args.input.glob('*.sse'))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Analyzed {len(result)} saved responses -> {args.output}')


if __name__ == '__main__':
    main()
