"""Adversarial extraction contracts: no vendor API required."""
import json
import tempfile
import unittest
from pathlib import Path

from analysis.cot import extract_trial, split_message
from cgbench.recorder import OpenAIResponsesStreamAggregator, AnthropicStreamAggregator


def item(key, text, summary=False):
    return {"type": "reasoning", "id": key,
            "summary" if summary else "content": [
                {"type": "summary_text" if summary else "reasoning_text", "text": text}]}


class TestCotExtraction(unittest.TestCase):
    def test_raw_item_does_not_hide_separate_summary_item(self):
        agg = OpenAIResponsesStreamAggregator()
        agg.on_nonstream({"output": [item("a", "RAW"), item("b", "SUMMARY", True)]})
        msg = agg.message()
        self.assertEqual(msg["content"][0]["reasoning"], "RAWSUMMARY")
        self.assertEqual(msg["metadata"]["reasoning_text_channel"], "mixed")
        self.assertEqual([s["text"] for s in split_message(msg)["reasoning"]], ["RAW", "SUMMARY"])

    def test_part_and_item_indices_override_arrival_order(self):
        agg = OpenAIResponsesStreamAggregator()
        for key, output, part, text in [("b", 1, 0, "C"), ("a", 0, 1, "B"), ("a", 0, 0, "A")]:
            agg.on_chunk({"type": "response.reasoning_text.delta", "item_id": key,
                          "output_index": output, "content_index": part, "delta": text})
        self.assertEqual(agg.message()["content"][0]["reasoning"], "ABC")

    def test_idless_terminal_items_remain_separate(self):
        agg = OpenAIResponsesStreamAggregator()
        a, b = item("a", "A"), item("b", "B")
        del a["id"], b["id"]
        agg.on_chunk({"type": "response.completed", "response": {"output": [a, b]}})
        self.assertEqual(agg.message()["content"][0]["reasoning"], "AB")
        self.assertEqual(len(agg.message()["metadata"]["reasoning_items"]), 2)

    def test_done_and_terminal_replace_prefix_without_duplication(self):
        agg = OpenAIResponsesStreamAggregator()
        agg.on_chunk({"type": "response.reasoning_text.delta", "item_id": "a", "delta": "前"})
        agg.on_chunk({"type": "response.reasoning_text.done", "item_id": "a", "text": "前后🙂\r\n"})
        agg.on_chunk({"type": "response.completed", "response": {"output": [item("a", "前后🙂\r\n")]}})
        self.assertEqual(agg.message()["content"][0]["reasoning"], "前后🙂\r\n")

    def test_same_item_raw_and_summary_are_not_concatenated(self):
        agg = OpenAIResponsesStreamAggregator()
        value = item("a", "RAW"); value["summary"] = [{"type": "summary_text", "text": "SUM"}]
        agg.on_nonstream({"output": [value]})
        split = split_message(agg.message())
        self.assertEqual(split["reasoning"][0]["text"], "RAW")
        self.assertEqual(split["reasoning"][0]["channels"]["reasoning_summary_text"], "SUM")

    def test_old_items_recover_summary_missing_from_convenience_block(self):
        msg = {"content": [{"type": "reasoning", "reasoning": "RAW"}],
               "metadata": {"reasoning_items": [item("a", "RAW"), item("b", "SUM", True)]}}
        self.assertEqual([s["text"] for s in split_message(msg)["reasoning"]], ["RAW", "SUM"])

    def test_redaction_and_output_with_reasoning_keywords_are_separate(self):
        agg = AnthropicStreamAggregator()
        agg.on_nonstream({"content": [
            {"type": "thinking", "thinking": "COT", "signature": "sig"},
            {"type": "redacted_thinking", "data": "SECRET"},
            {"type": "text", "text": "thinking COT answer"},
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "echo COT"}}]})
        split = split_message(agg.message())
        self.assertEqual([s["text"] for s in split["reasoning"]], ["COT"])
        self.assertEqual(split["opaque_reasoning"][0]["data"], "SECRET")
        self.assertEqual(split["answer"][0]["text"], "thinking COT answer")
        self.assertEqual(split["tool_calls"][0]["input"], {"command": "echo COT"})
        self.assertEqual(split["signatures"][0]["signature"], "sig")

    def test_history_is_excluded_and_bad_indices_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            msg = {"role": "assistant", "content": [{"type": "reasoning", "reasoning": "ONCE"}],
                   "metadata": {"wire_observation": {"complete": True}}}
            (root / "messages.json").write_text(json.dumps([msg, msg]), encoding="utf-8")
            (root / "trace.json").write_text(json.dumps({"events": [
                {"action": "request", "request_message_range": [0, 1]},
                {"action": "response", "response_message_index": 1, "stop_reason": "max_output_tokens"},
                {"action": "response", "response_message_index": 1},
                {"action": "response", "response_message_index": 99}]}), encoding="utf-8")
            result = extract_trial(root)
            self.assertEqual(len(result["responses"]), 1)
            self.assertFalse(result["responses"][0]["generation_complete"])
            self.assertIsNone(result["responses"][0]["reported_reasoning_tokens"])
            self.assertFalse(result["index_complete"])
            self.assertEqual(len(result["errors"]), 2)
