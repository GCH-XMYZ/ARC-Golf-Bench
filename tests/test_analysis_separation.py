"""Verify the runtime/analysis boundary and offline reconstruction of raw records."""
import ast
import json
from pathlib import Path
import tempfile
import unittest

from analysis.traces import analyze_trial


ROOT = Path(__file__).resolve().parents[1]


class TestLayerBoundary(unittest.TestCase):
    def test_production_and_collectors_do_not_import_analysis(self):
        for directory in (ROOT/"cgbench", ROOT/"tools"/"audit"):
            for path in directory.glob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                        [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])
                    for name in names:
                        self.assertNotEqual(name.split(".")[0], "analysis", str(path))
                        if directory.name == "cgbench":
                            self.assertNotIn(name.split(".")[0], ("tools", "tests"), str(path))

    def test_offline_analysis_has_no_network_or_process_clients(self):
        forbidden = {"httpx", "aiohttp", "requests", "socket", "subprocess", "urllib"}
        for path in (ROOT/"analysis").glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])
                self.assertFalse(forbidden.intersection(name.split(".")[0] for name in names), str(path))


class TestOfflineTrace(unittest.TestCase):
    def test_message_indexes_avoid_counting_resubmitted_reasoning(self):
        from cgbench.recorder import TrialRecorder, make_message, make_reasoning_block
        rec = TrialRecorder(framework="codex", trial_id="offline")
        previous = None
        for index, text in enumerate(("中文", "next")):
            rec.begin_turn()
            messages = [{"role": "user", "content": "original task"}]
            if previous is not None:
                messages += [previous, {"role": "user", "content": "CONTEXT CHECKPOINT COMPACTION"}]
            rec.record_request({"model": "test", "messages": messages}, protocol="openai")
            response = make_message("assistant", [make_reasoning_block(text)])
            response["metadata"] = {"wire_observation": {"reported_reasoning_tokens": index+2,
                "complete": True, "reasoning_token_source": "provider_usage"}}
            rec.record_response(response)
            previous = response
        for event in rec.trace()["events"]:
            self.assertNotIn("reasoning", event)
            self.assertNotIn("context", event)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"trace.json").write_text(json.dumps(rec.trace()), encoding="utf-8")
            (folder/"messages.json").write_text(json.dumps(rec.messages()), encoding="utf-8")
            result = analyze_trial(folder)
        self.assertEqual(result["visible_reasoning_chars"], 6)
        self.assertEqual(result["reported_reasoning_tokens"], 5)
        self.assertEqual(result["local_compactions_inferred"], 1)


if __name__ == "__main__":
    unittest.main()
