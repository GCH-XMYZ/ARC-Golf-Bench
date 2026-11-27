import csv
from pathlib import Path
import tempfile
import unittest

from analysis.diagnose_failures import audit, classify


class TestFailureDiagnosis(unittest.TestCase):
    def test_cli_error_shapes(self):
        self.assertEqual(classify("Incomplete response returned, reason: max_output_tokens"),
                         "per_call_output_limit")
        self.assertEqual(classify("Claude's response exceeded the 128000 output token maximum"),
                         "per_call_output_limit")
        self.assertEqual(classify("您的账户已达到速率限制"), "account_rate_limit")
        self.assertEqual(classify("Request timed out"), "request_timeout")
        self.assertEqual(classify(""), "unclassified")

    def test_missing_logs_and_task_cap_stay_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "pure_data"
            data.mkdir()
            fields = ["setting", "agent_crashed", "source_dir", "task",
                      "run_idx", "output_cap_reached", "completion_tokens"]
            with (data / "runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for cap in ("False", "True"):
                    writer.writerow(dict(zip(fields, ["Co_GLM", "True", "missing",
                                                       "1", "1", cap, "128000"])))
            result = audit(data, root)
            self.assertEqual(result["failure_counts"]["Co_GLM"],
                             {"unclassified": 1, "task_output_cap": 1})
            self.assertFalse(result["failures"][0]["logs_available"])
