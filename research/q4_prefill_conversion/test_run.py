"""Check the experiment's timing and identity rejection boundaries."""

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("q4_prefill_runner", Path(__file__).with_name("run.py"))
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)
CONFIG = json.loads(RUN.CONFIG.read_text())


def pair(round_index, baseline, candidate):
    return [{"mode": "micro", "workload": "matrix", "round": round_index, "role": role,
             "result": {"input_sha256": "same", "samples_us": samples}}
            for role, samples in [("baseline", baseline), ("candidate", candidate)]]


class ComparisonTests(unittest.TestCase):
    def test_uses_paired_process_medians(self):
        records = pair(0, [1, 10, 11], [1, 5, 100]) + pair(1, [2, 4, 100], [1, 2, 3])
        self.assertEqual(RUN.paired_ratios(records, "micro", "matrix", "samples_us", 2), [2, 2])

    def test_rejects_different_oracle_inputs(self):
        records = pair(0, [2], [1])
        records[1]["result"]["input_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            RUN.paired_ratios(records, "micro", "matrix", "samples_us", 1)

    def test_rejects_missing_pair_and_duplicate_round(self):
        for records in [pair(0, [2], [1])[:1], pair(0, [2], [1]) * 2]:
            with self.assertRaisesRegex(ValueError, "incomplete or duplicated"):
                RUN.paired_ratios(records, "micro", "matrix", "samples_us", 2)

    def test_rejects_identity_changes_between_matched_rounds(self):
        records = pair(0, [2], [1]) + pair(1, [2], [1])
        for record in records[2:]:
            record["result"]["input_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            RUN.paired_ratios(records, "micro", "matrix", "samples_us", 2)

    def test_two_percent_latency_regression_boundary(self):
        threshold = 1 / 1.02
        at_limit = RUN.gate(pair(0, [10], [10.2]), "micro", "matrix", "samples_us", threshold, 1)
        above_limit = RUN.gate(pair(0, [10], [10.21]), "micro", "matrix", "samples_us", threshold, 1)
        self.assertTrue(at_limit["passed"])
        self.assertFalse(above_limit["passed"])

    def test_rejects_invalid_timing_samples(self):
        for samples in [[], [0], [-1], [math.nan], [math.inf], [1, 2], [True], ["1"]]:
            with self.assertRaises(ValueError):
                RUN.validate_samples(samples, 1)

    def test_rejects_a_ring_smaller_than_the_declared_l2_multiple(self):
        observation = {"mode": "micro", "result": {
            "ring_bytes": 199, "oracle_passed": True,
            "samples_us": [1] * CONFIG["microbenchmark"]["event_repetitions"]}}
        with self.assertRaisesRegex(ValueError, "weight ring"):
            RUN.validate_observation(observation, CONFIG, {"l2_cache_bytes": 100})

    def test_rejects_a_failed_fp16_oracle(self):
        observation = {"mode": "micro", "result": {
            "ring_bytes": 200, "oracle_passed": False,
            "samples_us": [1] * CONFIG["microbenchmark"]["event_repetitions"]}}
        with self.assertRaisesRegex(ValueError, "FP16 oracle"):
            RUN.validate_observation(observation, CONFIG, {"l2_cache_bytes": 100})

    def test_timeout_byte_diagnostics_are_decoded_and_redacted(self):
        error = subprocess.TimeoutExpired(["probe"], 1, b"\xff /private/checkout", b"failure")
        evidence = RUN.failed_process(error, {"checkout": Path("/private/checkout")})
        self.assertEqual(evidence["stdout"], "\ufffd <checkout>")
        self.assertEqual(evidence["stderr"], "failure")

    def test_child_timeout_writes_linked_failed_receipts(self):
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            RUN.checked_process([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)
        failure = RUN.failed_process(caught.exception, {})
        inputs = {"builds": {}, "machine": {}, "geometry": 4,
                  "source_delta": {},
                  "config_sha256": "config", "runner_sha256": "runner", "model_sha256": "model"}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "observations.jsonl").write_text("")
            RUN.write_receipts(directory, inputs, [], [], failure)
            runtime = json.loads((directory / "runtime.json").read_text())
            quality = json.loads((directory / "quality.json").read_text())
        self.assertFalse(runtime["effect_gates_passed"])
        self.assertEqual(runtime["failure"]["error_type"], "TimeoutExpired")
        self.assertEqual(runtime["quality_id"], quality["id"])
        self.assertEqual(quality["runtime_id"], runtime["id"])

    def test_rejects_unrelated_source_changes(self):
        inputs = {"candidate": Path("candidate"), "builds": {
            role: {"build_info": {"source_commit": role}} for role in ["baseline", "candidate"]}}
        with patch.object(RUN, "output", return_value="crates/leone/src/runtime.rs"):
            with self.assertRaisesRegex(ValueError, "source delta"):
                RUN.source_delta(inputs, CONFIG)

    def test_rejects_changed_native_compiler_identity(self):
        identity = {field: "same" for field in CONFIG["comparison"]["equal_build_fields"]}
        builds = {role: {"build_info": dict(identity)} for role in ["baseline", "candidate"]}
        builds["candidate"]["build_info"]["native_tools_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "native_tools_sha256"):
            RUN.validate_build_pair(builds, CONFIG)


if __name__ == "__main__":
    unittest.main()
