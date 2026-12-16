"""Check the local GGUF header record against its conversion source."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inspect_local_gguf", ROOT / "scripts/inspect-local-gguf.py")
INSPECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSPECT)


class LocalGgufHeaderTests(unittest.TestCase):
    def test_record_links_subject_and_source_hashes(self):
        record = json.loads((ROOT / "research/model_configs/qwen35-9b-q4-header.json").read_bytes())
        source = ROOT / record["artifact"]["conversion_manifest_path"]
        subject = json.loads(source.read_bytes())["subject_model"]
        self.assertEqual(record["artifact"]["sha256"], subject["sha256"])
        self.assertEqual(record["artifact"]["size_bytes"], subject["bytes"])
        self.assertEqual(record["artifact"]["conversion_manifest_sha256"],
                         hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(len(record["tensors"]), record["tensor_count"])
        spans = sorted((tensor["file_offset"], tensor["file_offset"] + tensor["bytes"])
                       for tensor in record["tensors"])
        self.assertGreaterEqual(spans[0][0], record["header_bytes"])
        self.assertLessEqual(spans[-1][1], record["artifact"]["size_bytes"])
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])))

    def test_truncated_artifact_is_rejected_before_hashing(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            model = base / "model.gguf"
            manifest = base / "source.json"
            model.write_bytes(b"short")
            manifest.write_text(json.dumps({"subject_model": {"name": "model.gguf", "bytes": 8,
                                                             "sha256": hashlib.sha256(b"expected").hexdigest()}}))
            with self.assertRaisesRegex(ValueError, "name or size differs"):
                INSPECT.artifact_identity(model, manifest)


if __name__ == "__main__":
    unittest.main()
