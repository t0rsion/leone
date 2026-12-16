"""Check bounded safetensors ranges and BF16 tensor span validation."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/inspect-safetensors-header.py"
SPEC = importlib.util.spec_from_file_location("inspect_safetensors_header", SCRIPT)
INSPECT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = INSPECT
SPEC.loader.exec_module(INSPECT)


class Response:
    def __init__(self, body, status, content_range):
        self.body = body
        self.status = status
        self.headers = {"Content-Range": content_range, "Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, count):
        return self.body[:count]


class SafetensorsHeaderTests(unittest.TestCase):
    def setUp(self):
        self.fields = {
            "first": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "second": {"dtype": "BF16", "shape": [3], "data_offsets": [8, 14]},
        }

    def test_header_covers_exact_payload(self):
        header = json.dumps(self.fields).encode()
        length = struct.pack("<Q", len(header))
        total = len(length) + len(header) + 14
        calls = []

        def opener(request, timeout):
            calls.append(request.headers["Range"])
            if len(calls) == 1:
                return Response(length, 206, f"bytes 0-7/{total}")
            return Response(header, 206, f"bytes 8-{7 + len(header)}/{total}")

        result = INSPECT.inspect({"url": "https://example.test/model.safetensors", "size_bytes": total}, opener)
        self.assertEqual(result["tensor_count"], 2)
        self.assertEqual(result["payload_bytes"], 14)
        self.assertEqual(result["tensor_dtype_counts"], {"BF16": 2})
        self.assertEqual(calls, ["bytes=0-7", f"bytes=8-{7 + len(header)}"])

    def test_wrong_response_range_is_rejected(self):
        def opener(_request, timeout):
            return Response(b"abcdefgh", 200, "bytes 0-7/100")

        with self.assertRaisesRegex(ValueError, "exact bounded range"):
            INSPECT.read_range("https://example.test/model", 0, 8, 100, opener)

    def test_gap_overlap_and_wrong_dtype_are_rejected(self):
        for offsets in ([9, 15], [7, 13]):
            with self.subTest(offsets=offsets):
                self.fields["second"]["data_offsets"] = offsets
                with self.assertRaises(ValueError):
                    INSPECT.tensor_records(json.dumps(self.fields).encode(), 15)
        self.fields["second"]["data_offsets"] = [8, 14]
        self.fields["second"]["dtype"] = "F16"
        with self.assertRaisesRegex(ValueError, "requires BF16"):
            INSPECT.tensor_records(json.dumps(self.fields).encode(), 14)


if __name__ == "__main__":
    unittest.main()
