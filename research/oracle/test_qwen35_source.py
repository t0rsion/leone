"""Check source pinning and whole-definition extraction without importing Torch."""

import ast
import hashlib
import tempfile
import unittest
from pathlib import Path

import qwen35_source as source


class SourceTests(unittest.TestCase):
    def test_selected_body_is_unchanged(self):
        text = "@decorate('x')\ndef chosen(value):\n    return value + 7\n\ndef unused():\n    return -1\n"
        tree = source.selected_module(text, ("chosen",))
        expected = ast.parse(text).body[0]
        self.assertEqual(ast.dump(tree.body[1]), ast.dump(expected))
        self.assertEqual(len(tree.body), 2)

    def test_missing_definition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "every required definition"):
            source.selected_module("def other():\n    return 0\n", ("chosen",))

    def test_cache_hash_is_checked(self):
        data = b"def chosen():\n    return 7\n"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / (digest + ".py")
            path.write_bytes(data)
            spec = {"sha256": digest, "url": "https://fixture.invalid/source.py"}
            self.assertEqual(source.verified_source(spec, Path(directory)), data.decode())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                source.verified_source(spec, Path(directory))

    def test_cached_source_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            digest = "0" * 64
            (Path(directory) / (digest + ".py")).write_bytes(b"x" * (source.SOURCE_LIMIT + 1))
            with self.assertRaisesRegex(ValueError, "byte limit"):
                source.verified_source({"sha256": digest}, Path(directory))

    def test_registry_rejects_non_eager_dispatch(self):
        sentinel = object()
        self.assertIs(source.EagerAttention.get_interface("eager", sentinel), sentinel)
        with self.assertRaises(ValueError):
            source.EagerAttention.get_interface("sdpa", sentinel)


if __name__ == "__main__":
    unittest.main()
