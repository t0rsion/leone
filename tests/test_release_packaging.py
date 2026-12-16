"""Test the packaging helpers that write the runtime archive and its manifest."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


WRITE_MANIFEST = load("write_manifest", ROOT / "packaging/write-manifest.py")
MAKE_ARCHIVE = load("make_archive", ROOT / "packaging/make-archive.py")


class ReleasePackagingTests(unittest.TestCase):
    def test_manifest_writer_includes_nested_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "fixture"
            root.mkdir()
            (root / "payload.txt").write_text("payload\n", encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub/MANIFEST.sha256").write_text("nested\n", encoding="utf-8")
            output = root / "MANIFEST.sha256"
            WRITE_MANIFEST.write_manifest(root, output)
            rows = output.read_text(encoding="utf-8").splitlines()
            self.assertTrue(any(row.endswith("./sub/MANIFEST.sha256") for row in rows))
            self.assertFalse(any(row.endswith("./MANIFEST.sha256") for row in rows))

    def test_manifest_writer_rejects_symlink_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root = directory / "fixture"
            root.mkdir()
            outside = directory / "outside.txt"
            outside.write_text("private\n", encoding="utf-8")
            (root / "payload.txt").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                WRITE_MANIFEST.write_manifest(root, root / "MANIFEST.sha256")

    def test_archive_writer_rejects_symlink_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            root = directory / "fixture"
            root.mkdir()
            outside = directory / "outside.txt"
            outside.write_text("private\n", encoding="utf-8")
            (root / "payload.txt").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                MAKE_ARCHIVE.write_archive(
                    directory, "fixture", directory / "fixture.tar.gz", 0
                )


if __name__ == "__main__":
    unittest.main()
