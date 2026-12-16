"""Check the build identity that build-support/provenance.rs embeds in a binary."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "build-support" / "provenance.rs"
BUILD = ROOT / "crates" / "leone-cli" / "build.rs"
CARGO_CONFIG = ROOT / ".cargo" / "config.toml"
SOURCE_PATHS = ["Cargo.toml", "Cargo.lock", "crates", "fixtures", ".cargo",
                "rust-toolchain", "rust-toolchain.toml", "build-support"]
VARIABLES = ["LEONE_SOURCE_COMMIT", "LEONE_SOURCE_DIRTY", "LEONE_SOURCE_TREE_SHA256",
             "LEONE_BUILD_TARGET", "LEONE_BUILD_PROFILE", "LEONE_BUILD_FEATURES"]
WORKSPACE = """[workspace]
members = ["crates/app"]
resolver = "2"

[workspace.dependencies]
sha2 = "0.10.9"
"""
PACKAGE = """[package]
name = "fixture-app"
version = "0.1.0"
edition = "2021"
build = "build.rs"

[features]
metal = []

[build-dependencies]
sha2.workspace = true
"""


def main_source():
    fields = ", ".join(f'"{name}": "{{}}"' for name in VARIABLES).replace('"', '\\"')
    values = ", ".join(f'env!("{name}")' for name in VARIABLES)
    return f'fn main() {{\n    println!("{{{{{fields}}}}}", {values});\n}}\n'


def tree_digest(root, revision="HEAD"):
    """Recompute LEONE_SOURCE_TREE_SHA256 for a clean checkout from Git objects."""
    listing = git(root, "ls-tree", "-r", "-z", "--full-tree", revision, "--", *SOURCE_PATHS,
                  text=False)
    entries = []
    for record in filter(None, listing.split(b"\0")):
        meta, path = record.split(b"\t", 1)
        blob = git(root, "cat-file", "blob", meta.split()[2].decode(), text=False)
        entries.append((path, blob))
    entries.sort()
    digest = hashlib.sha256(struct.pack("<Q", len(entries)))
    for path, blob in entries:
        for part in (path, blob):
            digest.update(struct.pack("<Q", len(part)))
            digest.update(part)
    return digest.hexdigest()


def git(root, *arguments, text=True):
    command = ["git", "-c", "user.email=fixture", "-c", "user.name=fixture", *arguments]
    output = subprocess.run(command, cwd=root, check=True, capture_output=True).stdout
    return output.decode().strip() if text else output


class BuildProvenanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.scratch = Path(directory.name)
        self.root = self.scratch / "repo"
        self.target = self.scratch / "target"
        self.write_fixture(self.root)
        git(self.root, "init", "-q", "-b", "master")
        subprocess.run(["cargo", "+1.92", "generate-lockfile", "--offline", "--manifest-path",
                        str(self.root / "crates/app/Cargo.toml")], check=True, capture_output=True)
        self.commit("fixture")

    def write_fixture(self, root):
        app = root / "crates" / "app"
        (app / "src").mkdir(parents=True)
        (root / "build-support").mkdir()
        (root / ".cargo").mkdir()
        shutil.copy(HELPER, root / "build-support" / "provenance.rs")
        shutil.copy(CARGO_CONFIG, root / ".cargo" / "config.toml")
        (root / "Cargo.toml").write_text(WORKSPACE)
        (app / "Cargo.toml").write_text(PACKAGE)
        shutil.copy(BUILD, app / "build.rs")
        (app / "src" / "main.rs").write_text(main_source())

    def commit(self, message, root=None):
        git(root or self.root, "add", ".")
        git(root or self.root, "commit", "-qm", message)
        return git(root or self.root, "rev-parse", "HEAD")

    def build(self, root=None, features=None):
        """Build and run the fixture; return its identity and whether Cargo recompiled it."""
        root = root or self.root
        command = ["cargo", "+1.92", "build", "--offline", "--message-format=json", "--manifest-path",
                   str(root / "crates/app/Cargo.toml")]
        if features:
            command.extend(["--features", ",".join(features)])
        environment = dict(os.environ, CARGO_TARGET_DIR=str(self.target))
        completed = subprocess.run(command, cwd=root, env=environment, check=True, capture_output=True,
                                   text=True)
        output = subprocess.check_output([str(self.target / "debug" / "fixture-app")], text=True)
        messages = map(json.loads, completed.stdout.splitlines())
        artifact, = (m for m in messages if m["reason"] == "compiler-artifact"
                     and m["target"]["name"] == "fixture-app")
        return json.loads(output), not artifact["fresh"]

    def edit(self, root=None):
        source = (root or self.root) / "crates" / "app" / "src" / "main.rs"
        source.write_text(source.read_text() + "// edited\n")

    def assert_clean(self, identity, commit, root=None):
        self.assertEqual(identity["LEONE_SOURCE_COMMIT"], commit)
        self.assertEqual(identity["LEONE_SOURCE_DIRTY"], "false")
        self.assertEqual(identity["LEONE_SOURCE_TREE_SHA256"], tree_digest(root or self.root))

    def test_clean_build_reports_commit_tree_target_profile_and_features(self):
        identity, _ = self.build()
        self.assert_clean(identity, git(self.root, "rev-parse", "HEAD"))
        host = subprocess.check_output(["rustc", "+1.92", "-vV"], text=True)
        self.assertIn(f"host: {identity['LEONE_BUILD_TARGET']}", host)
        self.assertEqual(identity["LEONE_BUILD_PROFILE"], "debug")
        self.assertEqual(identity["LEONE_BUILD_FEATURES"], "none")
        identity, _ = self.build(features=["metal"])
        self.assertEqual(identity["LEONE_BUILD_FEATURES"], "metal")

    def test_edit_marks_dirty_and_commit_clears_it(self):
        clean, _ = self.build()
        self.edit()
        dirty, rebuilt = self.build()
        self.assertTrue(rebuilt)
        self.assertEqual(dirty["LEONE_SOURCE_DIRTY"], "true")
        self.assertNotEqual(dirty["LEONE_SOURCE_TREE_SHA256"], clean["LEONE_SOURCE_TREE_SHA256"])
        committed, _ = self.build_after_commit()
        self.assertNotEqual(committed["LEONE_SOURCE_COMMIT"], clean["LEONE_SOURCE_COMMIT"])

    def build_after_commit(self, root=None):
        """Commit an edit that the last build already saw, so only Git state changes."""
        commit = self.commit("changed", root)
        identity, rebuilt = self.build(root)
        self.assertTrue(rebuilt)
        self.assert_clean(identity, commit, root)
        return identity, rebuilt

    def test_commit_on_a_packed_branch_is_seen(self):
        git(self.root, "pack-refs", "--all")
        self.assertFalse((self.root / ".git" / "refs" / "heads" / "master").exists())
        self.edit()
        self.build()
        self.build_after_commit()

    def test_commit_on_a_detached_head_is_seen(self):
        git(self.root, "checkout", "-q", "--detach")
        self.edit()
        self.build()
        self.build_after_commit()

    def test_linked_worktree_reports_its_own_commit_with_a_shared_target(self):
        linked = self.scratch / "linked"
        git(self.root, "worktree", "add", "-q", "-b", "linked", str(linked))
        original_commit = git(self.root, "rev-parse", "HEAD")
        identity, _ = self.build()
        self.assert_clean(identity, original_commit)
        identity, _ = self.build(linked)
        self.assert_clean(identity, git(linked, "rev-parse", "HEAD"), linked)
        self.edit(linked)
        self.build(linked)
        self.build_after_commit(linked)
        identity, _ = self.build()
        self.assert_clean(identity, original_commit)

    def test_status_and_index_refresh_do_not_rebuild(self):
        self.build()
        git(self.root, "status", "--porcelain")
        git(self.root, "update-index", "--really-refresh")
        _, rebuilt = self.build()
        self.assertFalse(rebuilt)

    def test_ignored_source_makes_the_tree_unknown(self):
        (self.root / ".git" / "info" / "exclude").write_text("crates/app/src/ignored.rs\n")
        (self.root / "crates" / "app" / "src" / "ignored.rs").write_text("const X: u8 = 1;\n")
        identity, _ = self.build()
        self.assertEqual(identity["LEONE_SOURCE_DIRTY"], "true")
        self.assertEqual(identity["LEONE_SOURCE_TREE_SHA256"], "unknown")

    def test_source_archive_without_git_reports_unknown(self):
        archive = self.scratch / "archive"
        shutil.copytree(self.root, archive, ignore=shutil.ignore_patterns(".git"))
        identity, _ = self.build(archive)
        self.assertEqual(identity["LEONE_SOURCE_COMMIT"], "unknown")
        self.assertEqual(identity["LEONE_SOURCE_DIRTY"], "true")
        self.assertEqual(identity["LEONE_SOURCE_TREE_SHA256"], "unknown")

    def test_archive_inside_another_repository_reports_unknown(self):
        nested = self.root / "vendor" / "leone"
        shutil.copytree(self.root, nested, ignore=shutil.ignore_patterns(".git", "vendor"))
        identity, _ = self.build(nested)
        self.assertEqual(identity["LEONE_SOURCE_COMMIT"], "unknown")
        self.assertEqual(identity["LEONE_SOURCE_DIRTY"], "true")


if __name__ == "__main__":
    unittest.main()
