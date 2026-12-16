import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("local_agent_workflow", ROOT / "scripts/local_agent_workflow.py")
WORKFLOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKFLOW)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runner(root):
    value = object.__new__(WORKFLOW.Workflow)
    value.args = argparse.Namespace(work_dir=root / "private", output=root / "evidence", package=root / "package")
    value.args.work_dir.mkdir()
    value.args.output.mkdir()
    value.events = []
    value.event_lock = threading.Lock()
    value.command_index = 0
    value.env = os.environ.copy()
    value.sdk = SimpleNamespace(digest=digest)
    value.process_ids = set()
    value.report = {"inputs": {"installed_binary": "a" * 64}}
    value.model = {"sha256": "b" * 64}
    return value


class DownloadTests(unittest.TestCase):
    def test_resume_requires_the_observed_offset_without_a_fallback(self):
        resumed = "resuming model download: source https://example/model, starting at 1048576 bytes\n"
        WORKFLOW.verify_resume(resumed + "ready: /cache/model.gguf\n", 1048576)
        invalid = ["", resumed.replace("1048576", "0"), resumed + resumed,
                   resumed + "downloading model: source https://example/model, starting at 0 bytes\n"]
        for log in invalid:
            with self.subTest(log=log), self.assertRaises(ValueError):
                WORKFLOW.verify_resume(log, 1048576)

    def test_replay_must_be_positive_and_restored(self):
        record = {"claim": {"session": {"reuse_class": "restore-replay", "replayed_tokens": 4}}}
        WORKFLOW.require_replay(record)
        for count in (0, -1, True, "4"):
            record["claim"]["session"]["replayed_tokens"] = count
            with self.subTest(count=count), self.assertRaises(ValueError):
                WORKFLOW.require_replay(record)
        record["claim"]["session"] = {"reuse_class": "cold", "replayed_tokens": 4}
        with self.assertRaises(ValueError):
            WORKFLOW.require_replay(record)

    def test_install_requires_native_runtime_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            target = WORKFLOW.native_target()
            (path / "archive-target").write_text(target + "\n")
            package = {"package": "runtime", "target": target, "backend": "cuda"}
            (path / "package-info.json").write_text(json.dumps(package))
            self.assertEqual(WORKFLOW.check_package(path, "cuda"), target)
            for field, value in (("package", "evidence"), ("target", "different"), ("backend", "metal")):
                (path / "package-info.json").write_text(json.dumps({**package, field: value}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    WORKFLOW.check_package(path, "cuda")

    def test_build_provenance_cannot_be_unknown_dirty_or_wrong_backend(self):
        build = {"target": WORKFLOW.native_target(), "features": "cuda", "source_tree_dirty": False,
                 "source_commit": "history", "source_tree_sha256": "a" * 64}
        self.assertNotIn("source_commit", WORKFLOW.checked_build(build, "cuda"))
        for field, value in (("target", "different"), ("features", "cpu"),
                             ("source_commit", "unknown"), ("source_tree_sha256", "unknown"),
                             ("source_tree_dirty", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                WORKFLOW.checked_build({**build, field: value}, "cuda")


class SessionEvidenceTests(unittest.TestCase):
    def test_client_uses_the_server_batch_size_as_its_choice_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            workflow.port = 1234
            workflow.binary = Path(directory) / "leone"
            workflow.sdk.run_workflow = mock.Mock(side_effect=ConnectionError)
            for size in (1, 4):
                workflow.args.batch_size = size
                with self.assertRaises(ConnectionError):
                    workflow.initial_client()
                arguments = workflow.sdk.run_workflow.call_args.args[0]
                self.assertEqual(arguments.max_choices, size)

    def test_session_evidence_binds_identity_state_and_persistence(self):
        info = {"schema_version": 1, "session_id": "parent", "state": "persisted", "persistence": "referenced"}
        WORKFLOW.require_session(info, "parent", "persisted", "referenced")
        for field, value in (("session_id", "child"), ("state", "resident"), ("persistence", "absent")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                WORKFLOW.require_session({**info, field: value}, "parent", "persisted", "referenced")

    def test_each_restart_binds_a_new_process_to_binary_and_model(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            identity = {"executable_sha256": "a" * 64, "model_sha256": "b" * 64, "process_instance_id": "first"}
            workflow.check_server_identity(identity)
            workflow.check_server_identity({**identity, "process_instance_id": "second"})
            for change in ({}, {"executable_sha256": "c" * 64}, {"model_sha256": "c" * 64}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    workflow.check_server_identity({**identity, **change})

    def test_checkpoint_identity_rejects_missing_or_ambiguous_references(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            refs = workflow.args.work_dir / "sessions/refs"
            refs.mkdir(parents=True)
            reference = {"session_id": "parent", "blob_sha256": "c" * 64}
            with self.assertRaises(ValueError):
                workflow.checkpoint_identity("parent")
            (refs / "one.json").write_text(json.dumps(reference))
            self.assertEqual(workflow.checkpoint_identity("parent"), "c" * 64)
            workflow.check_recovered_checkpoint("parent", "c" * 64)
            with self.assertRaisesRegex(ValueError, "changed the last committed checkpoint"):
                workflow.check_recovered_checkpoint("parent", "d" * 64)
            (refs / "two.json").write_text(json.dumps(reference))
            with self.assertRaises(ValueError):
                workflow.checkpoint_identity("parent")

    def test_crash_probe_requires_an_active_lease_before_killing(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            workflow.port = 1234
            chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="1"))])
            stream = mock.MagicMock()
            stream.__enter__.return_value = [chunk]
            client = mock.MagicMock()
            client.chat.completions.create.return_value = stream
            workflow.sdk.make_client = mock.MagicMock()
            workflow.sdk.make_client.return_value.__enter__.return_value = client
            workflow.inspect = mock.Mock(side_effect=ValueError("session already completed"))
            with mock.patch.object(WORKFLOW, "stop_group") as stop, self.assertRaises(ValueError):
                workflow.crash_active_session(mock.Mock(), [])
            stop.assert_not_called()


class FailureEvidenceTests(unittest.TestCase):
    def test_concurrent_verifiers_keep_separate_complete_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(
                    lambda index: workflow.run("verify", [sys.executable, "-c", f"print({index})"]),
                    range(4),
                ))
            self.assertEqual(results, [f"{index}\n" for index in range(4)])
            events = [json.loads(line) for line in (workflow.args.output / "events.jsonl").read_text().splitlines()]
            exited = [event for event in events if event["status"] == "exited"]
            self.assertEqual(len({event["log"] for event in exited}), 4)
            for event in exited:
                self.assertEqual(digest(workflow.args.output / event["log"]), event["log_sha256"])

    def test_failed_command_keeps_its_log_exit_status_and_redacts_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            command = [sys.executable, "-c", "import sys; print(sys.argv[1]); sys.exit(7)",
                       str(workflow.args.work_dir / "model.gguf")]
            with self.assertRaisesRegex(ValueError, "status 7"):
                workflow.run("failed", command)
            exited = workflow.events[-1]
            self.assertEqual(exited["returncode"], 7)
            log = workflow.args.output / exited["log"]
            self.assertEqual(log.read_text().strip(), "<work>/model.gguf")
            self.assertEqual(digest(log), exited["log_sha256"])

    def test_timeout_reaps_the_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            workflow = runner(Path(directory))
            marker = workflow.args.work_dir / "orphan-ran"
            child = "import pathlib,sys,time; time.sleep(1); pathlib.Path(sys.argv[1]).touch()"
            parent = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); time.sleep(10)"
            with self.assertRaises(subprocess.TimeoutExpired):
                workflow.run("timeout", [sys.executable, "-c", parent, child, str(marker)], timeout=0.2)
            time.sleep(1.1)
            self.assertFalse(marker.exists())
            self.assertIn(workflow.events[-1]["returncode"], (-signal.SIGTERM, -signal.SIGKILL))

    def test_group_exit_during_escalation_still_reaps_the_child(self):
        process = mock.Mock(pid=123)
        process.wait.side_effect = [subprocess.TimeoutExpired("child", 5), 0]
        with mock.patch.object(WORKFLOW.os, "killpg", side_effect=[None, ProcessLookupError()]):
            WORKFLOW.stop_group(process)
        self.assertEqual(process.wait.call_count, 2)

    def test_setup_failure_writes_a_failed_record_without_native_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = argparse.Namespace(output=root / "output", work_dir=root / "work", package=root / "package")
            with mock.patch.object(WORKFLOW, "Workflow", side_effect=ModuleNotFoundError("openai")):
                self.assertEqual(WORKFLOW.run(args), 1)
            report = json.loads((args.output / "workflow.json").read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(report["events"], [])
            self.assertIn("ModuleNotFoundError", report["failure"])

    def test_completed_stages_survive_a_later_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workflow = runner(root)
            workflow.step("prepared", lambda: {"partial_bytes": 42})
            with self.assertRaisesRegex(ValueError, "rejected"):
                workflow.step("resume", lambda: (_ for _ in ()).throw(ValueError("rejected")))
            events = [json.loads(line) for line in (workflow.args.output / "events.jsonl").read_text().splitlines()]
            self.assertEqual(events[1]["result"], {"partial_bytes": 42})
            self.assertEqual(events[-1], {"stage": "resume", "status": "failed", "error": "ValueError: rejected"})


if __name__ == "__main__":
    unittest.main()
