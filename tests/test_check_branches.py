import importlib.util
import json
import os
import sys
import tempfile
import tomllib
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

SPEC = importlib.util.spec_from_file_location(
    "check_branches", Path(__file__).resolve().parents[1] / "scripts/check-branches.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def claim(receipt_id, count, prompt_tokens=0, **session):
    return {
        "receipt_id": receipt_id,
        "generated_tokens": count,
        "prompt_tokens": prompt_tokens,
        "session": session,
    }


class BranchReplayTests(unittest.TestCase):
    def test_packaged_example_matches_the_registry(self):
        root = Path(__file__).resolve().parents[1]
        example = json.loads((root / "packaging/compatibility.json").read_text())["branching"]
        models = tomllib.loads((root / "crates/leone-cli/assets/models.toml").read_text())
        model = next(row for row in models["models"] if row["id"] == example["model_id"])
        self.assertEqual(example["model_sha256"], model["sha256"])
        self.assertIn(model["id"], (root / "packaging/README.md").read_text())

    def test_default_binary_finds_installed_archive_layout(self):
        with tempfile.TemporaryDirectory() as parent:
            prefix = Path(parent)
            binary = prefix / "bin" / "leone"
            binary.parent.mkdir()
            binary.write_text("binary", encoding="utf-8")
            script = prefix / "share" / "leone" / "tools" / "check-branches.py"
            with patch.object(CHECK, "__file__", str(script)):
                self.assertEqual(CHECK.resolve_binary(None), binary)

    def test_source_binary_precedes_path_binary(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            script = root / "repo" / "scripts" / "check-branches.py"
            target = root / "repo" / "target" / "release" / "leone"
            path_binary = root / "path" / "leone"
            script.parent.mkdir(parents=True)
            target.parent.mkdir(parents=True)
            path_binary.parent.mkdir()
            target.write_text("source", encoding="utf-8")
            path_binary.write_text("path", encoding="utf-8")
            with (
                patch.object(CHECK, "__file__", str(script)),
                patch.dict(CHECK.os.environ, {"PATH": str(path_binary.parent)}),
            ):
                self.assertEqual(CHECK.resolve_binary(None), target)

    def test_server_drains_stdout_and_ignores_inherited_plan(self):
        class Child:
            def __init__(self):
                self.stdout = iter(["Leone serves http://127.0.0.1:8080\n"] + ["x\n"] * 40_000)
                self.terminated = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.terminated = True

            def wait(self, timeout):
                return 0

        with tempfile.TemporaryDirectory() as parent:
            child = Child()
            args = SimpleNamespace(leone="leone", kv="f16", startup_timeout=1)
            with (
                patch.dict(CHECK.os.environ, {"LEONE_PLAN": "/tmp/stale-plan"}),
                patch.object(CHECK.subprocess, "Popen", return_value=child) as popen,
                CHECK.server(args, Path(parent) / "out", ["serve"], Path(parent) / "scratch") as base,
            ):
                self.assertEqual(base, "http://127.0.0.1:8080")
            self.assertTrue(child.terminated)
            self.assertNotIn("LEONE_PLAN", popen.call_args.kwargs["env"])

    def test_model_argument_distinguishes_registry_ids_and_local_files(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            local = root / "model.GGUF"
            local.touch()
            self.assertEqual(
                CHECK.model_command("qwen3.5:9b-atomicchat"),
                ["run", "qwen3.5:9b-atomicchat", "--serve"],
            )
            self.assertEqual(CHECK.model_command(str(local)), ["serve", "-m", str(local)])
            with patch.dict(CHECK.os.environ, {"HOME": str(root)}):
                self.assertEqual(
                    CHECK.model_command("~/model.GGUF"),
                    ["serve", "-m", str(local)],
                )
                self.assertEqual(CHECK.replay_model("~/model.GGUF"), str(local))
            shadow = root / "qwen3.5-9b"
            shadow.touch()
            previous = Path.cwd()
            os.chdir(root)
            try:
                self.assertEqual(
                    CHECK.model_command("qwen3.5-9b"),
                    ["serve", "-m", str(shadow)],
                )
                self.assertEqual(CHECK.replay_model("qwen3.5-9b"), str(shadow))
            finally:
                os.chdir(previous)
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                CHECK.model_command(str(root / "missing.gguf"))

    def test_collect_rejects_a_cancelled_branch_that_reached_the_budget(self):
        group = {
            i: claim(f"choice-{i}", 48, prompt_tokens=146, session_id=f"child-{i}")
            for i in range(5)
        }
        group[1]["cancelled"] = True
        args = SimpleNamespace(
            model="qwen3.5:9b-atomicchat", leone="leone", kv="f16", startup_timeout=1
        )
        with (
            tempfile.TemporaryDirectory() as parent,
            patch.object(CHECK, "server", return_value=nullcontext("base")),
            patch.object(CHECK, "choices", return_value=(group, [[]] * 5)),
            self.assertRaisesRegex(ValueError, "did not shorten"),
        ):
            CHECK.collect(args, Path(parent), Path(parent) / "scratch", "prompt")

    def test_collect_choice_rejects_content_after_terminal_event(self):
        with self.assertRaisesRegex(ValueError, "after terminal event"):
            CHECK.collect_choice(
                {},
                {"index": 0, "delta": {"content": "late"}, "finish_reason": None},
                [[] for _ in range(5)],
                {0: {}},
            )

    def test_failed_saved_check_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "saved" / "run"
            args = SimpleNamespace(keep=root, prompt_file=None)
            with (
                patch.object(CHECK, "collect", side_effect=RuntimeError("failed")),
                self.assertRaisesRegex(RuntimeError, "failed"),
            ):
                CHECK.check(args, root.parent, b"{}")
            self.assertFalse(root.exists())

    def test_startup_timeout_must_be_positive(self):
        for value in ("0", "inf", "nan"):
            with (
                self.subTest(value=value),
                patch.object(
                    sys, "argv", ["check-branches.py", "model", "--startup-timeout", value]
                ),
                self.assertRaisesRegex(SystemExit, "--startup-timeout must be positive"),
            ):
                CHECK.main()

    def test_registry_id_and_path_both_replay_all_responses(self):
        group = {
            i: claim(f"choice-{i}", 48, prompt_tokens=1, session_id=f"child-{i}")
            for i in range(5)
        }
        group[0]["model_sha256"] = "model-sha"
        group[1].update(cancelled=True, generated_tokens=4)
        records = [(item, "standalone") for item in group.values()]
        for index in (0, 2, 3, 4):
            records.extend([
                (claim(f"solo-{index}", 48), "standalone"),
                (claim(f"live-{index}", 12, reused_tokens=48), "session"),
                (claim(f"restored-{index}", 12, replayed_tokens=48), "checkpoint"),
            ])
        rows = [
            json.dumps({
                "receipt_id": item["receipt_id"],
                "prefix_source": source,
                "matched_tokens": item["generated_tokens"],
                "matched_digests": item["generated_tokens"],
            })
            for item, source in records
        ]
        responses = [{"state": "absent"}, *(
            {"leone_receipt": {"claim": item}} for item, _ in records[5:]
        )]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model"
            path.touch()
            model_id = "qwen3.5:9b-atomicchat"
            alias = "qwen3.5-9b"
            for model, serve in (
                (model_id, ["run", model_id, "--serve"]),
                (alias, ["run", alias, "--serve"]),
                (str(path), ["serve", "-m", str(path)]),
            ):
                with (
                    self.subTest(model=model),
                    patch.object(CHECK, "server", return_value=nullcontext("base")) as server,
                    patch.object(CHECK, "choices", return_value=(group, list("abcde"))) as choices,
                    patch.object(CHECK, "call", side_effect=responses) as requests,
                    patch.object(CHECK, "check_schedule"),
                    patch.object(CHECK, "compare"),
                    patch.object(
                        CHECK.subprocess, "check_output", return_value="\n".join(rows).encode()
                    ) as replay,
                    redirect_stdout(StringIO()),
                ):
                    args = SimpleNamespace(leone="leone", model=model, keep=None, prompt_file=None)
                    CHECK.check(args, root, b"{}")
                    scratch = server.call_args.args[-1]
                    self.assertFalse(scratch.exists())
                    self.assertEqual(server.call_args_list, [call(args, root, serve, scratch)] * 2)
                    self.assertEqual(choices.call_args.args[1]["model"], "leone")
                    for i, index in enumerate((0, 2, 3, 4)):
                        live = requests.call_args_list[3 * i + 2].args[1]
                        self.assertEqual(live["leone_session"], f"solo-{index}")
                        restored = requests.call_args_list[3 * i + 3].args[1]
                        self.assertEqual(restored["leone_session"], f"child-{index}")
                        self.assertEqual(restored["messages"][-1]["content"], "abcde"[index])
                    replay.assert_called_once()
                    self.assertEqual(
                        replay.call_args.args[0],
                        ["leone", "audit", "check", "-m", model, root / "receipts" / "audit"],
                    )
                    self.assertNotIn("LEONE_PLAN", replay.call_args.kwargs["env"])

    def test_saved_check_replays_after_removing_temporary_state(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            message = root / "prompt.txt"
            message.write_text("Hvilken by?\n", encoding="utf-8")
            args = SimpleNamespace(keep=root / "saved run", prompt_file=message)
            build = b'{"features":"metal"}\n'

            def collect(args, output, scratch, prompt):
                self.assertEqual(output, args.keep)
                self.assertEqual(prompt, "Hvilken by?\n")
                (scratch / "sessions").mkdir()
                (scratch / "response.key").touch()
                return scratch

            def replay(args, output, scratch):
                self.assertFalse(scratch.exists())
                self.assertEqual(list(output.iterdir()), [output / "build-info.json"])
                self.assertEqual((output / "build-info.json").read_bytes(), build)

            with (
                patch.object(CHECK, "collect", side_effect=collect) as run,
                patch.object(CHECK, "check_replay", side_effect=replay) as verify,
                redirect_stdout(StringIO()),
            ):
                CHECK.check(args, root, build)
                with self.assertRaises(FileExistsError):
                    CHECK.check(args, root, build)
                run.assert_called_once()
                verify.assert_called_once()
