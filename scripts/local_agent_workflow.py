#!/usr/bin/env python3
"""Check native installation, resumed download, and OpenAI client session recovery."""

import argparse
import contextlib
import csv
import datetime
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import threading
import time
import tomllib
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "crates/leone-cli/assets/models.toml"
CLIENT = ROOT / "scripts/check-openai-client.py"
PACKAGE_FILES = ("install.sh", "archive-target", "package-info.json", "environment.json", "bin/leone")


def load_client():
    requirements = (ROOT / "scripts/client-requirements.txt").read_text().splitlines()
    expected = next(line.split("==")[1] for line in requirements if line.startswith("openai=="))
    if importlib.metadata.version("openai") != expected:
        raise ValueError("install the pinned client from scripts/client-requirements.txt")
    spec = importlib.util.spec_from_file_location("frozen_openai_client", CLIENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")


def redact(text, args):
    paths = {str(args.work_dir): "<work>", str(args.package): "<package>",
             str(ROOT): "<source>", str(Path.home()): "<home>"}
    for path in sorted(paths, key=len, reverse=True):
        text = text.replace(path, paths[path])
    return text


def stop_group(process, force=False):
    try:
        os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def native_target():
    targets = {("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
               ("Darwin", "arm64"): "aarch64-apple-darwin"}
    return targets[(platform.system(), platform.machine())]


def selected_model(name):
    registry = tomllib.loads(REGISTRY.read_text())
    return next(model for model in registry["models"] if model["id"] == name)


def check_package(path, backend):
    target = (path / "archive-target").read_text()
    package = json.loads((path / "package-info.json").read_text())
    if target != native_target() + "\n" or package["backend"] != backend:
        raise ValueError("package target or backend does not match the native workflow")
    if package["package"] != "runtime" or package["target"] != native_target():
        raise ValueError("workflow requires an extracted native runtime package")
    return target.strip()


def checked_build(build, backend):
    if build["target"] != native_target() or backend not in build["features"].split(","):
        raise ValueError("installed binary target or features differ")
    unknown = "unknown" in (build["source_commit"], build["source_tree_sha256"])
    if unknown or build["source_tree_dirty"]:
        raise ValueError("native workflow requires known, clean build provenance")
    return {key: value for key, value in build.items()
            if key not in {"source_commit", "version"}}


def verify_resume(log, offset):
    offsets = re.findall(r"^resuming model download: .*starting at ([0-9]+) bytes$", log, re.M)
    if offsets != [str(offset)] or offset <= 0:
        raise ValueError("pull did not resume the observed partial download")
    if re.search(r"^downloading model:", log, re.M):
        raise ValueError("pull restarted from zero after the resume attempt")


def require_replay(record):
    session = record["claim"]["session"]
    replayed = session["replayed_tokens"]
    if session["reuse_class"] != "restore-replay" or type(replayed) is not int or replayed <= 0:
        raise ValueError("restarted session did not replay its persisted checkpoint")


def require_session(info, session_id, state, persistence):
    expected = {"schema_version": 1, "session_id": session_id,
                "state": state, "persistence": persistence}
    if info != expected:
        raise ValueError(f"session {session_id}: expected {expected}, received {info}")


class Workflow:
    def __init__(self, args, *, model=None):
        self.args = args
        self.sdk = load_client()
        self.binary = args.work_dir / "prefix/bin/leone"
        self.home = args.work_dir / "home"
        self.env = {**os.environ, "PREFIX": str(args.work_dir / "prefix"), "LEONE_HOME": str(self.home)}
        self.port = None
        self.events = []
        self.event_lock = threading.Lock()
        self.command_index = 0
        self.process_ids = set()
        self.model = selected_model(args.model) if model is None else model
        self.report = {
            "schema_version": "leone.local-agent-workflow.v1",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "client": {"name": "openai-python", "version": importlib.metadata.version("openai"),
                       "dependencies": dict(sorted((d.metadata["Name"], d.version)
                                                   for d in importlib.metadata.distributions()))},
            "runtime": {"backend": args.backend, "kv": "f16", "batch_size": args.batch_size,
                        "request_deadline": "server-default"},
            "quality": {"status": "unverified"},
            "limits": ["This workflow does not measure performance or general model quality.",
                       "Session inspection does not measure device buffer release.",
                       "Forget removes references and state; checkpoint blobs remain."],
        }

    def event(self, stage, status, **details):
        event = {"stage": stage, "status": status, **details}
        with self.event_lock:
            self.events.append(event)
            with (self.args.output / "events.jsonl").open("a") as output:
                output.write(json.dumps(event, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())

    def step(self, name, action):
        self.event(name, "started")
        try:
            result = action()
        except (Exception, KeyboardInterrupt) as error:
            self.event(name, "failed", error=redact(f"{type(error).__name__}: {error}", self.args))
            raise
        self.event(name, "passed", result=result)
        return result

    @contextlib.contextmanager
    def process(self, name, command, *, cwd=None):
        with self.event_lock:
            self.command_index += 1
            label = f"{self.command_index:03d}-{name}"
        raw = self.args.work_dir / f"{label}.log"
        self.event(name, "command", argv=[redact(str(arg), self.args) for arg in command],
                   cwd=redact(str(cwd), self.args) if cwd is not None else None)
        with raw.open("x") as output:
            process = subprocess.Popen(command, env=self.env, cwd=cwd, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                yield process, raw
            finally:
                try:
                    stop_group(process)
                finally:
                    output.flush()
                    log = redact(raw.read_text(errors="replace"), self.args)
                    artifact = self.args.output / f"{label}.log"
                    with artifact.open("x") as destination:
                        destination.write(log)
                    self.event(name, "exited", returncode=process.returncode,
                               log=artifact.name, log_sha256=self.sdk.digest(artifact))

    def run(self, name, command, timeout=60, *, cwd=None):
        with self.process(name, command, cwd=cwd) as (process, log):
            status = process.wait(timeout=timeout)
            if status != 0:
                raise ValueError(f"{name} exited with status {status}")
            return log.read_text()

    def identity(self):
        files = {"workflow": Path(__file__), "client": CLIENT, "registry": REGISTRY,
                 "client_requirements": ROOT / "scripts/client-requirements.txt"}
        files.update({f"package/{name}": self.args.package / name for name in PACKAGE_FILES})
        if self.binary.exists():
            files["installed_binary"] = self.binary
        return {name: self.sdk.digest(path) for name, path in files.items()}

    def install(self):
        before = self.identity()
        target = check_package(self.args.package, self.args.backend)
        self.run("install", ["sh", str(self.args.package / "install.sh")], cwd=self.args.work_dir)
        after = self.identity()
        if any(after[name] != value for name, value in before.items()):
            raise ValueError("package or workflow inputs changed during installation")
        if after["installed_binary"] != before["package/bin/leone"]:
            raise ValueError("installed binary differs from the package")
        build = json.loads(self.run("build-info", [str(self.binary), "--build-info"]))
        self.report["build"] = checked_build(build, self.args.backend)
        self.report["inputs"] = after
        return {"archive_target": target, "binary_sha256": after["installed_binary"]}

    def partial_download(self):
        command = [str(self.binary), "pull", self.args.model]
        with self.process("pull-interrupted", command) as (process, _):
            deadline = time.monotonic() + self.args.download_timeout
            while time.monotonic() < deadline:
                partials = list(self.home.rglob("*.gguf.part"))
                if len(partials) == 1 and partials[0].stat().st_size >= self.args.interrupt_bytes:
                    stop_group(process, force=True)
                    return partials[0]
                if process.poll() is not None:
                    raise ValueError("pull exited before an incomplete download was observed")
                time.sleep(0.02)
        raise TimeoutError("pull produced no resumable partial download before the timeout")

    def download(self):
        catalog = self.run("models", [str(self.binary), "models"])
        entry = "\t".join(self.model[key] for key in ("id", "artifact", "sha256"))
        if entry not in catalog.splitlines():
            raise ValueError("installed model registry differs from the workflow registry")
        partial = self.partial_download()
        offset = partial.stat().st_size
        partial_hash = self.sdk.digest(partial)
        if partial_hash == self.model["sha256"]:
            raise ValueError("download finished before interruption")
        identity = json.loads(Path(str(partial) + ".meta").read_text())
        if identity["sha256"] != self.model["sha256"]:
            raise ValueError("partial download identity differs from the registry")
        self.event("partial-download", "observed", bytes=offset, sha256=partial_hash, identity=identity)
        log = self.run("pull-resumed", [str(self.binary), "pull", self.args.model],
                       timeout=self.args.download_timeout)
        self.check_download(log, partial, offset)
        return {"model_id": self.args.model, "sha256": self.model["sha256"],
                "partial_bytes": offset, "resumed_without_restart": True}

    def check_download(self, log, partial, offset):
        verify_resume(log, offset)
        ready = [line.removeprefix("ready: ") for line in log.splitlines() if line.startswith("ready: ")]
        if len(ready) != 1:
            raise ValueError("pull did not identify one installed model")
        self.model_path = Path(ready[0]).resolve(strict=True)
        self.model_path.relative_to(self.home)
        if self.sdk.digest(self.model_path) != self.model["sha256"]:
            raise ValueError("downloaded model hash differs from the registry")
        if partial.exists() or Path(str(partial) + ".meta").exists():
            raise ValueError("successful pull retained partial download state")

    def get_json(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=2) as response:
            return json.loads(response.read(16 * 1024))

    @contextlib.contextmanager
    def server(self, label):
        with socket.socket() as socket_:
            socket_.bind(("127.0.0.1", 0))
            self.port = socket_.getsockname()[1]
        key = self.args.work_dir / "response.key"
        if not key.exists():
            key.write_bytes(os.urandom(32))
        command = [str(self.binary), "run", self.args.model, "--serve", "--bind", f"127.0.0.1:{self.port}",
                   "--backend", self.args.backend, "--kv", "f16", "--sessions", "8",
                   "--batch-size", str(self.args.batch_size), "--prefill-chunk", "128",
                   "--signing-key", str(key), "--receipt-dir", str(self.args.work_dir / "receipts"),
                   "--session-store", str(self.args.work_dir / "sessions")]
        with self.process(label, command) as (process, _):
            self.wait_ready(process)
            yield process

    def wait_ready(self, process):
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise ValueError("server exited before readiness")
            try:
                self.get_json("/health")
                identity = self.get_json("/debug/service-identity")
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.1)
                continue
            self.check_server_identity(identity)
            return
        raise TimeoutError("server did not become ready before the startup timeout")

    def check_server_identity(self, identity):
        if identity["executable_sha256"] != self.report["inputs"]["installed_binary"]:
            raise ValueError("ready server runs a different binary")
        if identity["model_sha256"] != self.model["sha256"]:
            raise ValueError("ready server loaded a different model")
        instance = identity["process_instance_id"]
        if instance in self.process_ids:
            raise ValueError("restart reused the previous server process")
        self.process_ids.add(instance)
        self.event("server-ready", "observed", process_instance_id=instance)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def session(self, action, session_id):
        raw = self.run(f"session-{action}", [str(self.binary), "sessions", action, session_id,
                                          "--server", f"127.0.0.1:{self.port}"])
        return json.loads(raw)

    def inspect(self, session_id, state, persistence):
        info = self.session("inspect", session_id)
        require_session(info, session_id, state, persistence)
        return info

    def forget(self, session_id):
        info = self.session("forget", session_id)
        require_session(info, session_id, "absent", "absent")
        return info

    def checkpoint_identity(self, session_id):
        references = [json.loads(path.read_text())
                      for path in (self.args.work_dir / "sessions/refs").glob("*.json")]
        matches = [reference["blob_sha256"] for reference in references
                   if reference["session_id"] == session_id]
        if len(matches) != 1 or re.fullmatch(r"[0-9a-f]{64}", matches[0]) is None:
            raise ValueError("expected one valid persisted checkpoint reference")
        return matches[0]

    def complete(self, messages, session_id):
        with self.sdk.make_client(self.base_url) as client:
            record, text = self.sdk.complete(client, self.binary, messages, session_id)
        self.event("completion", "observed", record=record)
        return record, text

    def stream_text(self, messages, session_id, extra):
        with self.sdk.make_client(self.base_url) as client:
            with client.chat.completions.create(
                model="leone", messages=messages, max_tokens=32, temperature=0,
                seed=0, stream=True, stream_options={"include_usage": True},
                extra_body={"leone_session": session_id, **extra},
            ) as stream:
                terminal, usage, text, calls = self.sdk.collect_stream(stream)
        if terminal is None or usage is None or calls:
            raise ValueError("text stream has no terminal usage or contains a tool call")
        terminal["usage"] = usage["usage"]
        record = self.sdk.response_record(self.binary, terminal, text, session_id,
                                          expected_session=session_id)
        self.event("stream-completion", "observed", record=record)
        return record, text, terminal

    def speculation_notice(self):
        messages = [{"role": "user", "content": "Reply with one short word."}]
        extra = {"draft_tokens": 2, "stop": ["<end-of-policy-probe>"]}
        expected = {"disabled_reason": "stop-sequences"}
        with self.sdk.make_client(self.base_url) as client:
            response = client.chat.completions.create(
                model="leone", messages=messages, max_tokens=32, temperature=0, seed=0,
                extra_body={"leone_session": "workflow-policy", **extra},
            )
            body = response.model_dump()
            record = self.sdk.response_record(self.binary, body, response.choices[0].message.content,
                                              "workflow-policy", expected_session="workflow-policy")
        stream_record, _, terminal = self.stream_text(messages, "workflow-policy-stream", extra)
        if body.get("leone_speculation") != expected or terminal.get("leone_speculation") != expected:
            raise ValueError("SDK responses did not expose the requested speculation disable reason")
        return {"notice": expected, "responses": [record, stream_record]}

    def crash_active_session(self, process, messages):
        prompt = messages + [{"role": "user", "content": "Count upward from one to one thousand, one number per line."}]
        with self.sdk.make_client(self.base_url) as client:
            with client.chat.completions.create(
                model="leone", messages=prompt, max_tokens=512, temperature=0, stream=True,
                extra_body={"leone_session": "workflow-crash"},
            ) as stream:
                for chunk in stream:
                    if not any(choice.delta.content for choice in chunk.choices):
                        continue
                    active = self.inspect("workflow-crash", "in_use", "leased")
                    stop_group(process, force=True)
                    if process.returncode != -signal.SIGKILL:
                        raise ValueError("active server was not killed by the crash probe")
                    return {"before_crash": active, "exit_signal": "SIGKILL"}
        raise ValueError("crash probe ended before content from an active session")

    def initial_client(self):
        arguments = argparse.Namespace(base_url=self.base_url, binary=self.binary,
                                       max_choices=self.args.batch_size)
        workflow = self.sdk.run_workflow(arguments)
        self.event("frozen-client", "passed", workflow=workflow)
        self.step("speculation-notice", self.speculation_notice)
        disconnected = self.session("inspect", "client-cancelled")
        self.event("disconnect-session", "observed", session=disconnected)
        self.forget("client-cancelled")
        base = [{"role": "user", "content": "Reply with one short sentence about local inference."}]
        _, parent = self.complete(base, "workflow-parent")
        _, crash = self.complete(base, "workflow-crash")
        self.crash_checkpoint = self.checkpoint_identity("workflow-crash")
        self.event("crash-checkpoint", "observed", sha256=self.crash_checkpoint)
        self.inspect("workflow-parent", "resident", "referenced")
        return {"parent": base + [{"role": "assistant", "content": parent}],
                "crash": base + [{"role": "assistant", "content": crash}]}

    def restart_client(self, process, history):
        self.inspect("workflow-parent", "persisted", "referenced")
        self.inspect("workflow-crash", "persisted", "referenced")
        self.inspect("client-cancelled", "absent", "absent")
        followup = history["parent"] + [{"role": "user", "content": "Name one benefit in five words."}]
        fork, child_text, _ = self.stream_text(followup, "workflow-child", {"leone_fork_session": "workflow-parent"})
        require_replay(fork)
        self.child_checkpoint = self.checkpoint_identity("workflow-child")
        self.event("child-checkpoint", "observed", sha256=self.child_checkpoint)
        continued, _ = self.complete(followup, "workflow-parent")
        require_replay(continued)
        if fork["claim"]["response_tokens_sha256"] != continued["claim"]["response_tokens_sha256"]:
            raise ValueError("persisted fork and continuation produced different greedy tokens")
        self.forget("workflow-parent")
        self.step("crash-active-session", lambda: self.crash_active_session(process, history["crash"]))
        return followup + [{"role": "assistant", "content": child_text}]

    def recovered_client(self, history, child):
        self.inspect("workflow-parent", "absent", "absent")
        for session in ("workflow-crash", "workflow-child"):
            self.inspect(session, "persisted", "referenced")
        self.check_recovered_checkpoint("workflow-crash", self.crash_checkpoint)
        self.check_recovered_checkpoint("workflow-child", self.child_checkpoint)
        for session, messages in (("workflow-crash", history["crash"]), ("workflow-child", child)):
            record, _ = self.complete(messages + [{"role": "user", "content": "Reply with one word."}], session)
            require_replay(record)
            self.forget(session)
        return {"crash_checkpoint_restored": True, "independent_child_restored": True}

    def check_recovered_checkpoint(self, session_id, expected):
        if self.checkpoint_identity(session_id) != expected:
            raise ValueError(f"recovery changed the last committed checkpoint for {session_id}")
        self.event("checkpoint-recovered", "passed", session_id=session_id, sha256=expected)

    def hardware(self):
        if self.args.backend == "metal":
            raw = self.run("hardware", ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"])
            chip, memory = raw.strip().splitlines()
            return {"chip": chip, "host_physical_bytes": int(memory)}
        raw = self.run("hardware", ["nvidia-smi", "--id=0", "--query-gpu=name,memory.total,driver_version",
                                    "--format=csv,noheader,nounits"])
        [row] = list(csv.reader(raw.splitlines()))
        name, memory, driver = (field.strip() for field in row)
        return {"device": name, "device_memory_mib": int(memory), "driver": driver}

    def execute(self):
        self.step("install-package", self.install)
        self.report["hardware"] = self.step("native-hardware", self.hardware)
        self.report["download"] = self.step("resume-download", self.download)
        self.run("doctor", [str(self.binary), "doctor", "-m", str(self.model_path), "--backend", self.args.backend])
        with self.server("server-initial"):
            history = self.step("initial-client", self.initial_client)
        with self.server("server-restarted") as process:
            child = self.step("restart-client", lambda: self.restart_client(process, history))
        with self.server("server-crash-recovery"):
            self.step("recover-client", lambda: self.recovered_client(history, child))
        with self.server("server-forget-recovery"):
            for session in ("workflow-parent", "workflow-child", "workflow-crash", "client-cancelled"):
                self.inspect(session, "absent", "absent")
        if self.identity() != self.report["inputs"] or self.sdk.digest(self.model_path) != self.model["sha256"]:
            raise ValueError("workflow inputs changed during execution")
        self.event("input-recheck", "passed")


def run(args):
    if args.output.exists() or args.work_dir.exists():
        raise ValueError("output and work directories must be new")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.work_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    workflow = None
    report = {"schema_version": "leone.local-agent-workflow.v1", "passed": False}
    try:
        workflow = Workflow(args)
        report = workflow.report
        workflow.execute()
        report["passed"] = True
    except (Exception, KeyboardInterrupt) as error:
        report["passed"] = False
        detail = f"{type(error).__name__}: {error}"
        report["failure"] = redact(detail, args)
    finally:
        report["events"] = workflow.events if workflow else []
        write_json(args.output / "workflow.json", report)
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="extracted native runtime package")
    parser.add_argument("--work-dir", type=Path, required=True, help="new private install, cache, and session directory")
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--backend", choices=("cuda", "metal"), required=True)
    parser.add_argument("--model", default="llama3.2:1b", choices=("llama3.2:1b",))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--interrupt-bytes", type=int, default=1 << 20)
    parser.add_argument("--download-timeout", type=int, default=1800)
    parser.add_argument("--startup-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 4 if args.backend == "cuda" else 1
    if not 1 <= args.batch_size <= 8 or args.backend == "metal" and args.batch_size != 1:
        parser.error("batch size must be 1 through 8 for CUDA or 1 for Metal")
    if min(args.interrupt_bytes, args.download_timeout, args.startup_timeout) <= 0:
        parser.error("byte and timeout bounds must be positive")
    args.package = args.package.resolve(strict=True)
    args.work_dir = args.work_dir.absolute()
    args.output = args.output.absolute()
    os.umask(0o077)
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
