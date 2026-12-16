#!/usr/bin/env python3
"""Capture baseline RTX 4090 occupancy and current sequential decode tokens.

Usage: scripts/capture-cuda-sm89-sequential.py --model MODEL --check
The baseline revision comes from the fixture. CUDA sources are extracted with
git archive. The current ignored GPU test supplies tokens and must pass.
--gpu-test-binary uses an existing binary without a Cargo build; its repository
build inputs must predate it. Raw outputs remain under .codex-log/sm-logs/.
--check compares JSON values and leaves the fixture unchanged.
GPU jobs use leone-gpu-run with a 48G memory cap and wait for fewer than two
lock waiters. Builds use its --no-lock mode, a 32G cap, and six Cargo jobs.
"""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures/cuda-sm89-sequential.json"
TEST = "prefill::chunked_prefill_characterizes_kv_and_greedy_tokens"


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--model", type=Path, default=os.environ.get(
        "LEONE_TEST_QWEN3_MODEL", ROOT / "models/Qwen3-8B-Q4_K_M.gguf"))
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--gpu-test-binary", type=Path,
                        help="existing current-code GPU test binary; skips the build")
    return parser.parse_args()


def gpu_waiter_count():
    lock = Path("/tmp/leone-gpu.lock")
    if not lock.exists():
        return 0
    marker = f":{lock.stat().st_ino} "
    return sum(marker in line and "->" in line
               for line in Path("/proc/locks").read_text().splitlines())


def wait_for_gpu_queue():
    while (waiters := gpu_waiter_count()) >= 2:
        print(f"GPU lock has {waiters} waiters; waiting for fewer than two", flush=True)
        time.sleep(30)


def run(command, logs, label, *, gpu=False, build=False, env=None):
    command = ["taskset", "-c", "16-31", *map(str, command)]
    if gpu:
        wait_for_gpu_queue()
        command = ["leone-gpu-run", "--mem", "48G", "--", *command]
    elif build:
        command = ["leone-gpu-run", "--no-lock", "--mem", "32G", "--", *command]
        env = dict(os.environ if env is None else env, CARGO_BUILD_JOBS="6")
    print(f"{label}: {' '.join(command)}", flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (logs / f"{label}.stdout").write_text(result.stdout)
    (logs / f"{label}.stderr").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{label} exited {result.returncode}; raw output: {logs}\n"
                           f"{result.stdout}\n{result.stderr}")
    return result.stdout, result.stderr


def model_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_baseline(revision, directory, logs):
    archive = directory / "cuda.tar"
    run(["git", "archive", "--format=tar", f"--output={archive}", revision,
         "crates/leone-cuda/cuda/"], logs, "archive")
    run(["tar", "-xf", archive, "-C", directory], logs, "extract")
    return directory / "crates/leone-cuda/cuda"


def occupancy(nvcc, revision, logs):
    with tempfile.TemporaryDirectory(prefix="leone-sm89-", dir="/tmp") as temporary:
        directory = Path(temporary)
        sources = extract_baseline(revision, directory, logs)
        binary = directory / "occupancy"
        run([nvcc, "-arch=sm_89", "-O3", "--std=c++17", "-I", sources,
             ROOT / "scripts/capture-cuda-sm89-occupancy.cu",
             "-L", nvcc.parent.parent / "targets/x86_64-linux/lib",
             "-lcublasLt", "-lcublas", "-o", binary], logs, "nvcc-build", build=True)
        stdout, _ = run([binary], logs, "occupancy", gpu=True)
    rows = [json.loads(line) for line in stdout.splitlines()]
    if [row["format"] for row in rows] != ["f32", "f16", "q8"]:
        raise ValueError("occupancy output has missing or unexpected formats")
    return rows


def check_existing_binary(binary):
    # This is a conservative timestamp check, not a content-based build proof.
    inputs = [ROOT / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")]
    for name in ("crates", "build-support", ".cargo", "fixtures"):
        inputs.extend(path for path in (ROOT / name).rglob("*") if path.is_file())
    newer = [str(path.relative_to(ROOT)) for path in inputs
             if path.stat().st_mtime_ns > binary.stat().st_mtime_ns]
    if newer:
        raise ValueError(f"test binary predates repository build inputs: {newer}")
    return binary.resolve()


def test_binary(existing, logs):
    if existing is not None:
        return check_existing_binary(existing)
    stdout, _ = run(["cargo", "+1.92", "test", "--release", "-p", "leone-cuda",
                     "--test", "gpu", "--no-run", "--message-format=json"],
                    logs, "gpu-test-build", build=True)
    artifacts = [json.loads(line) for line in stdout.splitlines()]
    binaries = [item["executable"] for item in artifacts
                if item.get("executable") and item.get("target", {}).get("name") == "gpu"]
    if len(binaries) != 1:
        raise ValueError("Cargo did not report exactly one GPU test binary")
    return Path(binaries[0])


def test_parameters():
    source = (ROOT / "crates/leone-cuda/tests/gpu/prefill.rs").read_text()
    body = source.split(f"fn {TEST.rsplit('::', 1)[-1]}()", 1)[1].split("\n}", 1)[0]
    prompt = re.search(r"let prompt = vec!\[(\d+)_u32; (\d+)\];", body)
    continuation = re.search(r"characterize_prefill\(&prompt, (\d+), (\d+)\)", body)
    if prompt is None or continuation is None:
        raise ValueError("GPU test inputs changed; update the generator's input parser")
    return dict(zip(("prompt_token", "prompt_tokens", "continuation_tokens", "chunk_tokens"),
                    map(int, (*prompt.groups(), *continuation.groups()))))


def sequential_tokens(binary, model, count, logs):
    env = dict(os.environ, LEONE_TEST_QWEN3_MODEL=str(model.resolve()))
    stdout, stderr = run([binary, TEST, "--exact", "--ignored", "--nocapture",
                          "--test-threads=1"], logs, "sequential", gpu=True, env=env)
    matches = re.findall(r"sequential tokens: (\[[^\n]*\])", stdout + stderr)
    if len(matches) != 1:
        raise ValueError("GPU test did not emit exactly one sequential token array")
    tokens = json.loads(matches[0])
    if len(tokens) != count or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("sequential token output has an invalid length or token")
    return tokens


def capture(args, expected, logs):
    parameters = test_parameters()
    binary = test_binary(args.gpu_test_binary, logs)
    compiler = shutil.which(args.nvcc)
    if compiler is None:
        raise ValueError(f"nvcc not found: {args.nvcc}")
    nvcc = Path(compiler).resolve()
    digest = model_digest(args.model)
    version, _ = run([nvcc, "--version"], logs, "nvcc-version")
    rows = occupancy(nvcc, expected["baseline_revision"], logs)
    tokens = sequential_tokens(binary, args.model, parameters["continuation_tokens"], logs)
    return {"model": args.model.name, "model_sha256": digest,
            "baseline_revision": expected["baseline_revision"], "nvcc": version,
            "occupancy": rows, **parameters, "sequential_tokens": tokens}


def compare(expected, actual, original, rendered):
    if expected != actual:
        sys.stderr.writelines(difflib.unified_diff(
            original.splitlines(keepends=True), rendered.splitlines(keepends=True),
            fromfile="fixture", tofile="regenerated"))
        return 1
    identity = "byte-identical" if original == rendered else "semantically identical"
    print(f"fixture regenerated: {identity}")
    return 0


def main():
    args = options()
    original = args.fixture.read_text()
    expected = json.loads(original)
    parent = ROOT / ".codex-log/sm-logs"
    parent.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="capture-", dir=parent))
    print(f"raw outputs: {logs}", flush=True)
    actual = capture(args, expected, logs)
    rendered = json.dumps(actual, indent=2) + "\n"
    (logs / "regenerated.json").write_text(rendered)
    if args.check:
        return compare(expected, actual, original, rendered)
    args.fixture.write_text(rendered)
    print(f"wrote {args.fixture}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
