#!/usr/bin/env python3
"""Verify and time sha256-tree-4k-1 on an SM89 CUDA GPU."""

import argparse
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
E1_PATH = ROOT / "experiments/e1-gdn-scan/run_e1.py"
SPEC = importlib.util.spec_from_file_location("leone_e1", E1_PATH)
e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e1)

WIDTH = 248_320
HARNESS = "experiments/logit-digest/digest_harness.cu"
MODEL = "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"
SOURCES = [HARNESS, "crates/leone-cuda/cuda/hybrid.cuh",
           "experiments/logit-digest/run_digest.py",
           "experiments/e1-gdn-scan/run_e1.py"]
INPUT_DEFINITION = (
    "For i = row * width + index, all arithmetic is uint32: "
    "z = i + 0x9e3779b9; z = (z ^ (z >> 16)) * 0x21f0aaad; "
    "z = (z ^ (z >> 15)) * 0x735a2d97; z ^= z >> 15; "
    "FP32 bits = (z & 0x807fffff) | 0x3f000000, serialized little-endian."
)


def input_bits(index):
    value = (index + 0x9e3779b9) & 0xffffffff
    value = ((value ^ (value >> 16)) * 0x21f0aaad) & 0xffffffff
    value = ((value ^ (value >> 15)) * 0x735a2d97) & 0xffffffff
    value ^= value >> 15
    return (value & 0x807fffff) | 0x3f000000


def reference_digest(row):
    data = b"".join(struct.pack("<I", input_bits(row * WIDTH + index)) for index in range(WIDTH))
    leaves = [e1.hashlib.sha256(b"\x00" + data[start:start + 4096]).digest()
              for start in range(0, len(data), 4096)]
    return e1.hashlib.sha256(b"\x01" + b"".join(leaves)).hexdigest()


def verify_check(output):
    cases = e1.json_lines(output)
    expected = {(rows, row) for rows in (1, 5) for row in range(rows)}
    actual = [(case["rows"], case["row"]) for case in cases]
    if len(actual) != len(expected) or set(actual) != expected:
        raise RuntimeError("check must cover every row for row counts 1 and 5")
    references = {row: reference_digest(row) for row in range(5)}
    for case in cases:
        if case["width"] != WIDTH or case["digest"] != references[case["row"]]:
            raise RuntimeError(f"digest mismatch: rows={case['rows']} row={case['row']}")
        case["matches_hashlib"] = True
    return cases


def timing_rows(output):
    rows = e1.json_lines(output)
    if len(rows) != 3 or {row["rows"] for row in rows} != {1, 5, 8}:
        raise RuntimeError("timing must cover row counts 1, 5, and 8")
    for row in rows:
        if row["width"] != WIDTH or row["launches_per_sample"] != 1 or row["warmup_calls"] < 1:
            raise RuntimeError("invalid timing shape, launch count, or warmup")
        samples = row["samples_ms"]
        if len(samples) < 200:
            raise RuntimeError("timing requires at least 200 samples")
        row["statistics_ms"] = e1.sample_statistics(
            samples, count=len(samples), percentiles=(10, 90, 95))
    return {str(row["rows"]): row for row in rows}


def model_lower_bound():
    sys.path.insert(0, str(ROOT / "external/llama.cpp/gguf-py"))
    from gguf import GGUFReader

    model = ROOT / MODEL
    reader = GGUFReader(str(model), mode="r")
    classes = {}
    embedding_bytes = 0
    for tensor in reader.tensors:
        if tensor.name == "token_embd.weight":
            embedding_bytes += int(tensor.n_bytes)
            continue
        tensor_class = re.sub(r"^blk\.\d+\.", "", tensor.name)
        classes[tensor_class] = classes.get(tensor_class, 0) + int(tensor.n_bytes)
    if not classes or embedding_bytes == 0:
        raise RuntimeError("model tensor table lacks non-embedding weights or token_embd.weight")
    total = sum(classes.values())
    return {
        "model": MODEL, "model_sha256": e1.file_sha256(model),
        "excluded_token_embd_weight_bytes": embedding_bytes,
        "non_embedding_tensor_class_bytes": dict(sorted(classes.items())),
        "tensor_class_definition": "Tensor name with a leading blk.<layer>. removed.",
        "non_embedding_tensor_data_bytes": total,
        "step_time_lower_bound_ms": total / (1008 * 10**9) * 1000,
        "step_time_lower_bound_definition": (
            "A decode step reads every non-embedding weight at least once. "
            "The byte sum excludes token_embd.weight and GGUF metadata and padding. "
            "1008 GB/s (decimal GB) is the RTX 4090 specification. "
            "The bound is tensor data bytes / (1008 * 10^9 bytes/s), converted to ms."
        ),
    }


def build(runner, binary):
    result = runner.run(["taskset", "-c", "16-31", "nvcc", "-arch=sm_89", "-O3", "--std=c++17",
                         "-Xcompiler=-fPIC", "-Xptxas", "-v", HARNESS, "-o", binary])
    resources = e1.resource_report(result.stdout + result.stderr, runner,
                                   kernels=("logit_digest_rows_kernel",), counts=(1,))
    if any(r["spill_stores_bytes"] or r["spill_loads_bytes"] for r in resources):
        raise RuntimeError("logit digest kernel spills registers")
    return resources


def measure(runner):
    with tempfile.TemporaryDirectory(prefix="leone-logit-digest-", dir="/tmp") as directory:
        binary = os.path.relpath(Path(directory) / "digest_harness", ROOT)
        resources = build(runner, binary)
        with open(e1.LOCK, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            apps = e1.compute_apps(runner)
            before = e1.gpu_state(runner)
            checked = runner.run(["taskset", "-c", "16-31", binary, "check"])
            cases = verify_check(checked.stdout)
            timed = runner.run(["taskset", "-c", "0-3,12-15", binary, "time"])
            after = e1.gpu_state(runner)
    return resources, cases, timing_rows(timed.stdout), {
        "compute_apps_before": apps, "before": before, "after": after,
    }


def budget_gate(timings, lower_bound):
    median = timings["5"]["statistics_ms"]["median"]
    bound = lower_bound["step_time_lower_bound_ms"]
    ratio = median / bound
    return {"result": "PASS" if ratio <= 0.01 else "FAIL",
            "five_row_median_ms": median, "maximum_ratio": 0.01,
            "five_row_median_to_step_time_lower_bound_ratio": ratio}


def print_summary(timings, lower_bound, gate):
    print("rows  median_ms  p10_ms  p90_ms  p95_ms  samples")
    for rows, timing in timings.items():
        stats = timing["statistics_ms"]
        print(f"{rows:>4}  {stats['median']:.6g}  {stats['p10']:.6g}  "
              f"{stats['p90']:.6g}  {stats['p95']:.6g}  {stats['sample_count']}")
    ratio = gate["five_row_median_to_step_time_lower_bound_ratio"]
    print(f"step_time_lower_bound_ms: {lower_bound['step_time_lower_bound_ms']:.6g}")
    print(f"budget: {gate['result']}, five-row median / step lower bound = {ratio:.6%} (limit 1%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("receipts/v0.5-experiments/logit-digest"))
    args = parser.parse_args()
    runner = e1.Runner()
    hashes = {source: e1.file_sha256(ROOT / source) for source in SOURCES}
    head = runner.run(["git", "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(runner.run(["git", "status", "--porcelain", "--untracked-files=all"]).stdout.strip())
    version = runner.run(["nvcc", "--version"]).stdout
    lower_bound = model_lower_bound()
    resources, cases, timings, gpu = measure(runner)
    if hashes != {source: e1.file_sha256(ROOT / source) for source in SOURCES}:
        raise RuntimeError("experiment sources changed during the run")
    gate = budget_gate(timings, lower_bound)
    receipt = {
        "schema": "leone.v0.5-experiment.v1", "experiment": "logit-digest",
        "digest_definition": "sha256-tree-4k-1", "input_definition": INPUT_DEFINITION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commands": runner.commands, "sha256": hashes, "git": {"head": head, "dirty": dirty},
        "nvcc_version": version, "resource_report": resources, "gpu": gpu,
        "check": {"oracle": "Python hashlib.sha256", "cases": cases}, "timings": timings,
        "timing_definition": "CUDA events around one launch per sample after warmup; input remains resident.",
        "percentile_definition": "Linear interpolation at (sample_count - 1) * p / 100 in sorted samples.",
        "timing_lock": {"method": "fcntl.flock LOCK_EX", "path": e1.LOCK,
                        "scope": "compute apps, GPU before, check, time, GPU after"},
        **lower_bound, "budget_gate": gate,
    }
    output = ROOT / args.out / "digest-receipt.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print_summary(timings, lower_bound, gate)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"logit-digest could not run: {error}", file=sys.stderr)
        sys.exit(1)
