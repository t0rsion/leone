#!/usr/bin/env python3
"""Run partitioned CPU math checks and write an immutable experiment receipt."""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_NAME = "cpu::math::tests::exhaustive_f32_cpu_math"
DENSE64_TEST_NAME = "cpu::math::tests::dense_f64_sin_cos_mpfr"
F32_SPACE = 1 << 32
SCHEMA = "leone.v0.5-experiment.v1"
FUNCTION_NAMES = ("exp_f32", "ln_1p_f32", "sin_f32", "cos_f32")
DENSE64_FUNCTION_NAMES = ("sin_f64", "cos_f64")
DENSE64_START = 0.0
DENSE64_END = 262144.0
DENSE64_STEP = 0.25
DENSE64_RANDOM_COUNT = 1_048_576
DENSE64_CLASS_COUNTS = {
    "dense_range": 1_048_577,
    "random_full_bits": 1_048_576,
    "special_values": 16,
}
SOURCE_PATHS = (
    "crates/leone/Cargo.toml",
    "crates/leone/src/cpu/math.rs",
    "crates/leone/src/cpu/math/tests.rs",
    "crates/leone/src/sampler/cr_exp.rs",
    "crates/leone/src/sampler/cr_exp/batch.rs",
    "crates/leone/src/sampler/cr_exp_tests.rs",
    "crates/leone/src/sampler/cr_log.rs",
    "crates/leone/src/sampler/cr_log_tests.rs",
    "crates/leone/tests/fixtures/exp-worst-cases-subset.wc",
    "crates/leone/tests/fixtures/log-worst-cases-subset.wc",
    "Cargo.lock",
    "experiments/cpu-libm/run.py",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_libm_root():
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    roots = sorted((cargo_home / "registry" / "src").glob("*/libm-0.2.16"))
    if len(roots) != 1:
        raise RuntimeError(f"expected one local libm-0.2.16 source, found {roots}")
    return roots[0]


def dependency_hashes(libm_root):
    files = sorted(path for path in libm_root.rglob("*") if path.is_file())
    hashes = {
        f"dependency/libm-0.2.16/{path.relative_to(libm_root)}": sha256(path)
        for path in files
    }
    metadata = {
        "libm": {
            "version": "0.2.16",
            "manifest": "dependency/libm-0.2.16/Cargo.toml",
            "files": sorted(hashes),
        }
    }
    return hashes, metadata


def input_hashes(libm_root):
    hashes = {path: sha256(ROOT / path) for path in SOURCE_PATHS}
    dependency, metadata = dependency_hashes(libm_root)
    hashes.update(dependency)
    return hashes, metadata


def command_output(args):
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def partitions(count):
    return [
        (index, (F32_SPACE * index) // count, (F32_SPACE * (index + 1)) // count)
        for index in range(count)
    ]


def expected_samples(start, end, step):
    return (end - start + step - 1) // step


def validate_ranges(ranges):
    previous_end = 0
    for expected_index, (index, start, end) in enumerate(ranges):
        if index != expected_index or start != previous_end or end <= start:
            raise RuntimeError("partitions must cover consecutive nonempty ranges")
        previous_end = end
    if previous_end != F32_SPACE:
        raise RuntimeError("partitions must cover the entire binary32 input space")


def summary_values(stdout):
    return summaries_with_schema(stdout, "leone.v0.5.cpu-math.partition.v1")


def summaries_with_schema(stdout, schema):
    summaries = []
    for line in stdout.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            value = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("schema") == schema:
            summaries.append(value)
    return summaries


def validate_function(function, tested):
    for field in ("tested", "mismatches", "special_mismatches", "max_ulp"):
        if type(function.get(field)) is not int or function[field] < 0:
            raise RuntimeError(f"invalid {field} in {function.get('function')}")
    if function["tested"] != tested:
        raise RuntimeError(f"tested count mismatch in {function.get('function')}")


def validate_summary(summary, start, end, step):
    if (summary.get("start"), summary.get("end"), summary.get("step")) != (start, end, step):
        raise RuntimeError("partition summary does not match its assigned range")
    if summary.get("range_count") != end - start:
        raise RuntimeError("partition summary has incorrect range count")
    tested = expected_samples(start, end, step)
    if summary.get("tested") != tested:
        raise RuntimeError("partition summary has incorrect sample count")
    functions = summary.get("functions")
    if not valid_function_list(functions, FUNCTION_NAMES):
        raise RuntimeError("partition summary has incorrect function set")
    for function in functions:
        validate_function(function, tested)


def valid_function_list(functions, names):
    return (
        isinstance(functions, list)
        and len(functions) == len(names)
        and all(isinstance(item, dict) for item in functions)
        and {item.get("function") for item in functions} == set(names)
    )


def parse_summary(stdout, start, end, step):
    summaries = summary_values(stdout)
    if len(summaries) != 1:
        raise RuntimeError(f"expected one partition summary, found {len(summaries)}")
    summary = summaries[0]
    validate_summary(summary, start, end, step)
    return summary


def validate_dense_function(function):
    validate_function(function, function.get("tested"))
    if function["special_mismatches"] > function["mismatches"]:
        raise RuntimeError(f"special mismatch count exceeds mismatch count in {function.get('function')}")


def validate_dense_class(item):
    if not isinstance(item, dict):
        raise TypeError("dense summary has an invalid class")
    name = item.get("class")
    if name not in DENSE64_CLASS_COUNTS:
        raise RuntimeError(f"dense summary has unknown class {name}")
    functions = item.get("functions")
    if not valid_function_list(functions, DENSE64_FUNCTION_NAMES):
        raise RuntimeError(f"dense summary has incorrect function set for {name}")
    expected = DENSE64_CLASS_COUNTS[name]
    for function in functions:
        validate_dense_function(function)
        if function["tested"] != expected:
            raise RuntimeError(f"dense summary has incorrect sample count for {name}")
    return name


def validate_dense_summary(summary):
    if summary.get("test") != "sin_cos64_mpfr":
        raise RuntimeError("dense summary has the wrong test name")
    if (
        summary.get("dense_start"),
        summary.get("dense_end"),
        summary.get("dense_step"),
        summary.get("dense_count"),
        summary.get("random_count"),
    ) != (
        DENSE64_START,
        DENSE64_END,
        DENSE64_STEP,
        DENSE64_CLASS_COUNTS["dense_range"],
        DENSE64_RANDOM_COUNT,
    ):
        raise RuntimeError("dense summary has incorrect range metadata")
    classes = summary.get("classes")
    if not isinstance(classes, list) or len(classes) != len(DENSE64_CLASS_COUNTS):
        raise RuntimeError("dense summary has the wrong class count")
    names = {validate_dense_class(item) for item in classes}
    if names != set(DENSE64_CLASS_COUNTS):
        raise RuntimeError("dense summary is missing a class")


def parse_dense_summary(stdout):
    summaries = summaries_with_schema(stdout, "leone.v0.5.cpu-math.trig64.v1")
    if len(summaries) != 1:
        raise RuntimeError(f"expected one dense summary, found {len(summaries)}")
    summary = summaries[0]
    validate_dense_summary(summary)
    return summary


def run_partition(binary, index, start, end, step):
    binary_arg = os.path.relpath(binary, ROOT)
    command = [
        binary_arg,
        "--exact",
        TEST_NAME,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "LEONE_CPU_MATH_START": str(start),
            "LEONE_CPU_MATH_END": str(end),
            "LEONE_CPU_MATH_SAMPLE_STEP": str(step),
        }
    )
    started = time.monotonic_ns()
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        error = None
        summary = None
        try:
            summary = parse_summary(result.stdout, start, end, step)
        except (RuntimeError, TypeError, ValueError, KeyError) as caught:
            error = str(caught)
        return {
            "index": index,
            "start": start,
            "end": end,
            "range_count": end - start,
            "expected_tested": expected_samples(start, end, step),
            "command": command,
            "environment": {
                "LEONE_CPU_MATH_START": str(start),
                "LEONE_CPU_MATH_END": str(end),
                "LEONE_CPU_MATH_SAMPLE_STEP": str(step),
            },
            "returncode": result.returncode,
            "wall_elapsed_ns": time.monotonic_ns() - started,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "summary": summary,
            "parse_error": error,
        }
    except OSError as error:
        return {
            "index": index,
            "start": start,
            "end": end,
            "range_count": end - start,
            "expected_tested": expected_samples(start, end, step),
            "command": command,
            "environment": {
                "LEONE_CPU_MATH_START": str(start),
                "LEONE_CPU_MATH_END": str(end),
                "LEONE_CPU_MATH_SAMPLE_STEP": str(step),
            },
            "returncode": -1,
            "wall_elapsed_ns": time.monotonic_ns() - started,
            "stdout": "",
            "stderr": "",
            "summary": None,
            "parse_error": str(error),
        }


def run_dense64(binary):
    binary_arg = os.path.relpath(binary, ROOT)
    command = [
        binary_arg,
        "--exact",
        DENSE64_TEST_NAME,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]
    environment = os.environ.copy()
    started = time.monotonic_ns()
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        error = None
        summary = None
        try:
            summary = parse_dense_summary(result.stdout)
        except (RuntimeError, TypeError, ValueError, KeyError) as caught:
            error = str(caught)
        return dense_result(command, environment, result, started, summary, error)
    except OSError as error:
        return {
            "command": command,
            "environment": selected_environment(environment),
            "returncode": -1,
            "wall_elapsed_ns": time.monotonic_ns() - started,
            "stdout": "",
            "stderr": "",
            "summary": None,
            "parse_error": str(error),
        }


def selected_environment(environment):
    return {
        key: environment[key]
        for key in ("CARGO_BUILD_JOBS", "RUSTFLAGS", "RUST_BACKTRACE")
        if key in environment
    }


def dense_result(command, environment, result, started, summary, error):
    return {
        "command": command,
        "environment": selected_environment(environment),
        "returncode": result.returncode,
        "wall_elapsed_ns": time.monotonic_ns() - started,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "summary": summary,
        "parse_error": error,
    }


def function_entries(name, results):
    return [
        entry
        for result in results
        if result["summary"] is not None
        for entry in result["summary"]["functions"]
        if entry["function"] == name
    ]


def aggregate_function(name, results):
    entries = function_entries(name, results)
    return {
        "tested": sum(entry["tested"] for entry in entries),
        "mismatches": sum(entry["mismatches"] for entry in entries),
        "special_mismatches": sum(entry["special_mismatches"] for entry in entries),
        "max_ulp": max((entry["max_ulp"] for entry in entries), default=0),
        "partition_count": len(entries),
    }


def aggregate_pass(results, functions, expected):
    return processes_pass(results) and bounds_pass(functions) and coverage_pass(functions, expected)


def processes_pass(results):
    return all(result["returncode"] == 0 and result["summary"] is not None for result in results)


def bounds_pass(functions):
    return functions["exp_f32"]["mismatches"] == 0 and all(
        value["special_mismatches"] == 0 and value["max_ulp"] <= 1
        for value in functions.values()
    )


def coverage_pass(functions, expected):
    return all(value["tested"] == expected for value in functions.values())


def dense_pass(result):
    return result["returncode"] == 0 and result["summary"] is not None


def parse_errors(results, dense_result_value):
    errors = [result["parse_error"] for result in results if result["parse_error"]]
    if dense_result_value["parse_error"]:
        errors.append(f"dense_f64: {dense_result_value['parse_error']}")
    return errors


def aggregate(results, dense_result_value, step):
    functions = {name: aggregate_function(name, results) for name in FUNCTION_NAMES}
    expected = sum(result["expected_tested"] for result in results)
    return {
        "range_count": sum(result["range_count"] for result in results),
        "expected_tested": expected,
        "tested_by_function": {name: value["tested"] for name, value in functions.items()},
        "functions": functions,
        "returncodes": [result["returncode"] for result in results],
        "parse_errors": parse_errors(results, dense_result_value),
        "dense_f64_pass": dense_pass(dense_result_value),
        "pass": aggregate_pass(results, functions, expected) and dense_pass(dense_result_value),
        "step": step,
    }


def machine_info():
    uname = platform.uname()
    return {
        "system": uname.system,
        "release": uname.release,
        "version": uname.version,
        "machine": uname.machine,
        "processor": uname.processor,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run partitioned binary32 CPU math checks.")
    parser.add_argument("test_binary", type=Path, help="prebuilt leone lib test binary")
    parser.add_argument("--partitions", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--sample-step", type=int, default=1)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("receipts/v0.5-experiments/cpu-libm/exhaustive-receipt.json"),
    )
    args = parser.parse_args()
    return args


def validate_arguments(args):
    if not 1 <= args.partitions <= 4096:
        raise RuntimeError("partitions must be between 1 and 4096")
    if not 1 <= args.jobs <= 16:
        raise RuntimeError("jobs must be between 1 and 16")
    if not 1 <= args.sample_step <= F32_SPACE:
        raise RuntimeError("sample step is outside the binary32 bit space")


def validate_paths(args):
    if not args.test_binary.is_file() or not os.access(args.test_binary, os.X_OK):
        raise RuntimeError(f"test binary is not executable: {args.test_binary}")
    output = (ROOT / args.out).resolve()
    if not output.is_relative_to(ROOT):
        raise RuntimeError("receipt output must be inside the repository")
    if output.exists():
        raise RuntimeError(f"receipt already exists: {output}")
    binary = args.test_binary.resolve()
    if not binary.is_relative_to(ROOT):
        raise RuntimeError("test binary must be inside the repository")
    return output, binary


def run_partitions(binary, ranges, step, workers):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_partition, binary, index, start, end, step): index
            for index, start, end in ranges
        }
        results = []
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                json.dumps(
                    {
                        "partition": result["index"],
                        "returncode": result["returncode"],
                        "summary": result["summary"],
                        "parse_error": result["parse_error"],
                    }
                ),
                flush=True,
            )
    return sorted(results, key=lambda item: item["index"])


def build_receipt(
    args,
    output,
    binary,
    hashes,
    dependency_metadata,
    after_hashes,
    binary_hash,
    binary_hash_after,
    head,
    status,
    ranges,
    workers,
    results,
    dense_result_value,
    aggregate_result,
    started,
):
    return {
        "schema": SCHEMA,
        "experiment": "cpu-libm",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commands": [result["command"] for result in results]
        + [dense_result_value["command"]]
        + [["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain", "--untracked-files=all"]],
        "sha256": hashes,
        "sha256_after": after_hashes,
        "dependencies": dependency_metadata,
        "test_binary_sha256": binary_hash,
        "test_binary_sha256_after": binary_hash_after,
        "git": {"head": head, "dirty": bool(status), "status": status.splitlines()},
        "machine": machine_info(),
        "binary": os.path.relpath(binary, ROOT),
        "invocation": {
            "arguments": {
                "test_binary": os.path.relpath(binary, ROOT),
                "partitions": args.partitions,
                "jobs": args.jobs,
                "sample_step": args.sample_step,
                "out": os.path.relpath(output, ROOT),
            },
            "cwd": ".",
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "environment": {
                key: os.environ[key]
                for key in ("CARGO_BUILD_JOBS", "RUSTFLAGS", "RUST_BACKTRACE")
                if key in os.environ
            },
        },
        "mode": "exhaustive" if args.sample_step == 1 else "dense_sample",
        "domain": {
            "start": 0,
            "end": F32_SPACE,
            "count": F32_SPACE,
            "sample_step": args.sample_step,
            "partition_count": args.partitions,
            "parallelism": workers,
            "expected_tested": sum(
                expected_samples(start, end, args.sample_step) for _, start, end in ranges
            ),
        },
        "partitions": results,
        "dense_f64": dense_result_value,
        "aggregate": aggregate_result,
        "wall_elapsed_ns": time.monotonic_ns() - started,
    }


def write_receipt(output, receipt):
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x") as destination:
            destination.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    except FileExistsError as error:
        raise RuntimeError(f"receipt already exists: {output}") from error


def run_experiment(args, output, binary):
    started = time.monotonic_ns()
    libm_root = find_libm_root()
    hashes, dependency_metadata = input_hashes(libm_root)
    binary_hash = sha256(binary)
    head = command_output(["git", "rev-parse", "HEAD"])
    status = command_output(["git", "status", "--porcelain", "--untracked-files=all"])
    ranges = partitions(args.partitions)
    validate_ranges(ranges)
    workers = min(args.jobs, args.partitions, 16)
    results = run_partitions(binary, ranges, args.sample_step, workers)
    dense_result_value = run_dense64(binary)
    print(
        json.dumps(
            {
                "dense_f64": dense_result_value["summary"],
                "returncode": dense_result_value["returncode"],
                "parse_error": dense_result_value["parse_error"],
            }
        ),
        flush=True,
    )
    after_hashes, _ = input_hashes(libm_root)
    binary_hash_after = sha256(binary)
    aggregate_result = aggregate(results, dense_result_value, args.sample_step)
    if hashes != after_hashes or binary_hash != binary_hash_after:
        aggregate_result["pass"] = False
        aggregate_result.setdefault("parse_errors", []).append("source changed during run")
    receipt = build_receipt(
        args,
        output,
        binary,
        hashes,
        dependency_metadata,
        after_hashes,
        binary_hash,
        binary_hash_after,
        head,
        status,
        ranges,
        workers,
        results,
        dense_result_value,
        aggregate_result,
        started,
    )
    write_receipt(output, receipt)
    print(json.dumps({"receipt": str(output), "pass": aggregate_result["pass"]}))
    return 0 if aggregate_result["pass"] else 1


def main():
    args = parse_arguments()
    validate_arguments(args)
    output, binary = validate_paths(args)
    return run_experiment(args, output, binary)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"cpu-libm could not run: {error}", file=sys.stderr)
        sys.exit(1)
