#!/usr/bin/env python3
"""Build E2 or E3 and write an immutable receipt for a GPU run."""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
HERE = Path("research/v05_attention")
CUDA = Path("crates/leone-cuda/cuda")
HARNESS = {"e2": "e2_decode_rows", "e3": "e3_flash_prefill"}
E2_SPLIT_RULE = "logical_fixed_tiles"
E2_LEGACY_TARGET_SPLITS = 32
GPU_FIELDS = (
    "name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,"
    "temperature.gpu,power.draw,utilization.gpu,memory.used"
)


def execute(command):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except OSError as error:
        return {"command": command, "returncode": 127, "stdout": "", "stderr": str(error)}


def resource_entry(name):
    return {"mangled_name": name, "name": name, "registers": None,
            "spill_store_bytes": 0, "spill_load_bytes": 0,
            "shared_memory_bytes": 0, "stack_frame_bytes": 0, "cmem_bytes": {}}


def resource_line(entry, line):
    patterns = {
        "registers": r"Used\s+(\d+)\s+registers",
        "spill_store_bytes": r"(\d+)\s+bytes spill stores",
        "spill_load_bytes": r"(\d+)\s+bytes spill loads",
        "shared_memory_bytes": r"(\d+)\s+bytes smem",
        "stack_frame_bytes": r"(\d+)\s+bytes stack frame",
    }
    for field, pattern in patterns.items():
        match = re.search(pattern, line)
        if match:
            entry[field] = int(match.group(1))
    for count, bank in re.findall(r"(\d+)\s+bytes cmem\[(\d+)\]", line):
        entry["cmem_bytes"][bank] = int(count)


def parse_ptxas(output):
    entries = {}
    current = None
    for line in output.splitlines():
        match = re.search(r"Compiling entry function '([^']+)'", line)
        if match:
            current = entries.setdefault(match.group(1), resource_entry(match.group(1)))
        properties = re.search(r"Function properties for\s+(\S+)", line)
        if properties:
            current = entries.get(properties.group(1))
        if current is not None:
            resource_line(current, line)
    if entries and shutil.which("c++filt"):
        names = list(entries)
        demangled = execute(["c++filt", *names])
        if demangled["returncode"] == 0:
            for name, readable in zip(names, demangled["stdout"].splitlines()):
                entries[name]["name"] = readable
    return list(entries.values())


def build(experiment, defines=()):
    directory = ROOT / "target/v05_attention"
    directory.mkdir(parents=True, exist_ok=True)
    binary = Path("target/v05_attention") / HARNESS[experiment]
    command = ["taskset", "-c", "16-31", "nvcc", "-O3", "-arch=sm_89", "-std=c++17",
               "-lineinfo", "-Xptxas", "-v", "-Xcompiler", "-fopenmp,-pthread",
               "-I", str(CUDA), "-o", str(binary), str(HERE / (HARNESS[experiment] + ".cu")), "-lcublasLt", "-lcublas"]
    command.extend(f"-D{define}" for define in defines)
    result = execute(command)
    for stream in ("stdout", "stderr"):
        (directory / f"{experiment}.build.{stream}").write_text(result[stream])
        print(result[stream], end="", file=sys.stderr)
    resources = parse_ptxas(result["stdout"] + "\n" + result["stderr"])
    return binary, result, resources


def source_hashes(experiment):
    paths = [HERE / (HARNESS[experiment] + ".cu"), HERE / "common.h",
             HERE / "run.py", CUDA / "ie_cuda.cu"]
    paths.extend(path.relative_to(ROOT) for path in sorted((ROOT / CUDA).glob("*.cuh")))
    return {str(path): hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        match = re.search(r"^model name\s*:\s*(.+)$", path.read_text(), re.MULTILINE)
        if match:
            return match.group(1)
    return platform.processor()


def gpu_snapshot():
    gpu = execute(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"])
    processes = execute(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv,noheader"])
    return {"gpu": gpu, "compute_processes": processes}


def snapshot_idle(snapshot):
    processes = snapshot["compute_processes"]
    return (snapshot["gpu"]["returncode"] == 0 and processes["returncode"] == 0
            and not processes["stdout"].strip())


def gpu_run(binary):
    command = ["taskset", "-c", "0-3,12-15", str(binary)]
    with open("/tmp/leone-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = gpu_snapshot()
        result = execute(command)
        after = gpu_snapshot()
    return result, {"before": before, "after": after,
                    "gpu_idle": snapshot_idle(before) and snapshot_idle(after)}


def equal_value(actual, expected):
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return type(actual) is type(expected) and actual == expected
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    return math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)


def check_fields(actual, expected, label, mismatches):
    for key, value in expected.items():
        if not equal_value(actual.get(key), value):
            mismatches.append(f"{label}.{key}: harness={actual.get(key)!r}, recomputed={value!r}")


def sample_summary(timing):
    samples = timing["samples_us"]
    if len(samples) != 5 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                or not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError("timing requires five finite positive samples")
    return {"median_us": statistics.median(samples), "min_us": min(samples), "max_us": max(samples)}


def e2_logical_splits(tokens, timing):
    tile, minimum = (timing[key] for key in ("tile_tokens", "min_split_tiles"))
    if any(type(value) is not int or value <= 0 for value in (tile, minimum)):
        raise ValueError("E2 split constants must be positive integers")
    tiles = (tokens + tile - 1) // tile
    return (tiles + minimum - 1) // minimum


def e2_span_splits(tokens, timing):
    tile, target, minimum = (timing[key] for key in ("tile_tokens", "target_splits", "min_split_tiles"))
    if any(type(value) is not int or value <= 0 for value in (tile, target, minimum)):
        raise ValueError("E2 split constants must be positive integers")
    tiles = (tokens + tile - 1) // tile
    split_tiles = max(minimum, (tiles + target - 1) // target)
    return (tiles + split_tiles - 1) // split_tiles


def e2_legacy_metadata(rows, suffix, timing):
    prefix_splits = e2_span_splits(131072, timing)
    suffix_splits = e2_span_splits(suffix, timing)
    counts = [prefix_splits + suffix_splits] * rows
    shared_tokens = 131072 + suffix if rows == 1 else 131072
    shared_items = (prefix_splits + suffix_splits) * 4 if rows == 1 else prefix_splits * 4
    private_items = 0 if rows == 1 else suffix_splits * rows * 4
    return counts, shared_tokens, shared_items, private_items, "span-local"


def e2_logical_metadata(rows, suffix, timing, mismatches):
    if timing.get("target_splits") != E2_LEGACY_TARGET_SPLITS:
        mismatches.append("E2 legacy target_splits metadata changed")
    prefix_splits = e2_logical_splits(131072, timing)
    suffix_splits = e2_logical_splits(suffix, timing)
    counts = [prefix_splits + suffix_splits] * rows
    shared_tokens = 131072 + suffix if rows == 1 else 131072
    tile_span = timing["tile_tokens"] * timing["min_split_tiles"]
    shared_splits = shared_tokens // tile_span
    shared_items = shared_splits * 4
    private_items = (counts[0] - shared_splits) * rows * 4
    return counts, shared_tokens, shared_items, private_items, "logical"


def e2_tree_nodes(first, end, timing):
    maximum = 1
    needed = (end - first + timing["target_splits"] - 1) // timing["target_splits"]
    while maximum < min(needed, timing["max_block_chunks"]):
        maximum *= 2
    nodes = []
    while first < end:
        block = maximum
        while block > end - first or first % block:
            block //= 2
        first += block
        nodes.append(block)
    return nodes


def e2_tree_blocks(first, end, timing):
    return len(e2_tree_nodes(first, end, timing))


def e2_tree_metadata(rows, suffix, timing, mismatches):
    check_fields(timing, {"max_block_chunks": 16, "target_splits": 32,
                         "min_split_tiles": 8, "tile_tokens": 32, "partial_planes": 3}, "E2.tree", mismatches)
    chunk_tokens = timing["tile_tokens"] * timing["min_split_tiles"]
    shared_tokens = 131072 + suffix if rows == 1 else 131072
    shared_end = shared_tokens // chunk_tokens
    private_start = (shared_tokens + chunk_tokens - 1) // chunk_tokens
    end = (131072 + suffix + chunk_tokens - 1) // chunk_tokens
    shared = e2_tree_blocks(0, shared_end, timing) + int(private_start != shared_end)
    private = e2_tree_blocks(private_start, end, timing)
    return [shared + private] * rows, shared_tokens, shared * 4, private * rows * 4, "chunk tree"


def e2_split_metadata(rows, suffix, timing, mismatches):
    split_rule = timing.get("split_rule")
    if split_rule is None:
        return e2_legacy_metadata(rows, suffix, timing)
    if split_rule == "logical_chunk_tree":
        return e2_tree_metadata(rows, suffix, timing, mismatches)
    if split_rule != E2_SPLIT_RULE:
        raise ValueError(f"unsupported E2 split rule: {split_rule!r}")
    return e2_logical_metadata(rows, suffix, timing, mismatches)


def e2_tree_stack_bytes(timing, mismatches):
    if timing.get("split_rule") != "logical_chunk_tree":
        return 0
    rows = timing["rows"]
    shared = timing["shared_tokens"] // 256
    end = (131072 + timing["suffix_tokens"] + 255) // 256
    nodes = e2_tree_nodes(0, shared, timing) + e2_tree_nodes(shared, end, timing)
    shared_bytes = rows * 4 * 256 * 4 + 2 * 32 * 256 * 2 + 2 * rows * 4 * 258 * 4
    global_tree = rows > 4 and shared_bytes > 99 * 1024
    states = sum(node // 8 + node // 16 for node in nodes) if global_tree else 0
    byte_count = 2 * rows * 16 * states * 258 * 4
    check_fields(timing, {"tree_stack_bytes_per_call": byte_count}, "E2.tree", mismatches)
    return byte_count


def e2_timing(timing, mismatches):
    rows, suffix = timing["rows"], timing["suffix_tokens"]
    if rows not in (1, 5) or suffix not in (0, 512, 1024):
        raise ValueError("unexpected E2 timing shape")
    counts, shared_tokens, shared_items, private_items, rule_name = e2_split_metadata(
        rows, suffix, timing, mismatches)
    if timing.get("split_counts") != counts:
        mismatches.append(f"E2 split counts differ from the frozen {rule_name} split rule")
    metadata = {"prefix_tokens": 131072, "shared_tokens": shared_tokens,
                "layers": 8, "warmup_passes": 2, "repetitions": 5, "shared_work_items": shared_items,
                "private_work_items": private_items, "grid_size": shared_items + private_items,
                "split_capacity": counts[0]}
    check_fields(timing, metadata, "E2.shape", mismatches)
    result = sample_summary(timing)
    byte_count = (2 * 4 * 256 * 2 * (131072 + rows * suffix) + 2 * 16 * sum(counts) * 258 * 4
                  + e2_tree_stack_bytes(timing, mismatches))
    result.update(bytes_per_call=byte_count, effective_tb_s=byte_count / (result["median_us"] * 1e6))
    check_fields(timing, result, "E2.timing", mismatches)
    return dict(result, rows=rows, suffix_tokens=suffix)


def e2_performance_shapes(indexed):
    shapes = []
    for suffix in (0, 512, 1024):
        single, batch = indexed.get((1, suffix)), indexed.get((5, suffix))
        if single is None or batch is None:
            continue
        shapes.append({"suffix_tokens": suffix, "rate_pass": batch["effective_tb_s"] >= 0.8,
                       "time_pass": batch["median_us"] <= 1.1 * single["median_us"],
                       "time_ratio": batch["median_us"] / single["median_us"]})
    return shapes


def e2_performance(timings, complete):
    indexed = {(item["rows"], item["suffix_tokens"]): item for item in timings}
    shapes = e2_performance_shapes(indexed)
    passed = complete and len(timings) == 6 and len(indexed) == 6 and len(shapes) == 3
    passed = passed and all(shape["rate_pass"] and shape["time_pass"] for shape in shapes)
    return passed, {"minimum_tb_s": 0.8, "maximum_time_ratio": 1.1, "shapes": shapes}


def e3_timing(timing, mismatches):
    check_fields(timing, {"tokens": 32768, "start_position": 0, "capacity": 32768, "heads": 16,
                          "kv_heads": 4, "head_dim": 256, "warmup_calls": 2, "repetitions": 5},
                 "E3.shape", mismatches)
    result = sample_summary(timing)
    flops = 4 * 256 * 16 * 32768 * 32769 // 2
    result.update(flops=flops, tflops=flops / (result["median_us"] * 1e6))
    check_fields(timing, result, "E3.timing", mismatches)
    return result


def e3_performance(timings, complete):
    band = "unmeasured"
    passed = False
    if complete and len(timings) == 1:
        rate = timings[0]["tflops"]
        band = "adopt" if rate >= 60 else "adopt_and_report" if rate >= 40 else "bounded_cublaslt_fallback_and_report"
        passed = rate >= 40
    return passed, {"adopt_tflops": 60, "adopt_and_report_tflops": 40, "band": band}


def required_checks(experiment):
    names = {"oracle_self_test"}
    if experiment == "e3":
        return names | {"small_causal", "chunk_offset", "two_span_chunk", "causal_32k"}
    names.update(("planner_self_test", "mixed_spans"))
    for suffix in (0, 512, 1024):
        for rows in (1, 5):
            names.add(f"prefix_131072_rows_{rows}_suffix_{suffix}")
    for mode, rows in (("shared_zero", range(5)), ("reversed", range(5)),
                       ("removed", (0, 2, 4)), ("alone", range(5))):
        names.update(f"mixed_spans/{mode}/row_{row}" for row in rows)
    names.update(f"prefix_131072_rows_5_suffix_512/shared_zero/row_{row}" for row in range(5))
    return names


def oracle_self_test_pass(check):
    maximum = check.get("max_abs_error")
    return isinstance(maximum, (int, float)) and math.isfinite(maximum) and 0 <= maximum <= 1e-12


def finite_oracle_errors(maximum, mean):
    return all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in (maximum, mean))


def oracle_check_pass(check, experiment):
    if check.get("name") == "oracle_self_test":
        return oracle_self_test_pass(check)
    if check.get("kind") != "oracle":
        return check.get("pass") is True
    maximum, mean = check.get("max_abs_error"), check.get("mean_abs_error")
    if not finite_oracle_errors(maximum, mean):
        return False
    return (check.get("finite") is True and maximum <= (1e-5 if experiment == "e2" else 2e-3)
            and (experiment == "e2" or mean <= 1e-4))


def oracle_rows_valid(check, experiment):
    name = check["name"]
    if name in ("oracle_self_test", "planner_self_test") or "/" in name:
        return True
    if check.get("kind") != "oracle" or check.get("checked_heads") != 16:
        return False
    rows = check.get("checked_rows", [])
    if check.get("checked_elements") != len(rows) * 16 * 256:
        return False
    if experiment == "e2":
        return e2_oracle_rows_valid(name, rows)
    return e3_oracle_rows_valid(name, rows)


def e2_oracle_rows_valid(name, rows):
    match = re.fullmatch(r"prefix_131072_rows_([15])_suffix_(0|512|1024)", name)
    count = 5 if name == "mixed_spans" else int(match.group(1)) if match else 0
    return rows == list(range(count)) and count > 0


def e3_oracle_rows_valid(name, rows):
    if name in ("small_causal", "chunk_offset", "two_span_chunk"):
        return rows == list(range(1000 if name == "small_causal" else 300))
    fixed = {0, 1, 31, 32, 63, 64, 65, 4095, 4096, 16383, 16384, 32766, 32767}
    return (name == "causal_32k" and len(rows) == len(set(rows)) == 32 and fixed.issubset(rows)
            and all(isinstance(row, int) and 0 <= row < 32768 for row in rows))


def correctness_coverage(checks, experiment):
    names = [check["name"] for check in checks]
    required = required_checks(experiment)
    coverage = required == set(names) and len(names) == len(set(names))
    return coverage and all(oracle_rows_valid(check, experiment) for check in checks)


def correctness_checks(checks, experiment, mismatches):
    oracle_ok = True
    checks_ok = True
    for check in checks:
        passed = oracle_check_pass(check, experiment)
        if passed != check.get("pass"):
            mismatches.append(f"{check['name']}.pass differs from frozen tolerance")
        checks_ok = checks_ok and passed
        if check.get("kind") == "oracle" or check["name"] == "oracle_self_test":
            oracle_ok = oracle_ok and passed
    return oracle_ok, checks_ok


def quality_summary(result, experiment, mismatches):
    checks = result["checks"]
    complete = result.get("correctness_complete") is True
    coverage = correctness_coverage(checks, experiment)
    if complete and not coverage:
        mismatches.append("correctness_complete requires all named checks without duplicates")
    oracle_ok, checks_ok = correctness_checks(checks, experiment, mismatches)
    base = complete and coverage
    return {"oracle_pass": base and oracle_ok, "correctness_pass": base and checks_ok}


def compare_criteria(actual, expected, mismatches):
    simple = {key: value for key, value in expected.items() if key != "shapes"}
    check_fields(actual, simple, "criteria", mismatches)
    if "shapes" not in expected:
        return
    if len(actual.get("shapes", [])) != len(expected["shapes"]):
        mismatches.append("criteria.shapes length mismatch")
        return
    for left, right in zip(actual["shapes"], expected["shapes"]):
        check_fields(left, right, "criteria.shape", mismatches)


def recompute(result, experiment):
    mismatches = []
    if result.get("experiment") != experiment.upper() or result.get("mode") != "both":
        mismatches.append("runner requires the matching experiment in default mode")
    tolerances = {"max_abs_error": 1e-5, "bitwise": 0} if experiment == "e2" else {
        "max_abs_error": 2e-3, "mean_abs_error": 1e-4}
    check_fields(result.get("tolerances", {}), tolerances, "tolerances", mismatches)
    timing_function = e2_timing if experiment == "e2" else e3_timing
    timings = [timing_function(timing, mismatches) for timing in result["timings"]]
    performance_function = e2_performance if experiment == "e2" else e3_performance
    performance, criteria = performance_function(timings, result.get("timing_complete") is True)
    compare_criteria(result.get("criteria", {}), criteria, mismatches)
    summary = quality_summary(result, experiment, mismatches)
    summary.update(performance_pass=performance,
                   overall_pass=summary["correctness_pass"] and performance and not result["errors"])
    check_fields(result.get("summary", {}), summary, "summary", mismatches)
    return dict(summary, timings=timings, criteria=criteria,
                harness_values_match=not mismatches, mismatches=mismatches)


def reject_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def decode_result(run, experiment):
    try:
        result = json.loads(run["stdout"], parse_constant=reject_constant)
        if not isinstance(result, dict):
            raise ValueError("harness output must be one JSON object")
        summary = recompute(result, experiment)
        return result, summary
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        return locals().get("result"), {"oracle_pass": False, "overall_pass": False,
            "harness_values_match": False, "mismatches": [f"invalid harness result: {error}"]}


def write_receipt(directory, experiment, receipt):
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{timestamp}-{experiment}.json"
    with path.open("x") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")
    return path


def validate_defines(parser, defines):
    for define in defines:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(=.+)?", define):
            parser.error(f"invalid macro definition: {define!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=HARNESS)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--build-only", action="store_true", help="compile without GPU queries or execution")
    parser.add_argument("--define", action="append", default=[], metavar="NAME=VALUE",
                        help="pass a macro definition to nvcc; repeat for multiple definitions")
    args = parser.parse_args()
    validate_defines(parser, args.define)
    hashes = source_hashes(args.experiment)
    binary, compilation, resources = build(args.experiment, args.define)
    if args.build_only:
        print(json.dumps({"build": compilation["command"], "returncode": compilation["returncode"],
                          "compiler_resources": resources}, indent=2))
        return int(compilation["returncode"] != 0)
    if compilation["returncode"]:
        return 1
    commit = execute(["git", "rev-parse", "HEAD"])
    status = execute(["git", "status", "--porcelain"])
    nvcc = execute(["nvcc", "--version"])
    run, gpu = gpu_run(binary)
    print(run["stderr"], end="", file=sys.stderr)
    result, summary = decode_result(run, args.experiment)
    if source_hashes(args.experiment) != hashes:
        summary["harness_values_match"] = False
        summary["mismatches"].append("source files changed during build or run")
    metadata_ok = commit["returncode"] == 0 and status["returncode"] == 0
    receipt = {"schema": "leone-v05-experiment-1", "experiment": args.experiment.upper(),
               "commands": {"build": compilation["command"], "run": run["command"]},
               "command_lines": {"build": shlex.join(compilation["command"]), "run": shlex.join(run["command"])},
               "git": {"commit": commit["stdout"].strip(), "dirty": bool(status["stdout"]),
                       "status_porcelain": status["stdout"], "metadata_ok": metadata_ok},
               "source_sha256": hashes, "nvcc_version": nvcc, "host_cpu_model": cpu_model(),
               "nvidia_smi": gpu, "gpu_idle": gpu["gpu_idle"], "build": compilation,
               "compiler_resources": resources, "run": run, "result": result, "summary": summary}
    directory = args.out_dir or ROOT / "receipts/v0.5-experiments" / args.experiment.upper()
    path = write_receipt(directory, args.experiment, receipt)
    print(path)
    failed = run["returncode"] != 0 or summary["oracle_pass"] is not True or not summary["harness_values_match"]
    return int(failed or not metadata_ok)


if __name__ == "__main__":
    sys.exit(main())
