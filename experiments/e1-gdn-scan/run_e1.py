#!/usr/bin/env python3
import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
HARNESS = "experiments/e1-gdn-scan/e1_harness.cu"
SOURCES = ["crates/leone-cuda/cuda/gdn_scan.cuh",
           "crates/leone-cuda/cuda/hybrid.cuh", HARNESS,
           "experiments/e1-gdn-scan/run_e1.py"]
KERNELS = ("causal_conv_rows", "recurrent_gate_prepass", "gated_delta_scan")
GPU_FIELDS = ("name", "driver_version", "pstate", "clocks.sm", "clocks.mem",
              "clocks.max.sm", "power.draw", "temperature.gpu", "utilization.gpu")
LOCK = "/tmp/leone-gpu.lock"


class Runner:
    def __init__(self):
        self.commands = []

    def run(self, args, *, allow_failure=False):
        self.commands.append(args)
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
        if result.returncode and not allow_failure:
            raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr.strip()}")
        return result


def file_sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resource_report(log, runner, *, kernels=KERNELS, counts=(1, 1, 2)):
    resources = []
    current = None
    for line in log.splitlines():
        match = re.search(r"Function properties for\s+(.+)", line)
        if match:
            name = match[1].strip().strip("'\"")
            current = {"mangled_name": name} if any(k in name for k in kernels) else None
            if current is not None:
                resources.append(current)
        if current is None:
            continue
        match = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, "
                          r"(\d+) bytes spill loads", line)
        if match:
            current.update(zip(("stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes"),
                               map(int, match.groups())))
        match = re.search(r"Used (\d+) registers", line)
        if match:
            current["registers"] = int(match[1])
            shared = re.search(r"(\d+) bytes smem", line)
            current["static_shared_memory_bytes"] = int(shared[1]) if shared else 0
            current = None
    return validate_resources(resources, runner, kernels=kernels, counts=counts)


def validate_resources(resources, runner, *, kernels=KERNELS, counts=(1, 1, 2)):
    required = {"registers", "stack_frame_bytes", "spill_stores_bytes",
                "spill_loads_bytes", "static_shared_memory_bytes"}
    actual_counts = tuple(sum(kernel in r["mangled_name"] for r in resources) for kernel in kernels)
    if actual_counts != counts or any(not required <= r.keys() for r in resources):
        raise RuntimeError("incomplete ptxas resource report")
    for resource in resources:
        name = resource["mangled_name"]
        resource["demangled_name"] = (
            runner.run(["cu++filt", name]).stdout.strip() if shutil.which("cu++filt") else None)
    return resources


def gpu_state(runner):
    result = runner.run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                         "--format=csv,noheader,nounits"])
    rows = list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    if not rows or any(len(row) != len(GPU_FIELDS) for row in rows):
        raise RuntimeError("invalid nvidia-smi GPU sample")
    return [{key: value.strip() for key, value in zip(GPU_FIELDS, row)} for row in rows]


def compute_apps(runner):
    result = runner.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                         "--format=csv,noheader"])
    apps = []
    for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
        if len(row) != 2:
            raise RuntimeError("invalid nvidia-smi process sample")
        apps.append({"pid": row[0].strip(), "process_name": Path(row[1].strip()).name})
    return apps


def json_lines(output):
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def sample_statistics(samples, *, count=5, percentiles=()):
    if (not isinstance(samples, list) or len(samples) != count
            or any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in samples)):
        label = "five" if count == 5 else str(count)
        raise RuntimeError(f"timing requires {label} finite, positive samples")
    result = {"median": statistics.median(samples), "minimum": min(samples), "maximum": max(samples)}
    if percentiles:
        quantiles = statistics.quantiles(samples, n=100, method="inclusive")
        result.update({f"p{p}": quantiles[p - 1] for p in percentiles})
        result["sample_count"] = len(samples)
    return result


def timing_rows(output, columns):
    measurements = json_lines(output)
    if len(measurements) != 2 or {m.get("row") for m in measurements} != {"a", "b"}:
        raise RuntimeError("timing output must contain rows a and b")
    for measurement in measurements:
        if measurement.get("columns") != columns or measurement.get("status") != 0:
            raise RuntimeError("invalid timing columns or nonzero status")
        validate_samples(measurement)
    return {m["row"]: m for m in measurements}


def validate_samples(measurement):
    samples = measurement["samples_us"]
    expected = {"scan_total", "complete_total"}
    if measurement["row"] == "a":
        expected |= {"scan_per_row", "complete_per_row"}
    if set(samples) != expected:
        raise RuntimeError("incomplete timing samples")
    measurement["statistics_us"] = {key: sample_statistics(value) for key, value in samples.items()}


def run_timing(runner, binary):
    with open(LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        apps = compute_apps(runner)
        before = gpu_state(runner)
        result = runner.run(["taskset", "-c", "0-3,12-15", binary, "time"])
        after = gpu_state(runner)
    return {"compute_apps_before": apps, "before": before, "after": after,
            "measurements": timing_rows(result.stdout, 64)}


def row_results(timings, check, resources):
    rows = {"a": {}, "b": {}}
    for columns, timing in timings.items():
        for row, metric, threshold in (("a", "scan_per_row", 1.5), ("b", "complete_total", 40.0)):
            median = timing["measurements"][row]["statistics_us"][metric]["median"]
            rows[row][columns] = {"statistic": {"metric": metric, "median_us": median},
                                  "threshold": {"maximum_us": threshold}, "pass": median <= threshold}
    bitwise = bool(check["cases"]) and all(case.get("bitwise") is True for case in check["cases"])
    rows["c"] = {"statistic": {"exit_code": check["exit_code"], "all_cases_bitwise": bitwise},
                 "threshold": "exit 0 and every case bitwise", "pass": check["exit_code"] == 0 and bitwise}
    spills = [{key: resource[key] for key in ("mangled_name", "spill_stores_bytes", "spill_loads_bytes")}
              for resource in resources]
    rows["d"] = {"statistic": spills, "threshold": {"spill_stores_bytes": 0, "spill_loads_bytes": 0},
                 "pass": all(r["spill_stores_bytes"] == r["spill_loads_bytes"] == 0 for r in resources)}
    return rows


def measure(runner):
    with tempfile.TemporaryDirectory(prefix="leone-e1-", dir="/tmp") as directory:
        binary = os.path.relpath(Path(directory) / "e1_harness", ROOT)
        build = runner.run(["taskset", "-c", "16-31", "nvcc", "-arch=sm_89", "-O3", "--std=c++17",
                            "-Xcompiler=-fPIC", "-Xptxas", "-v", HARNESS, "-o", binary])
        resources = resource_report(build.stdout + build.stderr, runner)
        result = runner.run(["taskset", "-c", "16-31", "flock", LOCK, binary, "check"], allow_failure=True)
        if result.returncode and not result.stderr.startswith("case="):
            raise RuntimeError(f"check could not run: {result.stderr.strip()}")
        check = {"exit_code": result.returncode, "cases": json_lines(result.stdout), "stderr": result.stderr}
        if result.returncode == 0 and not check["cases"]:
            raise RuntimeError("check produced no cases")
        timings = {"64": run_timing(runner, binary)}
    return resources, check, timings


def main():
    parser = argparse.ArgumentParser(description="Build and measure E1; write a generated receipt.")
    parser.add_argument("--out", type=Path, default=Path("receipts/v0.5-experiments/E1"))
    args = parser.parse_args()
    runner = Runner()
    hashes = {source: file_sha256(ROOT / source) for source in SOURCES}
    head = runner.run(["git", "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(runner.run(["git", "status", "--porcelain", "--untracked-files=all"]).stdout.strip())
    version = runner.run(["nvcc", "--version"]).stdout.splitlines()
    version_line = next(line for line in version if "release" in line)
    resources, check, timings = measure(runner)
    if any(file_sha256(ROOT / source) != digest
           for source, digest in hashes.items()):
        raise RuntimeError("experiment sources changed during the run")
    rows = row_results(timings, check, resources)
    receipt = {
        "schema": "leone.v0.5-experiment.v1", "experiment": "E1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commands": runner.commands, "sha256": hashes, "git": {"head": head, "dirty": dirty},
        "nvcc_version": version_line,
        "check_oracle": "chained one-row recurrent_rows launches per sequence on separate state copies",
        "gpu": [{"name": gpu["name"], "driver": gpu["driver_version"]} for gpu in timings["64"]["before"]],
        "design_columns": 64, "resource_report": resources, "check": check, "timings": timings,
        "timing_lock": {"method": "fcntl.flock LOCK_EX", "path": LOCK,
                        "scope": "compute apps, GPU before, time, GPU after"},
        "rows": rows,
    }
    output = ROOT / args.out
    output.mkdir(parents=True, exist_ok=True)
    (output / "e1-receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print_results(rows)
    return 0


def print_results(rows):
    for row, entries in rows.items():
        if row in ("a", "b"):
            for columns, entry in entries.items():
                print(f"({row}) columns={columns}: {'PASS' if entry['pass'] else 'FAIL'} "
                      f"median={entry['statistic']['median_us']:.6g} us")
        else:
            print(f"({row}): {'PASS' if entries['pass'] else 'FAIL'}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, StopIteration) as error:
        print(f"E1 could not run: {error}", file=sys.stderr)
        sys.exit(1)
