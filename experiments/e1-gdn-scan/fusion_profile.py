#!/usr/bin/env python3
"""Profile hybrid fusion in two release binaries and write a development receipt.

Build with leone-gpu-run --no-lock --mem 32G -- python3 <script> --build-only.
Profile with leone-gpu-run --mem 48G -- python3 <script>.
The caller holds the GPU lock throughout profiling. This script never takes it.
"""

import argparse
from collections import Counter, defaultdict
import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import sys
import time

from run_e1 import compute_apps, file_sha256, gpu_state


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().relative_to(ROOT).as_posix()
WORK = ROOT / "target/e1-fusion"
RECEIPT = ROOT / "receipts/v0.5-experiments/E1/fusion/fusion-receipt.json"
MODEL = ROOT / "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"
COMMITS = {"before": "c39c36d0", "after": "1281909e"}
ISOLATED_COMMITS = {"before": "cdddf87ae00454f3f2899537c70d6ccd95c807b1",
                    "after": "6fae4440f6578d0559d244508ba2e9de22ade9b5"}
GEOMETRY = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ",
            "registersPerThread", "staticSharedMemory", "dynamicSharedMemory")
OPS = ("sigmoid_gate", "gated_rms_norm", "head_norm_rope")
TIMING_CPUS = {0, 1, 2, 3, 12, 13, 14, 15}
BUILD_INPUTS = ("Cargo.toml", "Cargo.lock", "crates", "build-support", ".cargo",
                "rust-toolchain.toml")
PROMPT = "The capital of France is"
TOKENS = 20
VALIDATE = "leone_hybrid::validate_inputs_kernel"
ARGMAX = "argmax_reduce_kernel"
NSYS_ENV = {"DEBUGINFOD_URLS": ""}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        output.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def portable(value, root):
    """Return value with absolute paths under root made relative and the home directory written as ~."""
    if isinstance(value, dict):
        return {key: portable(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item, root) for item in value]
    if not isinstance(value, str):
        return value
    value = re.sub(re.escape(str(root)) + "/", "", value)
    value = re.sub(re.escape(str(root)) + r"(?![\w.-])", ".", value)
    return re.sub(re.escape(str(Path.home())) + r"(?![\w.-])", "~", value)


def artifact(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": file_sha256(path),
            "bytes": path.stat().st_size}


class Runner:
    def __init__(self):
        self.commands = []

    def run(self, args, *, cwd=ROOT, env=None, log=None):
        args = list(map(str, args))
        entry = {"argv": args, "cwd": str(cwd.relative_to(ROOT)) or ".",
                 "environment": env or {}, "started_utc": utc_now()}
        self.commands.append(entry)
        print("run:", " ".join(args), flush=True)
        result = subprocess.run(args, cwd=cwd, env=os.environ | (env or {}),
                                capture_output=True, text=True)
        entry.update(returncode=result.returncode, finished_utc=utc_now())
        if log:
            log.with_suffix(".stdout.txt").write_text(result.stdout)
            log.with_suffix(".stderr.txt").write_text(result.stderr)
        require(result.returncode == 0, f"command failed: {args}: {result.stderr[-4000:]}")
        return result


def git_state(runner, requested):
    head = runner.run(["git", "rev-parse", "HEAD"]).stdout.strip()
    commits = {key: runner.run(["git", "rev-parse", ref + "^{commit}"]).stdout.strip()
               for key, ref in requested.items()}
    changed = runner.run(["git", "status", "--porcelain", "--untracked-files=all",
                          "--", *BUILD_INPUTS]).stdout
    require(head not in commits.values() or not changed.strip(), "build inputs differ from HEAD")
    status = runner.run(["git", "status", "--porcelain", "--untracked-files=all"]).stdout
    return {"head": head, "commits": commits, "dirty": bool(status.strip()),
            "status": status.splitlines(), "build_inputs_clean": not bool(changed.strip())}


def build_binary(runner, work, tree, source):
    target = work / tree / "target"
    env = {"CARGO_BUILD_JOBS": "6", "CARGO_TARGET_DIR": str(target)}
    if source != ROOT:
        # An archive must not discover the enclosing worktree's HEAD.
        env["GIT_CEILING_DIRECTORIES"] = str(source.parent)
    runner.run(["taskset", "-c", "16-31", "cargo", "+1.92", "build", "--locked",
                "--release", "-p", "leone-cli"], cwd=source, env=env,
               log=work / (tree + "-build"))
    return artifact(target / "release/leone")


def build_source(runner, work, tree, commit, head):
    if commit == head:
        return ROOT, None
    source = work / tree / "source"
    require(not source.exists(), f"archive directory already exists: {source}")
    source.mkdir(parents=True)
    archive = work / (tree + ".tar")
    runner.run(["git", "archive", "--format=tar", "-o", archive, commit])
    runner.run(["tar", "-xf", archive, "-C", source])
    return source, artifact(archive)


def build_binaries(runner, args, state):
    require(not args.build.exists(), f"build manifest already exists: {args.build}")
    binaries, archives, source_hashes = {}, {}, {}
    for tree, commit in state["commits"].items():
        source, archives[tree] = build_source(runner, args.work, tree, commit, state["head"])
        source_hashes[tree] = file_sha256(source / "crates/leone-cuda/cuda/hybrid.cuh")
        binaries[tree] = build_binary(runner, args.work, tree, source)
    require(git_state(runner, args.commits)["commits"] == state["commits"], "commits changed during build")
    write_json(args.build, {"git": state, "binaries": binaries, "archive": archives["before"],
                           "archives": archives, "hybrid_source_sha256": source_hashes,
                           "commands": runner.commands, "created_utc": utc_now()})
    print(f"built both binaries: {args.build}", flush=True)


def process_ancestors():
    ancestors = set()
    pid = os.getpid()
    while pid:
        ancestors.add(pid)
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        pid = int(fields[1])
    return ancestors


def execution_scope(build_only):
    cgroup = Path("/proc/self/cgroup").read_text().strip()
    relative = cgroup.split("::", 1)[1]
    limit = (Path("/sys/fs/cgroup") / relative.lstrip("/") / "memory.max").read_text().strip()
    require(limit != "max", "run through leone-gpu-run with a memory cap")
    require(int(limit) <= (32 if build_only else 48) * 1024**3, "memory cap exceeds task limit")
    # The user slice names carry the numeric user id.
    result = {"cgroup": re.sub(r"(user[-@])\d+", r"\1<uid>", cgroup), "memory_max_bytes": int(limit)}
    if not build_only:
        inode = Path("/tmp/leone-gpu.lock").stat().st_ino
        locks = [line for line in Path("/proc/locks").read_text().splitlines()
                 if re.search(rf":{inode} 0 EOF$", line) and "->" not in line]
        require(any(int(line.split()[4]) in process_ancestors() for line in locks),
                "caller must hold /tmp/leone-gpu.lock through leone-gpu-run")
        result["gpu_lock"] = {"path": "/tmp/leone-gpu.lock", "holders": locks,
                              "method": "caller flock; no nested lock"}
    return result


def core_counters():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields[0] in {f"cpu{cpu}" for cpu in TIMING_CPUS}:
            ticks = list(map(int, fields[1:9]))
            result[fields[0]] = (sum(ticks), ticks[3] + ticks[4])
    return result


def thread_counter(path):
    try:
        text = path.read_text()
        fields = text.rsplit(")", 1)[1].split()
        return {"ticks": int(fields[11]) + int(fields[12]), "cpu": int(fields[36]),
                "start": int(fields[19]), "comm": text.split("(", 1)[1].rsplit(")", 1)[0]}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def thread_counters():
    result = {}
    for path in Path("/proc").glob("[0-9]*/task/[0-9]*/stat"):
        counter = thread_counter(path)
        if counter is not None:
            result[(int(path.parts[2]), int(path.parts[4]))] = counter
    return result


def busy_threads(before, after, elapsed):
    busy = []
    for key in before.keys() & after.keys():
        first, last = before[key], after[key]
        percent = 100 * (last["ticks"] - first["ticks"]) / os.sysconf("SC_CLK_TCK") / elapsed
        if (first["start"] == last["start"] and percent >= 20
                and {first["cpu"], last["cpu"]} & TIMING_CPUS and key[0] != os.getpid()):
            busy.append({"pid": key[0], "tid": key[1], "comm": last["comm"],
                         "cpu_before": first["cpu"], "cpu_after": last["cpu"],
                         "cpu_percent": percent})
    return busy


def cpu_timing_lock_holders():
    lock = Path("/tmp/leone-cpu-timing.lock")
    if not lock.exists():
        return []
    inode = lock.stat().st_ino
    return [line for line in Path("/proc/locks").read_text().splitlines()
            if re.search(rf":{inode} 0 EOF$", line) and "->" not in line]


def cpu_sample():
    cores_before, threads_before = core_counters(), thread_counters()
    started = time.monotonic()
    time.sleep(1)
    threads_after, cores_after = thread_counters(), core_counters()
    elapsed = time.monotonic() - started
    busy_percent = {}
    for cpu, (total, idle) in cores_after.items():
        total_delta = total - cores_before[cpu][0]
        idle_delta = idle - cores_before[cpu][1]
        busy_percent[cpu] = 100 * (total_delta - idle_delta) / max(total_delta, 1)
    return {"timestamp_utc": utc_now(), "sample_seconds": elapsed,
            "core_busy_percent": busy_percent,
            "foreign_cpu_bound_threads": busy_threads(threads_before, threads_after, elapsed),
            "cpu_timing_lock_holders": cpu_timing_lock_holders(),
            "load_average": list(os.getloadavg())}


def wait_for_timing_cores():
    started = time.monotonic()
    samples = []
    while True:
        sample = cpu_sample()
        samples.append(sample)
        busy = bool(sample["foreign_cpu_bound_threads"] or sample["cpu_timing_lock_holders"])
        elapsed = time.monotonic() - started
        if not busy or elapsed >= 600:
            return {"wait_seconds": elapsed, "proceeded_while_busy": busy, "samples": samples}
        print(f"timing cores busy; waiting ({elapsed:.1f}s of 600s)", flush=True)
        time.sleep(min(10, 600 - elapsed))


def kernel_rows(database):
    query = """
        SELECT k.start, k.end, k.globalPid, k.deviceId, k.contextId, k.streamId,
               s.value AS name, k.correlationId,
               k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
               k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        ORDER BY k.start, k.end
    """
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(query)]
        count = connection.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    require(rows and len(rows) == count, "missing kernels or StringIds in trace")
    return rows


def kernel_name(row):
    return row["name"].split("(", 1)[0].split()[-1].removeprefix("<unnamed>::")


def op_name(row, tree):
    suffixes = ("_kernel",) if tree == "before" else ("_kernel", "_fused_kernel")
    names = {"leone_hybrid::" + op + suffix: op for op in OPS for suffix in suffixes}
    return names.get(kernel_name(row))


def stream_key(row):
    return tuple(row[key] for key in ("globalPid", "deviceId", "contextId", "streamId"))


def attribute_stream(stream, tree):
    validations = 0
    for index, row in enumerate(stream):
        row["op"] = op_name(row, tree)
        row["gap_ns"] = row["start"] - stream[index - 1]["end"] if index else None
        require(row["end"] > row["start"], "nonpositive kernel duration")
        require(row["gap_ns"] is None or row["gap_ns"] >= 0, "overlapping kernels on one stream")
        if kernel_name(row) == VALIDATE:
            require(index + 1 < len(stream), "unexpected validation launch")
            row["op"] = op_name(stream[index + 1], tree)
            require(row["op"] is not None, "validation launch cannot be attributed to the next kernel")
            require(kernel_name(stream[index + 1]) == "leone_hybrid::" + row["op"] + "_kernel",
                    "validation launch precedes a fused kernel")
            validations += 1
        elif row["op"] and kernel_name(row) == "leone_hybrid::" + row["op"] + "_kernel":
            require(index > 0 and kernel_name(stream[index - 1]) == VALIDATE,
                    "compute kernel lacks immediately preceding validation")
    return validations


def attribute_kernels(rows, tree):
    streams = defaultdict(list)
    for row in rows:
        streams[stream_key(row)].append(row)
    counts = [attribute_stream(stream, tree) for stream in streams.values()]
    return {"validation_launches_in_entire_trace": sum(counts),
            "unattributed_validation_launches": 0, "trace_stream_count": len(streams)}


def launch_metrics(rows, steps):
    require(all(row["gap_ns"] is not None for row in rows), "decode launch has no previous kernel")
    kernel_ns = sum(row["end"] - row["start"] for row in rows)
    gap_ns = sum(row["gap_ns"] for row in rows)
    return {"kernel_total_ns": kernel_ns, "kernel_us_per_decode_step": kernel_ns / steps / 1000,
            "gap_total_ns": gap_ns, "gap_us_per_decode_step": gap_ns / steps / 1000,
            "launch_count": len(rows), "launches_per_decode_step": len(rows) / steps}


def kernel_identity(row):
    return kernel_name(row), tuple(row[field] for field in GEOMETRY)


def op_kernel_metrics(rows, steps):
    grouped = defaultdict(list)
    for row in rows:
        if row["op"]:
            grouped[(row["op"], kernel_identity(row))].append(row)
    result = {op: [] for op in OPS}
    for (op, (name, geometry)), launches in sorted(grouped.items()):
        metrics = launch_metrics(launches, steps)
        metrics["kernel_us_per_launch"] = metrics["kernel_total_ns"] / len(launches) / 1000
        result[op].append({"kernel": name, "geometry": dict(zip(GEOMETRY, geometry)),
                           "metrics": metrics})
    return result


def op_launches(groups):
    fields = ("start", "end", "correlationId", "globalPid", "deviceId", "contextId", "streamId",
              "op", "gap_ns", *GEOMETRY)
    return [{"decode_step": index + 1, "kernel": kernel_name(row),
             "duration_ns": row["end"] - row["start"], **{field: row[field] for field in fields}}
            for index, group in enumerate(groups) for row in group if row["op"]]


def argmax_markers(rows):
    markers = [index for index, row in enumerate(rows) if kernel_name(row) == ARGMAX]
    require(len(markers) == TOKENS, f"expected {TOKENS} final argmax kernels, got {len(markers)}")
    require(markers[-1] == len(rows) - 1, "unexpected kernels after final argmax")
    for index in markers:
        require(index > 0 and kernel_name(rows[index - 1]) == "argmax_partial_kernel",
                "argmax reduction lacks its partial kernel")
        require(stream_key(rows[index - 1]) == stream_key(rows[index]), "argmax pair crosses streams")
    return markers


def decode_groups(rows):
    markers = argmax_markers(rows)
    groups = [rows[left + 1:right + 1] for left, right in zip(markers, markers[1:])]
    decode = [row for group in groups for row in group]
    require(len({stream_key(row) for row in decode + [rows[markers[0]]]} ) == 1,
            "decode must use one stream for argmax wall and kernel/gap reconciliation")
    return markers, groups, decode


def step_metrics(rows, tree):
    attribution = attribute_kernels(rows, tree)
    markers, groups, decode = decode_groups(rows)
    steps = len(groups)
    wall_ns = rows[markers[-1]]["end"] - rows[markers[0]]["end"]
    totals = launch_metrics(decode, steps)
    require(wall_ns == totals["kernel_total_ns"] + totals["gap_total_ns"],
            "kernel plus gap time does not equal the decode wall interval")
    ops = op_metrics(decode, groups)
    per_step = [one_step(group, rows[markers[index]]["end"], index)
                for index, group in enumerate(groups)]
    return {"decode_steps": steps, "argmax_count": len(markers),
            "prefill_and_setup_kernel_count": markers[0] + 1,
            "decode_start_ns": rows[markers[0]]["end"], "decode_end_ns": rows[markers[-1]]["end"],
            "profiled_wall_total_ns": wall_ns, "profiled_wall_us_per_decode_step": wall_ns / steps / 1000,
            "gpu_kernels": totals, "ops": ops, "steps": per_step, "attribution": attribution,
            "op_launches": op_launches(groups), "op_kernels": op_kernel_metrics(decode, steps)}


def op_metrics(decode, groups):
    ops = {op: launch_metrics([row for row in decode if row["op"] == op], len(groups)) for op in OPS}
    counts = [Counter(row["op"] for row in group if row["op"]) for group in groups]
    require(all(count == counts[0] for count in counts), "per-op launch counts vary across decode steps")
    require(all(ops[op]["launch_count"] > 0 for op in OPS), "missing op in decode")
    return ops


def one_step(group, previous_end, index):
    return {"decode_step": index + 1, "start_ns": previous_end, "end_ns": group[-1]["end"],
            "wall_us": (group[-1]["end"] - previous_end) / 1000,
            "gpu_kernels": launch_metrics(group, 1),
            "ops": {op: launch_metrics([row for row in group if row["op"] == op], 1) for op in OPS}}


def cli_metrics(output):
    matches = re.findall(r"^decode:\s+([0-9]+(?:\.[0-9]+)?)\s+tok/s$", output, re.MULTILINE)
    require(len(matches) == 1, "expected one CLI decode tok/s measurement")
    emitted = re.findall(r"^tokens emitted: (\d+)$", output, re.MULTILINE)
    require(emitted == [str(TOKENS)], "CLI did not emit the requested token count")
    rate = float(matches[0])
    require(rate > 0, "nonpositive CLI decode rate")
    return {"decode_tok_s": rate, "tokens_emitted": int(emitted[0]),
            "implied_us_per_decode_step": 1e6 / rate,
            "precision": "tok/s as printed by the CLI; reciprocal inherits its rounding"}


def profile_command(binary, prefix):
    return ["taskset", "-c", "0-3,12-15", "nsys", "profile", "-t", "cuda",
            "--resolve-symbols=false", "--output", prefix, binary, "generate", "-m", MODEL, "-p", PROMPT,
            "-n", str(TOKENS), "--backend", "cuda", "--eager-decode"]


def profile_run(runner, binaries, directory, tree, repetition, sequence):
    prefix = directory / f"{sequence:02d}-{tree}-{repetition}"
    cpu = wait_for_timing_cores()
    apps = compute_apps(runner)
    require(not apps, f"foreign GPU compute processes under lock: {apps}")
    before = gpu_state(runner)
    output = runner.run(profile_command(ROOT / binaries[tree]["path"], prefix), log=prefix, env=NSYS_ENV)
    after = gpu_state(runner)
    cpu_after = cpu_sample()
    report, database = prefix.with_suffix(".nsys-rep"), prefix.with_suffix(".sqlite")
    runner.run(["taskset", "-c", "16-31", "nsys", "export", "--type", "sqlite",
                "--output", database, report], log=prefix.with_name(prefix.name + "-export"), env=NSYS_ENV)
    metrics = step_metrics(kernel_rows(database), tree)
    return {"tree": tree, "repetition": repetition, "sequence": sequence,
            "cli": cli_metrics(output.stdout + output.stderr), "trace": metrics,
            "gpu": {"before": before, "after": after, "compute_apps_before": apps},
            "cpu": {"before": cpu, "after": cpu_after},
            "artifacts": [artifact(path) for path in (report, database,
                          prefix.with_suffix(".stdout.txt"), prefix.with_suffix(".stderr.txt"))]}


def median_dict(values):
    return {key: statistics.median(value[key] for value in values) for key in values[0]}


def field_median(values, key):
    return statistics.median(value[key] for value in values)


def tree_median(runs, tree):
    selected = [run for run in runs if run["tree"] == tree]
    trace = [run["trace"] for run in selected]
    cli = [run["cli"] for run in selected]
    return {"run_count": len(selected),
            "decode_steps": field_median(trace, "decode_steps"),
            "cli_decode_tok_s": field_median(cli, "decode_tok_s"),
            "cli_implied_us_per_decode_step": field_median(cli, "implied_us_per_decode_step"),
            "profiled_wall_us_per_decode_step": field_median(trace, "profiled_wall_us_per_decode_step"),
            "gpu_kernels": median_dict([value["gpu_kernels"] for value in trace]),
            "ops": {op: median_dict([value["ops"][op] for value in trace]) for op in OPS}}


def kernel_groups(entries):
    return [(entry["kernel"], entry["geometry"], entry["metrics"]["launch_count"]) for entry in entries]


def kernel_medians(runs, tree, op):
    selected = [run["trace"]["op_kernels"][op] for run in runs if run["tree"] == tree]
    identities = kernel_groups(selected[0])
    require(all(kernel_groups(run) == identities for run in selected),
            f"{tree} {op}: kernel geometry or launch counts differ between runs")
    return [{"kernel": name, "geometry": geometry,
             "median": median_dict([run[index]["metrics"] for run in selected])}
            for index, (name, geometry, _) in enumerate(identities)]


def kernel_comparison(runs):
    return {tree: {op: kernel_medians(runs, tree, op) for op in OPS} for tree in COMMITS}


def step_change(medians):
    before, after = medians["before"], medians["after"]
    wall = "profiled_wall_us_per_decode_step"
    cli = "cli_implied_us_per_decode_step"
    return {"basis": "median of each run's mean decode step wall time from the trace",
            "before_us": before[wall], "after_us": after[wall],
            "after_minus_before_us": after[wall] - before[wall],
            "after_over_before": after[wall] / before[wall],
            "cli_implied_after_minus_before_us": after[cli] - before[cli],
            "cli_implied_after_over_before": after[cli] / before[cli]}


def validate_launch_counts(medians):
    for op in OPS:
        before = medians["before"]["ops"][op]["launches_per_decode_step"]
        after = medians["after"]["ops"][op]["launches_per_decode_step"]
        require(after in (before, before / 2), f"{op}: unexpected launches per decode step")


def measurement_rules(commits):
    rules = {
        "decode": "The first argmax_reduce_kernel ends prefill and samples the first token. "
                  "Each subsequent argmax_reduce_kernel ends one decode step. "
                  "The workload must have 20 partial/reduce argmax pairs and 19 decode steps, with no trailing kernels.",
        "profiled_wall": "Each step spans the previous argmax reduction's end through the current reduction's end. "
                         "This includes inter-step host delay and excludes setup, prefill, and final cleanup.",
        "validation_attribution": "In each (globalPid, deviceId, contextId, streamId), a "
                                  "validate_inputs_kernel belongs to the immediately following op compute kernel. "
                                  "Every validation in the entire trace must be attributed, including prefill. "
                                  "Each separate compute must have a validation immediately before it. Otherwise fail.",
        "kernel": "Sum end minus start for all op kernels in decode. Before includes validation and compute; "
                  "after includes the fused kernel or validation and separate compute.",
        "gap": "For every decode launch, start minus the previous kernel's end on the same stream. "
               "Sum over the op's launches, including the before validation-to-compute gap. "
               "Gaps can include copies, memsets, synchronization, and host or profiler delay; they are not pure launch overhead.",
        "reconciliation": "Require one decode stream and exact equality of total kernel plus gap time to profiled wall time.",
        "median": "Independent median across runs for each numeric aggregate. Median components need not add to the median wall.",
        "cpu_load": "Read /proc/stat and per-thread /proc/PID/task/TID/stat over a one-second interval. "
                    "A foreign thread with at least 20% of one CPU and a sampled last CPU in 0-3,12-15 is busy. "
                    "A held /tmp/leone-cpu-timing.lock also counts as busy. "
                    "Wait up to 600 seconds, then record load and proceed. Endpoint CPU samples can miss migration between samples.",
        "comparison_limit": "The requested commits include changes beyond these three fused kernels. "
                            "The whole-step delta compares trees and does not isolate fusion causality.",
        "network": "Nsight runs with DEBUGINFOD_URLS empty and --resolve-symbols=false. "
                   "CPU symbol resolution is disabled to prevent debug-symbol downloads. CUDA tracing remains enabled.",
    }
    if commits == ISOLATED_COMMITS:
        rules["comparison_limit"] = (
            "The requested commits are the fusion commit and its sole parent. "
            "Only hybrid input validation, the three fused operations, cooperative launch helpers, "
            "and launch counters differ. "
            "The whole-step delta isolates this commit on this workload, subject to profiler and host variation.")
    rules["launch_geometry"] = (
        "Record each attributed decode launch's gridX/Y/Z, blockX/Y/Z, registersPerThread, "
        "staticSharedMemory, and dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL. "
        "Shared memory is in bytes. Group per-kernel metrics by op, kernel name, and exact geometry. "
        "Kernel summaries use independent medians across runs; kernel_us_per_launch is each run's mean. "
        "Require identical geometry groups and launch counts across runs of each tree.")
    return rules


def validate_binaries(build, runner, commits):
    state = git_state(runner, commits)
    require(state["commits"] == build["git"]["commits"], "build commits differ from current commits")
    for binary in build["binaries"].values():
        require(file_sha256(ROOT / binary["path"]) == binary["sha256"], "binary changed after build")
    return state


def collect_profiles(runner, build, args):
    directory = args.work / datetime.datetime.now(datetime.timezone.utc).strftime("profiles-%Y%m%dT%H%M%S%fZ")
    directory.mkdir()
    runs = []
    for repetition in range(1, args.runs + 1):
        for tree in ("before", "after"):
            runs.append(profile_run(runner, build["binaries"], directory, tree, repetition, len(runs) + 1))
            write_json(directory / f"run-{len(runs):02d}.json", runs[-1])
    return runs


def profile(runner, args, scope):
    require(not args.receipt.exists(), f"receipt already exists; refusing to overwrite: {args.receipt}")
    require(args.runs >= 3, "at least three runs per tree are required")
    build = json.loads(args.build.read_text())
    state = validate_binaries(build, runner, args.commits)
    hashes = {source: file_sha256(ROOT / source) for source in
              (SCRIPT, "experiments/e1-gdn-scan/run_e1.py")}
    model = artifact(MODEL)
    version = runner.run(["nsys", "--version"]).stdout.strip()
    runs = collect_profiles(runner, build, args)
    validate_binaries(build, runner, args.commits)
    require(all(file_sha256(ROOT / source) == digest for source, digest in hashes.items()),
            "harness source changed during profiling")
    medians = {tree: tree_median(runs, tree) for tree in COMMITS}
    validate_launch_counts(medians)
    receipt = {"step_time_change": step_change(medians), "schema": "leone.v0.5-experiment.v1",
               "experiment": "E1/fusion", "measurement": "profile-based development measurement; not a gate receipt",
               "quality": "unverified", "timestamp_utc": utc_now(), "git": state, "sha256": hashes,
               "build": build, "commands": build["commands"] + runner.commands, "execution_scope": scope,
               "nsys_version": version, "model": model,
               "workload": {"prompt": PROMPT, "max_tokens": TOKENS, "backend": "cuda", "eager_decode": True},
               "gpu": [{"tree": run["tree"], "repetition": run["repetition"], **run["gpu"]} for run in runs],
               "rules": measurement_rules(state["commits"]), "runs": runs, "median": medians,
               "kernel_comparison": kernel_comparison(runs), "invocation": sys.argv}
    write_json(args.receipt, portable(receipt, ROOT))
    print(json.dumps({"receipt": str(args.receipt.relative_to(ROOT)), "step_time_change": receipt["step_time_change"],
                      "median": medians}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--runs", type=int, default=3, help="repetitions per tree, at least 3")
    parser.add_argument("--before", default=COMMITS["before"], help="before commit (default: %(default)s)")
    parser.add_argument("--after", default=COMMITS["after"], help="after commit (default: %(default)s)")
    parser.add_argument("--receipt-dir", type=Path, default=RECEIPT.parent,
                        help="receipt directory (default: receipts/v0.5-experiments/E1/fusion)")
    args = parser.parse_args()
    os.sched_setaffinity(0, set(range(16, 32)))
    scope = execution_scope(args.build_only)
    runner = Runner()
    args.commits = {"before": args.before, "after": args.after}
    state = git_state(runner, args.commits)
    args.work = WORK / (state["commits"]["before"] + "-" + state["commits"]["after"])
    args.work.mkdir(parents=True, exist_ok=True)
    args.build = args.work / "build.json"
    args.receipt = args.receipt_dir.resolve() / RECEIPT.name
    require(args.receipt.is_relative_to(ROOT), "receipt directory must be inside the worktree")
    if args.build_only:
        build_binaries(runner, args, state)
    else:
        profile(runner, args, scope)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        print(f"fusion profile failed: {error}", file=sys.stderr)
        sys.exit(1)
