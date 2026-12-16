#!/usr/bin/env python3
"""Build and compare the frozen Q4 prefill conversion experiment."""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
from datetime import datetime, timezone
import uuid


ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("experiment.json")
PROBE = Path("target/release/examples/q4_prefill_conversion")
BUILD_RECORD = Path("target/q4-prefill-conversion-build.json")
CLI = Path("target/release/leone")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_process(command, cwd=None, timeout=30):
    with subprocess.Popen(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout, stdout, stderr) from None
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def output(command, cwd=None):
    return checked_process(command, cwd).stdout.strip()


def write_json(path, value):
    with Path(path).open("x") as target:
        json.dump(value, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")


def build(checkout, config):
    checkout = checkout.resolve()
    source_commit = validate_checkout(checkout)
    record_path = checkout / BUILD_RECORD
    if record_path.exists():
        raise FileExistsError(record_path.name)
    common = ["taskset", "-c", config["hardware"]["build_cpu_mask"], "cargo", "+1.92",
              "build", "--release", "--target-dir", "target"]
    commands = [common + ["-p", "leone-cuda", "--example", "q4_prefill_conversion"],
                common + ["-p", "leone-cli", "--features", "cuda"]]
    build_commands(checkout, commands, config)
    validate_checkout(checkout, source_commit)
    info = json.loads(output([str(checkout / CLI), "--build-info"]))
    validate_build_info(info)
    if info["source_commit"] != source_commit:
        raise ValueError("embedded source commit differs from the build checkout")
    record = {
        "schema": "leone.q4-prefill-conversion-build.v1", "build_info": info,
        "commands": commands, "probe_binary_sha256": sha256(checkout / PROBE),
        "cli_binary_sha256": sha256(checkout / CLI),
        "kernel_sha256": expanded_kernel_sha256(checkout / "crates/leone-cuda/cuda"),
        "probe_sha256": sha256(checkout / "crates/leone-cuda/examples/q4_prefill_conversion.rs"),
        "warps_per_cta": kernel_geometry(checkout),
    }
    write_json(record_path, record)


def expand_includes(directory, name):
    """Returns `name` with each in-directory `#include "FILE"` line replaced by FILE, recursively.

    The digest matches the one `crates/leone-cuda/build.rs` writes for the probe."""
    parts = []
    for line in (directory / name).read_bytes().splitlines(keepends=True):
        match = re.fullmatch(rb'#include "([^"]+)"\n?', line)
        if match and (directory / match.group(1).decode()).is_file():
            parts.append(expand_includes(directory, match.group(1).decode()))
        else:
            parts.append(line)
    return b"".join(parts)


def expanded_kernel_sha256(directory):
    """Returns `kernel_sha256`: the SHA-256 of `ie_cuda.cu` with in-directory includes expanded.

    Earlier versions hashed `ie_cuda.cu` alone. The two digests agree for the sources behind
    `receipts/q4-prefill-conversion/`, which have no in-directory includes, and differ for any
    source that has them."""
    return hashlib.sha256(expand_includes(directory, "ie_cuda.cu")).hexdigest()

def build_commands(checkout, commands, config):
    try:
        for command in commands:
            result = checked_process(command, checkout, config["comparison"]["build_timeout_seconds"])
            print(result.stdout, end="")
            print(result.stderr, end="")
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        evidence = failed_process(error, {"checkout": checkout})
        write_json(checkout / "target/q4-prefill-conversion-build-failure.json", evidence)
        raise


def kernel_geometry(checkout):
    source = (checkout / "crates/leone-cuda/cuda/ie_cuda.cu").read_text()
    match = re.search(r"constexpr int kQ4PrefillWarpsPerCta = (\d+);", source)
    return int(match.group(1)) if match else None


def validate_checkout(checkout, expected=None):
    if output(["git", "status", "--porcelain", "--untracked-files=no"], checkout):
        raise ValueError("a clean tracked source tree is required")
    actual = output(["git", "rev-parse", "HEAD"], checkout)
    if expected is not None and actual != expected:
        raise ValueError("checkout commit differs from the build record")
    return actual


def validate_build_info(info):
    if (info["profile"] != "release" or info["source_tree_dirty"]
            or info["provenance_unknown"] or "cuda" not in info["features"].split(",")):
        raise ValueError("a clean release CUDA build with known provenance is required")


def read_build(checkout):
    record = json.loads((checkout / BUILD_RECORD).read_text())
    validate_build_info(record["build_info"])
    validate_checkout(checkout, record["build_info"]["source_commit"])
    for relative, field in [(PROBE, "probe_binary_sha256"), (CLI, "cli_binary_sha256")]:
        if sha256(checkout / relative) != record[field]:
            raise ValueError(f"binary differs from its build record: {field}")
    return record


def cpu_set(mask):
    result = set()
    for span in mask.split(","):
        bounds = [int(part) for part in span.split("-")]
        result.update(range(bounds[0], bounds[-1] + 1))
    return result


def require_gpu_idle():
    if output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]):
        raise ValueError("GPU is busy before the probe")


def gpu_snapshot():
    fields = ["name", "uuid", "compute_cap", "driver_version", "clocks.sm", "clocks.mem",
              "power.draw", "power.limit", "temperature.gpu", "memory.total"]
    lines = output(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                    "--format=csv,noheader,nounits"]).splitlines()
    if len(lines) != 1:
        raise ValueError("the experiment requires one GPU")
    return dict(zip(fields, (field.strip() for field in lines[0].split(",")), strict=True))


def l2_cache_bytes():
    driver = ctypes.CDLL("libcuda.so.1")
    device, size = ctypes.c_int(), ctypes.c_int()
    calls = [(driver.cuInit, (0,)), (driver.cuDeviceGet, (ctypes.byref(device), 0)),
             (driver.cuDeviceGetAttribute, (ctypes.byref(size), 38, device))]
    for function, arguments in calls:
        if function(*arguments) != 0:
            raise ValueError("CUDA driver could not query the L2 cache size")
    if size.value <= 0:
        raise ValueError("CUDA driver returned an invalid L2 cache size")
    return size.value


def preflight(config):
    hardware = config["hardware"]
    if os.sched_getaffinity(0) != cpu_set(hardware["cpu_mask"]):
        raise ValueError("process affinity differs from the frozen CPU mask")
    require_gpu_idle()
    machine = gpu_snapshot()
    if (machine["name"] != hardware["gpu_name"]
            or machine["compute_cap"] != hardware["compute_capability"]):
        raise ValueError("GPU differs from the frozen hardware")
    machine["l2_cache_bytes"] = l2_cache_bytes()
    return machine


def run_probe(checkout, arguments, timeout):
    require_gpu_idle()
    before = gpu_snapshot()
    raw = checked_process([str(checkout / PROBE), *map(str, arguments)], timeout=timeout).stdout
    after = gpu_snapshot()
    return {"stdout": raw, "gpu_before": before, "gpu_after": after}


def validate_probe_source(result, build_record):
    for field in ["kernel_sha256", "probe_sha256"]:
        if result[field] != build_record[field]:
            raise ValueError(f"probe embedded source differs from the build record: {field}")
    if not result["release"]:
        raise ValueError("probe was compiled with debug assertions")


def workload_arguments(config, mode, model):
    if mode == "micro":
        spec = config["microbenchmark"]
        return [(f'{shape["rows"]}x{shape["columns"]}', [
            mode, shape["rows"], shape["columns"], spec["weight_ring_target_bytes"],
            spec["warmup_ring_cycles"], spec["timed_ring_cycles"], spec["event_repetitions"]])
            for shape in spec["shapes"]]
    spec = config["model"]
    return [(str(tokens), [mode, model, tokens, spec["decode_evaluations"],
            spec["warmup_repetitions"], spec["measured_repetitions"],
            spec["prefill_chunk_tokens"]]) for tokens in spec["prompt_tokens"]]


def collect_stage(config, mode, inputs, records, log):
    workloads = workload_arguments(config, mode, inputs["model"])
    for round_index in range(config["comparison"]["paired_rounds"]):
        order = ["baseline", "candidate"] if round_index % 2 == 0 else ["candidate", "baseline"]
        for key, arguments in workloads:
            for role in order:
                attempt = {"mode": mode, "workload": key, "round": round_index, "role": role}
                trace(log, {"phase": "started", **attempt})
                observation = run_probe(inputs[role], arguments,
                                        config["comparison"][mode + "_probe_timeout_seconds"])
                observation.update(attempt)
                trace(log, {"phase": "returned", **observation})
                observation["result"] = json.loads(observation["stdout"])
                validate_probe_source(observation["result"], inputs["builds"][role])
                validate_observation(observation, config, inputs["machine"])
                records.append(observation)


def trace(log, observation):
    log.write(json.dumps(observation, sort_keys=True, allow_nan=False) + "\n")
    log.flush()


def validate_observation(observation, config, machine):
    result = observation["result"]
    if observation["mode"] == "micro":
        minimum = machine["l2_cache_bytes"] * config["microbenchmark"]["minimum_weight_ring_l2_ratio"]
        if result["ring_bytes"] < minimum or not result["oracle_passed"]:
            raise ValueError("weight ring or FP16 oracle violates the frozen contract")
        validate_samples(result["samples_us"], config["microbenchmark"]["event_repetitions"])
    else:
        for field in ["prefill_samples_ms", "ttft_samples_ms", "decode_samples_ms"]:
            validate_samples(result[field], config["model"]["measured_repetitions"])


def validate_samples(samples, expected):
    if len(samples) != expected or not all(valid_sample(sample) for sample in samples):
        raise ValueError("timing samples are missing, non-finite, or non-positive")


def valid_sample(sample):
    return type(sample) in (int, float) and math.isfinite(sample) and sample > 0


def paired_ratios(records, mode, workload, field, rounds):
    roles = paired_results(records, mode, workload, rounds)
    identity = "input_sha256" if mode == "micro" else "transcript_sha256"
    pinned = next(iter(roles["baseline"].values()))[identity]
    ratios = []
    for round_index, baseline in roles["baseline"].items():
        candidate = roles["candidate"][round_index]
        if baseline[identity] != pinned or candidate[identity] != pinned:
            raise ValueError(f"paired {identity} values differ")
        ratios.append(statistics.median(baseline[field]) / statistics.median(candidate[field]))
    return ratios


def paired_results(records, mode, workload, rounds):
    selected = [record for record in records if record["mode"] == mode and record["workload"] == workload]
    roles = {role: {record["round"]: record["result"] for record in selected if record["role"] == role}
             for role in ["baseline", "candidate"]}
    validate_pairs(roles, len(selected), rounds)
    return roles


def validate_pairs(roles, count, rounds):
    expected = set(range(rounds))
    if (count != 2 * rounds or roles["baseline"].keys() != expected
            or roles["candidate"].keys() != expected):
        raise ValueError("paired observations are incomplete or duplicated")


def gate(records, mode, workload, field, threshold, rounds):
    ratios = paired_ratios(records, mode, workload, field, rounds)
    median = statistics.median(ratios)
    return {"workload": workload, "metric": field, "paired_speedup_ratios": ratios,
            "median_speedup": median, "minimum_speedup": threshold, "passed": median >= threshold}


def micro_gates(records, config):
    return [gate(records, "micro", f'{shape["rows"]}x{shape["columns"]}', "samples_us",
                 shape["minimum_speedup"], config["comparison"]["paired_rounds"])
            for shape in config["microbenchmark"]["shapes"]]


def model_gates(records, config):
    spec = config["model"]
    limits = []
    ordinary = 1 / (1 + spec["maximum_latency_regression_fraction"])
    for tokens in spec["prompt_tokens"]:
        prefill = spec["minimum_512_prefill_speedup"] if tokens == 512 else ordinary
        for field, threshold in [("prefill_samples_ms", prefill), ("ttft_samples_ms", ordinary),
                                 ("decode_samples_ms", ordinary)]:
            limits.append(gate(records, "model", str(tokens), field, threshold,
                               config["comparison"]["paired_rounds"]))
    return limits


def receipt_identity(inputs):
    return {"config_sha256": inputs["config_sha256"], "runner_sha256": inputs["runner_sha256"],
            "model_sha256": inputs["model_sha256"],
            "source_delta": inputs["source_delta"],
            "builds": inputs["builds"], "machine": inputs["machine"],
            "created_utc": datetime.now(timezone.utc).isoformat()}


def write_receipts(directory, inputs, records, gates, failure):
    runtime_id, quality_id = str(uuid.uuid4()), str(uuid.uuid4())
    quality = {
        "schema": "leone.q4-prefill-conversion-quality.v1", "id": quality_id,
        "runtime_id": runtime_id, "quality": "unverified", "bf16_oracle_sha256": None,
        "kld": {"status": "unverified", "reason": "No matching BF16 model-quality oracle was run."},
        "kernel_oracle": "Original GGUF scalar decoder, FP32 arithmetic, round-to-nearest FP16 bits",
        "kernel_observations_checked": sum(record["mode"] == "micro" for record in records),
        "model_observations_checked": sum(record["mode"] == "model" for record in records),
        "failure": failure, **receipt_identity(inputs),
    }
    write_json(directory / "quality.json", quality)
    runtime = {
        "schema": "leone.q4-prefill-conversion-runtime.v1", "id": runtime_id,
        "quality_id": quality_id, "quality_sha256": sha256(directory / "quality.json"),
        "observations_sha256": sha256(directory / "observations.jsonl"),
        "gates": gates, "effect_gates_passed": not failure and all(item["passed"] for item in gates),
        "model_stage_ran": any(record["mode"] == "model" for record in records),
        "candidate_warps_per_cta": inputs["geometry"], "failure": failure,
        **receipt_identity(inputs),
    }
    write_json(directory / "runtime.json", runtime)


def prepare_inputs(arguments, config):
    inputs = {role: getattr(arguments, role).resolve() for role in ["baseline", "candidate"]}
    inputs.update(model=arguments.model.resolve(), geometry=arguments.geometry)
    inputs.update(config_sha256=sha256(CONFIG), runner_sha256=sha256(__file__),
                  model_sha256=config["model"]["sha256"])
    inputs["builds"] = {role: read_build(inputs[role]) for role in ["baseline", "candidate"]}
    validate_build_pair(inputs["builds"], config)
    if inputs["builds"]["baseline"]["probe_sha256"] != inputs["builds"]["candidate"]["probe_sha256"]:
        raise ValueError("baseline and candidate probe sources differ")
    if inputs["builds"]["candidate"]["warps_per_cta"] != arguments.geometry:
        raise ValueError("candidate kernel geometry differs from the requested experiment")
    if sha256(inputs["model"]) != config["model"]["sha256"]:
        raise ValueError("model differs from the frozen artifact")
    inputs["machine"] = preflight(config)
    inputs["source_delta"], inputs["source_patch"] = source_delta(inputs, config)
    return inputs


def validate_build_pair(builds, config):
    for field in config["comparison"]["equal_build_fields"]:
        if builds["baseline"]["build_info"][field] != builds["candidate"]["build_info"][field]:
            raise ValueError(f"baseline and candidate build inputs differ: {field}")


def source_delta(inputs, config):
    commits = [inputs["builds"][role]["build_info"]["source_commit"]
               for role in ["baseline", "candidate"]]
    command = ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-renames"]
    paths = output(command + ["--name-only", *commits], inputs["candidate"]).splitlines()
    if paths != config["comparison"]["allowed_source_delta"]:
        raise ValueError("source delta must contain only the CUDA converter file")
    patch = checked_process(command + ["--binary", "--full-index", *commits], inputs["candidate"]).stdout
    return {"paths": paths, "patch_sha256": hashlib.sha256(patch.encode()).hexdigest()}, patch


def verify_inputs(inputs):
    for role in ["baseline", "candidate"]:
        if read_build(inputs[role]) != inputs["builds"][role]:
            raise ValueError("build identity changed during measurement")
    for path, field in [(CONFIG, "config_sha256"), (__file__, "runner_sha256"),
                        (inputs["model"], "model_sha256")]:
        if sha256(path) != inputs[field]:
            raise ValueError(f"measurement input changed: {field}")


def failed_process(error, replacements):
    evidence = {"error_type": type(error).__name__, "message": str(error),
                "stdout": getattr(error, "stdout", None), "stderr": getattr(error, "stderr", None)}
    for field in ["message", "stdout", "stderr"]:
        text = diagnostic_text(evidence[field])
        for label, path in replacements.items():
            text = text.replace(str(path), f"<{label}>")
        evidence[field] = text.replace(str(Path.home()), "<home>")
    return evidence


def diagnostic_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value or "")


def compare(arguments, config):
    inputs = prepare_inputs(arguments, config)
    arguments.output.mkdir(parents=True, exist_ok=False)
    with (arguments.output / "source.patch").open("x") as patch:
        patch.write(inputs["source_patch"])
    records, gates, failure = [], [], None
    try:
        with (arguments.output / "observations.jsonl").open("x") as log:
            collect_stage(config, "micro", inputs, records, log)
            gates.extend(micro_gates(records, config))
            if all(item["passed"] for item in gates):
                collect_stage(config, "model", inputs, records, log)
                gates.extend(model_gates(records, config))
        verify_inputs(inputs)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        failure = failed_process(error, {key: inputs[key] for key in ["model", "baseline", "candidate"]})
    write_receipts(arguments.output, inputs, records, gates, failure)
    if failure:
        raise RuntimeError(failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--checkout", required=True, type=Path)
    compare_parser = commands.add_parser("compare")
    for role in ["baseline", "candidate", "model", "output"]:
        compare_parser.add_argument("--" + role, required=True, type=Path)
    compare_parser.add_argument("--geometry", required=True, type=int, choices=[4, 8])
    arguments = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if arguments.command == "build":
        build(arguments.checkout, config)
    else:
        compare(arguments, config)


if __name__ == "__main__":
    main()
