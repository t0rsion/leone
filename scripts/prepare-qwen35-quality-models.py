#!/usr/bin/env python3
"""Convert pinned Qwen3.5-9B weights and quantize the same BF16 GGUF."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "research/model_quality/frozen-policy.json"
POLICY_SHA256 = "b0d920f8d5a030c8bf64f7e5ec297fca42e0e6b34a6f30f2ce3a330747932f90"
METADATA_PIN = ROOT / "research/model_quality/qwen35-source-metadata.json"
METADATA_PIN_SHA256 = "a8bf05b9c29c07b41a6af464f394ed471ed2da62cc5eaabdef5c9bd4df89615e"
SOURCE = ROOT / "models/Qwen3.5-9B-official-c2022362"
BF16 = ROOT / "models/Qwen3.5-9B-official-c2022362-BF16.gguf"
Q4 = ROOT / "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"
MANIFEST = SOURCE / "quality-artifacts.json"
PYTHON = ROOT / "target/quality-venv/bin/python"
CONVERTER = ROOT / "external/llama.cpp/convert_hf_to_gguf.py"
QUANTIZER = ROOT / "external/llama.cpp/build-cpu/bin/llama-quantize"
SCHEMA = "leone.qwen35-quality-artifacts.v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked_file(path: Path, expected: dict) -> dict:
    require(path.is_file() and not path.is_symlink(), f"source file is missing: {path.name}")
    require(path.stat().st_size == expected["bytes"], f"source size differs: {path.name}")
    require(digest(path) == expected["sha256"], f"source SHA-256 differs: {path.name}")
    return {"name": path.name, "bytes": expected["bytes"], "sha256": expected["sha256"]}


def recorded_file(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink(), f"source file is missing: {path.name}")
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def pinned_checkout(policy: dict) -> str:
    checkout = ROOT / "external/llama.cpp"
    pin = (ROOT / "external/PINNED").read_text().strip()
    require(policy["oracles"]["qwen3.5-9b"]["conversion_commit"] == pin, "conversion source pin differs")
    require(policy["subjects"]["qwen3.5-9b"]["quantization_commit"] == pin, "quantization source pin differs")
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, timeout=30).strip()
    require(commit == pin, "llama.cpp checkout differs from pin")
    status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"], text=True, timeout=30)
    require(not status.strip(), "llama.cpp checkout has local changes")
    return pin


def source_record(policy: dict) -> dict:
    oracle = policy["oracles"]["qwen3.5-9b"]
    require(oracle["converted_artifact"]["name"] == BF16.name, "BF16 artifact name differs")
    require(policy["subjects"]["qwen3.5-9b"]["artifact"]["name"] == Q4.name, "Q4 artifact name differs")
    require(digest(METADATA_PIN) == METADATA_PIN_SHA256, "9B source metadata pin SHA-256 differs")
    pin = json.loads(METADATA_PIN.read_text())
    require(pin["schema_version"] == "leone.qwen35-source-metadata.v1", "source metadata pin schema differs")
    require(pin["repository"] == oracle["source_repository"] and pin["revision"] == oracle["source_revision"], "source metadata revision differs")
    files = [recorded_file(SOURCE / item["name"]) for item in pin["files"]]
    require(files == [{key: item[key] for key in ("name", "bytes", "sha256")} for item in pin["files"]], "source metadata identity differs")
    metadata = {item["name"]: item["sha256"] for item in files}
    require(metadata["config.json"] == oracle["source_config_sha256"], "source config SHA-256 differs")
    require(metadata["tokenizer.json"] == oracle["source_tokenizer_sha256"], "source tokenizer SHA-256 differs")
    require(metadata["model.safetensors.index.json"] == oracle["source_index_sha256"], "source index SHA-256 differs")
    shards = [checked_file(SOURCE / item["name"], item) for item in oracle["source_shards"]]
    require(sum(item["bytes"] for item in shards) == oracle["source_shards_bytes"], "source shard total differs")
    return {
        "repository": oracle["source_repository"],
        "revision": oracle["source_revision"],
        "metadata_pin": {"path": str(METADATA_PIN.relative_to(ROOT)), "sha256": digest(METADATA_PIN)},
        "metadata_files": files,
        "weight_shards": shards,
    }


def run_step(command: list[str], log_name: str) -> None:
    log_path = ROOT / "target/quality-prep" / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)


def dependency_versions() -> dict:
    source = (
        "import importlib.metadata, json, platform; "
        "names=('torch','transformers','safetensors','numpy','sentencepiece'); "
        "print(json.dumps({'python':platform.python_version(),"
        "**{name:importlib.metadata.version(name) for name in names}}))"
    )
    output = subprocess.check_output([str(PYTHON), "-c", source], cwd=ROOT, text=True, timeout=30)
    return json.loads(output)


def quantizer_libraries() -> list[dict]:
    command = [
        sys.executable, str(ROOT / "scripts/linked_libraries.py"),
        str(QUANTIZER), str(QUANTIZER.parent), "cpu",
    ]
    return json.loads(subprocess.check_output(command, cwd=ROOT, text=True, timeout=120))


def artifact(path: Path, storage_type: str) -> dict:
    require(path.is_file() and not path.is_symlink(), f"converted artifact is missing: {path.name}")
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path), "storage_type": storage_type}


def prepare() -> None:
    require(digest(POLICY_PATH) == POLICY_SHA256, "frozen quality policy SHA-256 differs")
    policy = json.loads(POLICY_PATH.read_text())
    require(policy["schema_version"] == "leone.model-quality-policy.v1", "quality policy schema differs")
    pin = pinned_checkout(policy)
    source = source_record(policy)
    require(PYTHON.is_file() and CONVERTER.is_file() and QUANTIZER.is_file(), "conversion tools are missing")
    versions = dependency_versions()
    libraries = quantizer_libraries()
    bf16_part = BF16.with_name(BF16.name + ".part")
    q4_part = Q4.with_name(Q4.name + ".part")
    for path in (BF16, Q4, MANIFEST, bf16_part, q4_part):
        require(not path.exists() and not path.is_symlink(), f"refusing to replace artifact: {path}")
    convert_args = [
        str(PYTHON.relative_to(ROOT)), str(CONVERTER.relative_to(ROOT)),
        "--outtype", "bf16", "--no-nextn", "--outfile", str(bf16_part.relative_to(ROOT)),
        str(SOURCE.relative_to(ROOT)),
    ]
    run_step(convert_args, "qwen35-convert.log")
    converted = artifact(bf16_part, "BF16")
    bf16_part.rename(BF16)
    converted["name"] = BF16.name
    quantize_args = [
        str(QUANTIZER.relative_to(ROOT)), str(BF16.relative_to(ROOT)),
        str(q4_part.relative_to(ROOT)), "Q4_K_M", "8",
    ]
    run_step(quantize_args, "qwen35-quantize.log")
    quantized = artifact(q4_part, "Q4_K_M")
    q4_part.rename(Q4)
    quantized["name"] = Q4.name
    record = {
        "schema_version": SCHEMA,
        "policy": {"path": str(POLICY_PATH.relative_to(ROOT)), "sha256": digest(POLICY_PATH)},
        "source": source,
        "converter": {
            "engine": "llama.cpp", "source_commit": pin,
            "script_sha256": digest(CONVERTER), "python_sha256": digest(PYTHON),
            "dependency_versions": versions,
            "arguments": convert_args,
        },
        "oracle_model": converted,
        "quantizer": {
            "engine": "llama.cpp", "source_commit": pin,
            "executable_sha256": digest(QUANTIZER),
            "linked_libraries": libraries,
            "arguments": quantize_args,
            "importance_matrix": False,
        },
        "subject_model": quantized,
    }
    MANIFEST.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(MANIFEST)


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
