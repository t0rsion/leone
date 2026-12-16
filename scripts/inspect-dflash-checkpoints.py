#!/usr/bin/env python3
"""Inspect pinned draft configurations and bounded Safetensors headers."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "safetensors_header", Path(__file__).with_name("inspect-safetensors-header.py"))
HEADER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HEADER)
CHECKPOINTS = (
    ("qwen3.8-27b-dflash2", "incoai/Qwen3.8-27B-DFlash2",
     "015e795645c74b1a0eeef3b570031fb62e769bc5", "Qwen/Qwen3.8-27B"),
    ("qwen3.5-9b-dflash", "z-lab/Qwen3.5-9B-DFlash",
     "5fc3b3d474760f18c516db87d84c37edbfd3ede6", "Qwen/Qwen3.5-9B"),
    ("qwen3-8b-dflash", "z-lab/Qwen3-8B-DFlash-b16",
     "9b41424b7109f9c5413454f481b09a82b85333f4", "Qwen/Qwen3-8B"),
)


def inspect_checkpoint(name, repository, revision, target, output):
    base = f"https://huggingface.co/{repository}"
    source = HEADER.publisher_identity(repository, revision, "model.safetensors")
    inspection = HEADER.inspect(source)
    tensors = {tensor["name"]: {key: tensor[key] for key in ("dtype", "shape", "data_offsets")}
               for tensor in inspection["tensors"]}
    if any("embed_tokens" in name or "lm_head" in name for name in tensors):
        raise ValueError("draft unexpectedly contains a target embedding or output head")
    config_url = f"{base}/raw/{revision}/config.json"
    config_raw = HEADER.read_small(config_url, HEADER.MAX_API_BYTES)
    config_path = output / f"{name}-config.json"
    if config_path.exists() and config_path.read_bytes() != config_raw:
        raise ValueError("local draft configuration differs from the pinned checkpoint")
    config_path.write_bytes(config_raw)
    return {
        "repository": repository, "revision": revision, "target": target,
        "config": {"file": config_path.name, "url": config_url,
                   "sha256": HEADER.sha256(config_raw)},
        "source": source, "header_requests": inspection["range_requests"],
        "tensors": tensors, "tensor_bytes": inspection["payload_bytes"],
        "shared_target_tensors": ["input_embeddings", "output_head"],
        "quality": "unverified",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/model_configs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "leone.dflash.checkpoint-headers.v1",
        "scope": "Pinned configuration and header validation; no complete checkpoint or target quality verification.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "header_reader_sha256": hashlib.sha256(Path(SPEC.origin).read_bytes()).hexdigest(),
        "checkpoints": {name: inspect_checkpoint(name, repository, revision, target, args.output)
                        for name, repository, revision, target in CHECKPOINTS},
    }
    path = args.output / "dflash-checkpoint-headers.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"file": path.name, "sha256": HEADER.sha256(path.read_bytes())}))


if __name__ == "__main__":
    main()
