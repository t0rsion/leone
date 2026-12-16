#!/usr/bin/env python3
"""Execute pinned FP32 decoder layers and write bounded correctness fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import qwen35_cases
import qwen35_source


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(output, name, value):
    data = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(data) > 4 << 20:
        raise ValueError("layer fixture exceeds four MiB")
    path = output / name
    path.write_bytes(data)
    return {"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def generate(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(qwen35_cases.SEED)
    torch.use_deterministic_algorithms(True)
    environment, sources = qwen35_source.load(torch, args.source_cache)
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for name, kind, target in (
        ("qwen35-recurrent.json", "linear_attention", False),
        ("qwen35-full-attention.json", "full_attention", False),
        ("qwen35-head256.json", "full_attention", True),
    ):
        value = qwen35_cases.layer_fixture(torch, environment, kind, target)
        fixtures.append(write_fixture(args.output, name, value))
    scripts = (Path(__file__), Path(qwen35_cases.__file__), Path(qwen35_source.__file__))
    manifest = {
        "schema": "leone.qwen35.layer-oracle.v1", "status": "executed",
        "scope": "batch-one FP32 text decoder layers; no tokenizer, logits, quantization, or model loading",
        "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
        "sources": sources, "scripts": {path.name: file_sha(path) for path in scripts},
        "adaptations": [
            "whole AST definitions execute unchanged; unrelated definitions and imports are omitted",
            "optional kernel dispatch and accelerate hook decorators are identity decorators",
            "gradient checkpointing base is torch.nn.Module; gradients are disabled",
            "default RoPE uses the unchanged compute_default_rope_parameters; dynamic update decorator is identity",
            "attention registry selects the unchanged eager attention function",
            "real pinned DynamicLayer, LinearAttentionLayer, and Cache classes own state",
            "trace wrappers and module hooks record inputs and outputs without changing tensor values",
        ],
        "fixtures": fixtures,
    }
    (args.output / "qwen35-layer-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "executed", "fixtures": fixtures}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "fixtures")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
