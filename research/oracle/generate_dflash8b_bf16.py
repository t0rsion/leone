#!/usr/bin/env python3
"""Execute pinned 8B DFlash weights with deterministic FP32 feature inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import generate_dflash9b_bf16 as trained


CHECKPOINT_SHA = "c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080"
TARGET_SHA = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
# The trained 9B source gate also applies before the first trained 8B native run.
TOLERANCE = {"absolute": 4e-5, "relative": 4e-5}


def generate(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    artifacts = [trained.checked_identity(args.checkpoint, CHECKPOINT_SHA),
                 trained.checked_identity(args.target, TARGET_SHA)]
    config = source_config(args.config)
    environment = trained.dflash_source.load(torch, args.source_cache)
    with torch.no_grad():
        model = trained.trained_model(torch, environment, config, args.checkpoint)
        fixture = trained.execute(torch, environment, model, config, args.target)
    assert fixture["tolerance"] == TOLERANCE
    args.output.mkdir(parents=True, exist_ok=True)
    output = trained.write_fixture(args.output, "dflash8b-bf16-block.json", fixture)
    manifest = make_manifest(args, config, artifacts, output, torch.__version__)
    path = args.output / "dflash8b-bf16-block-manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": manifest["status"], "fixture": output}))


def source_config(path):
    config = SimpleNamespace(**json.loads(path.read_text()))
    if config.rope_scaling is not None:
        raise ValueError("the pinned 8B checkpoint requires default RoPE")
    # The pinned Transformers definitions read the renamed RoPE configuration field.
    config.rope_parameters = {"rope_type": "default", "rope_theta": config.rope_theta}
    return config


def make_manifest(args, config, artifacts, output, torch_version):
    modules = (trained, trained.dflash_source, trained.dflash_cases, trained.qwen35_source,
               trained.qwen35_cases, trained.generate_qwen35_layers)
    scripts = [Path(__file__), *(Path(module.__file__) for module in modules)]
    gguf = trained.ROOT / "external/llama.cpp/gguf-py/gguf"
    scripts.extend(gguf / name for name in ("gguf_reader.py", "quants.py", "constants.py"))
    return {
        "schema": "leone.dflash.trained-block-oracle.v1", "status": "executed",
        "quality": "unverified", "device": "cpu", "torch": torch_version,
        "scope": "trained drafter numerical execution with deterministic feature inputs; no target quality claim",
        "tf32": False, "tolerance": TOLERANCE, "artifacts": artifacts,
        "config": {"file": args.config.name, "sha256": trained.file_sha(args.config)},
        "config_adapter": {"rope_parameters": config.rope_parameters},
        "sources": trained.dflash_source.SOURCES,
        "scripts": {path.name: trained.file_sha(path) for path in scripts}, "fixtures": [output],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=trained.ROOT / "research/model_configs/qwen3-8b-dflash-config.json")
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
