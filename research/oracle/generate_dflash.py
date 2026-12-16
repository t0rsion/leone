#!/usr/bin/env python3
"""Write bounded CPU fixtures from pinned DFlash and DFlash2 implementations."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import dflash_cases
import dflash_source
import qwen35_cases
import qwen35_source
from generate_qwen35_layers import file_sha, write_fixture


def generate(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    environment = dflash_source.load(torch, args.source_cache)
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = [write_fixture(args.output, kind + ".json", dflash_cases.fixture(torch, environment, kind))
                for kind in ("dflash_full", "dflash_mixed", "dflash2")]
    modules = (dflash_cases, dflash_source, qwen35_cases, qwen35_source)
    scripts = [Path(__file__), Path(__file__).with_name("generate_qwen35_layers.py")]
    scripts.extend(Path(module.__file__) for module in modules)
    manifest = {
        "schema": "leone.dflash.block-oracle.v1", "status": "executed", "quality": "unverified",
        "scope": "Batch-one FP32 draft blocks with deterministic untrained weights; no pretrained model quality or speed claim.",
        "device": "cpu", "torch": torch.__version__, "python": platform.python_version(),
        "sources": dflash_source.SOURCES, "scripts": {path.name: file_sha(path) for path in scripts},
        "adaptations": [
            "whole AST definitions execute unchanged; unrelated definitions and imports are omitted",
            "Qwen3PreTrainedModel is torch.nn.Module with a no-op post_init; every parameter is assigned by the fixture generator",
            "optional kernel decorators are identity decorators; default RoPE executes unchanged",
            "the pinned SDPA function calls Torch CPU scaled_dot_product_attention",
            "real pinned Cache, DynamicLayer, and DynamicSlidingWindowLayer own cache state and crop operations",
            "trace wrappers record complete attention inputs and masks without changing tensor values",
            "synthetic target embeddings and full-vocabulary output head are separate shared inputs",
        ],
        "fixtures": fixtures,
    }
    (args.output / "dflash-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "executed", "fixtures": fixtures}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "fixtures")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
