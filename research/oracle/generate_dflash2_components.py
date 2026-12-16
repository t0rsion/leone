#!/usr/bin/env python3
"""Freeze pinned DFlash2 convolution and conditional proposal traces."""

import argparse
import json
from pathlib import Path

import dflash2_components
import dflash_cases
import dflash_source
import generate_dflash_bf16
import generate_qwen35_layers
import qwen35_cases
import qwen35_source
import test_dflash_feature_ingest
from generate_qwen35_layers import file_sha, write_fixture


def build_fixture(torch, environment, source):
    model, config = test_dflash_feature_ingest.model_from_fixture(torch, environment, source)
    convolutions, selectors = dflash2_components.trace_blocks(
        torch, environment, model, config, source)
    generator = torch.Generator(device="cpu").manual_seed(dflash_cases.SEED + 1203)
    shapes = ((8, 1, 2, 2, 0), (8, 2, 2, 1, 1), (32, 8, 2, 16, 1),
              (32, 8, 3, 2, 0), (5120, 8, 2, 16, 0))
    components = [dflash2_components.convolution_component(torch, environment, generator, *shape)
                  for shape in shapes]
    common = {
        "weights_kind": "deterministic_untrained_bf16_numerical_fixture",
        "storage": "BF16 source weights; FP32 activations, reductions, and outputs",
        "tolerance": dflash_cases.TOLERANCE,
    }
    convolution = {
        **common,
        "convolution_traces": convolutions, "convolution_components": components,
    }
    selector = {
        **common,
        "selector_traces": selectors,
        "selector_component": dflash2_components.selector_component(torch, environment, generator),
        "selector_contract": "Candidates have distinct boundary logits. Stochastic probabilities are conditional on the sampled predecessor and normalized over the selected support.",
    }
    return convolution, selector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).parent / "fixtures")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    environment = dflash_source.load(torch, args.source_cache)
    source_path = args.fixtures / "dflash2_bf16.json"
    source = json.loads(source_path.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        convolution, selector = build_fixture(torch, environment, source)
    outputs = []
    for name, fixture in (("convolution", convolution), ("selector", selector)):
        fixture["source_fixture"] = {"file": source_path.name, "sha256": file_sha(source_path)}
        outputs.append(write_fixture(args.output, f"dflash2_bf16_{name}.json", fixture))
    modules = (dflash2_components, dflash_cases, dflash_source, generate_dflash_bf16,
               generate_qwen35_layers, qwen35_cases, qwen35_source,
               test_dflash_feature_ingest)
    scripts = [Path(__file__), *(Path(module.__file__) for module in modules)]
    manifest = {
        "schema": "leone.dflash2.bf16-components-oracle.v1", "status": "executed",
        "quality": "unverified", "device": "cpu", "torch": torch.__version__,
        "scope": "Pinned convolution prepare/finish and predecessor-conditioned selector execution. Numerical fixtures do not establish pretrained quality.",
        "tolerance": dflash_cases.TOLERANCE,
        "source_manifest_sha256": file_sha(args.fixtures / "dflash-manifest.json"),
        "bf16_manifest_sha256": file_sha(args.fixtures / "dflash-bf16-manifest.json"),
        "scripts": {path.name: file_sha(path) for path in scripts}, "fixtures": outputs,
    }
    (args.output / "dflash2-components-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "fixtures": outputs,
                      "convolution_traces": len(convolution["convolution_traces"]),
                      "selector_traces": len(selector["selector_traces"])}))


if __name__ == "__main__":
    main()
