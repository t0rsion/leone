#!/usr/bin/env python3
"""Freeze BF16 draft storage with pinned FP32 source execution before native kernels."""

import argparse
import json
import struct
from pathlib import Path

import dflash_cases
import dflash_bf16_traces
import dflash_source
import test_dflash_feature_ingest
from generate_qwen35_layers import file_sha, write_fixture
from qwen35_cases import tensor_record


def rounded(torch, value):
    return value.to(torch.bfloat16).to(torch.float32)


def weight_record(torch, value):
    record = tensor_record(value)
    codes = value.to(torch.bfloat16).view(torch.int16).reshape(-1).tolist()
    record["bf16_le_hex"] = b"".join(struct.pack("<H", code & 0xffff) for code in codes).hex()
    return record


def shared_weights(torch, fixture, config):
    embedding = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    output = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    for module, name in ((embedding, "target_embedding"), (output, "target_output_head")):
        value = test_dflash_feature_ingest.tensor(torch, fixture[name])
        module.weight.copy_(rounded(torch, value))
    return embedding, output


def build_fixture(torch, environment, path):
    source = json.loads(path.read_text())
    model, config = test_dflash_feature_ingest.model_from_fixture(torch, environment, source)
    for parameter in model.parameters():
        parameter.copy_(rounded(torch, parameter))
    embedding, output = shared_weights(torch, source, config)
    attention, projections = [], []
    dflash_bf16_traces.capture_attention(environment, attention)
    hooks = dflash_bf16_traces.capture_projections(torch, model, output, projections)
    cache = dflash_cases.make_cache(environment, config)
    generator = torch.Generator(device="cpu").manual_seed(dflash_cases.SEED + 701)
    calls = []
    for call in source["calls"]:
        projections.clear()
        record = dflash_cases.run_call(
            torch, environment, model, config, embedding, output, cache, generator,
            call["context_count"], call["block_size"], call["token_ids"][0], attention)
        record["projections"] = list(projections)
        calls.append(record)
    for hook in hooks:
        hook.remove()
    weights = {}
    for name, value in model.state_dict().items():
        name = name.removesuffix(".weight") if name.endswith("codebook.weight") else name
        weights[name] = weight_record(torch, value)
    return {
        "weights_kind": "deterministic_untrained_bf16_numerical_fixture",
        "source_fixture": {"file": path.name, "sha256": file_sha(path)},
        "config": source["config"], "weights": weights,
        "storage": "BF16 little-endian weights; FP32 activations, reductions, and outputs",
        "tolerance": dflash_cases.TOLERANCE,
        "target_embedding": weight_record(torch, embedding.weight),
        "target_output_head": weight_record(torch, output.weight), "calls": calls,
    }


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
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        fixtures = [write_fixture(args.output, kind + "_bf16.json",
                                 build_fixture(torch, environment, args.fixtures / f"{kind}.json"))
                    for kind in test_dflash_feature_ingest.KINDS]
        fixtures.append(write_fixture(
            args.output, "dflash_bf16_components.json",
            dflash_bf16_traces.components(torch, environment, dflash_cases.SEED + 902)))
    modules = (dflash_cases, dflash_source, test_dflash_feature_ingest, dflash_bf16_traces)
    scripts = [Path(__file__), *(Path(module.__file__) for module in modules)]
    result = {
        "schema": "leone.dflash.bf16-block-oracle.v1", "status": "executed",
        "quality": "unverified", "device": "cpu", "torch": torch.__version__,
        "scope": "BF16 source bytes expanded only by the pinned Torch oracle; no pretrained quality or speed claim.",
        "tolerance": dflash_cases.TOLERANCE,
        "source_manifest_sha256": file_sha(args.fixtures / "dflash-manifest.json"),
        "scripts": {path.name: file_sha(path) for path in scripts}, "fixtures": fixtures,
    }
    (args.output / "dflash-bf16-manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "fixtures": fixtures}))


if __name__ == "__main__":
    main()
