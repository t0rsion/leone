#!/usr/bin/env python3
"""Execute pinned trained DFlash weights with deterministic FP32 feature inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import dflash_cases
import dflash_source
import generate_qwen35_layers
import qwen35_cases
import qwen35_source
from generate_qwen35_layers import write_fixture
from qwen35_cases import tensor_record


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_SHA = "0a42274b32554f48de1faa0d42824e9c2ceda649c30ae0a731cddf410dd698c7"
TARGET_SHA = "0683820a742ba2d7178cd2676204cd2dd36e3def8f014784638384b191e955b9"
CONTEXT_ROWS = 3
BLOCK_ROWS = 2
ANCHOR = 2229
# Frozen before trained native execution. The quantized target head has a separate oracle.
TOLERANCE = {"absolute": 4e-5, "relative": 4e-5}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_identity(path, expected):
    actual = file_sha(path)
    if actual != expected:
        raise ValueError(f"{path.name} differs from the pinned artifact")
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": actual}


def trained_model(torch, environment, config, checkpoint):
    with torch.device("meta"):
        model = environment["DFlashDraftModel"](config)
    with checkpoint.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if length == 0 or length > 1 << 20:
            raise ValueError("checkpoint header exceeds its bound")
        header = json.loads(stream.read(length))
        weights = read_weights(torch, stream, header, length + 8)
    model.load_state_dict(weights, strict=True, assign=True)
    model.rotary_emb = environment["Qwen3RotaryEmbedding"](config)
    model.eval()
    return model


def read_weights(torch, stream, header, data_start):
    weights = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        if entry["dtype"] != "BF16" or end - start != 2 * math.prod(entry["shape"]):
            raise ValueError("checkpoint tensor does not match its BF16 shape")
        stream.seek(data_start + start)
        data = bytearray(stream.read(end - start))
        if len(data) != end - start:
            raise ValueError("checkpoint tensor is truncated")
        weights[name] = torch.frombuffer(data, dtype=torch.bfloat16).reshape(entry["shape"]).float()
    return weights


def target_embeddings(torch, target, tokens):
    sys.path.insert(0, str(ROOT / "external/llama.cpp/gguf-py"))
    import gguf
    from gguf.quants import dequantize

    reader = gguf.GGUFReader(target, "r")
    table = next(tensor for tensor in reader.tensors if tensor.name == "token_embd.weight")
    if table.tensor_type != gguf.GGMLQuantizationType.Q4_K:
        raise ValueError("the pinned target embedding must use Q4_K")
    rows = [dequantize(table.data[token:token + 1], table.tensor_type) for token in tokens]
    return torch.cat([torch.from_numpy(row.copy()) for row in rows]).unsqueeze(0)


def feature_inputs(torch, config):
    records = []
    tensors = []
    indexes = torch.arange(CONTEXT_ROWS * config.hidden_size, dtype=torch.int64)
    for layer in config.dflash_config["target_layer_ids"]:
        values = ((indexes * 13 + layer * 31) % 257 - 128).float() / 256
        values = values.reshape(1, CONTEXT_ROWS, config.hidden_size)
        tensors.append(values)
        records.append({"layer": layer, "tensor": tensor_record(values)})
    return records, torch.cat(tensors, dim=-1)


def execute(torch, environment, model, config, target):
    inputs, features = feature_inputs(torch, config)
    tokens = [ANCHOR] + [config.dflash_config["mask_token_id"]] * (BLOCK_ROWS - 1)
    noise = target_embeddings(torch, target, tokens)
    cache = dflash_cases.make_cache(environment, config)
    projected = []
    hook = model.hidden_norm.register_forward_hook(
        lambda _module, _inputs, output: projected.append(tensor_record(output)))
    hidden = model(
        position_ids=torch.arange(CONTEXT_ROWS + BLOCK_ROWS).unsqueeze(0),
        noise_embedding=noise, target_hidden=features, past_key_values=cache, use_cache=True)
    hook.remove()
    cache.crop(-BLOCK_ROWS)
    return {
        "inputs_kind": "deterministic_FP32_features_with_trained_BF16_draft_weights",
        "start": 0, "context_rows": CONTEXT_ROWS, "block_rows": BLOCK_ROWS,
        "token_ids": tokens, "feature_inputs": inputs,
        "noise_embedding": tensor_record(noise), "projected_context": projected[0],
        "hidden": tensor_record(hidden), "feature_kv": dflash_cases.cache_record(cache),
        "tolerance": TOLERANCE,
    }


def generate(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    artifacts = [checked_identity(args.checkpoint, CHECKPOINT_SHA),
                 checked_identity(args.target, TARGET_SHA)]
    config = SimpleNamespace(**json.loads(args.config.read_text()))
    environment = dflash_source.load(torch, args.source_cache)
    with torch.no_grad():
        model = trained_model(torch, environment, config, args.checkpoint)
        fixture = execute(torch, environment, model, config, args.target)
    args.output.mkdir(parents=True, exist_ok=True)
    output = write_fixture(args.output, "dflash9b-bf16-block.json", fixture)
    modules = (dflash_source, dflash_cases, qwen35_source, qwen35_cases, generate_qwen35_layers)
    scripts = [Path(__file__), *(Path(module.__file__) for module in modules)]
    gguf = ROOT / "external/llama.cpp/gguf-py/gguf"
    scripts.extend(gguf / name for name in ("gguf_reader.py", "quants.py", "constants.py"))
    manifest = {
        "schema": "leone.dflash.trained-block-oracle.v1", "status": "executed",
        "quality": "unverified", "device": "cpu", "torch": torch.__version__,
        "scope": "trained drafter numerical execution with deterministic feature inputs; no target quality claim",
        "tf32": False, "tolerance": TOLERANCE, "artifacts": artifacts,
        "config": {"file": args.config.name, "sha256": file_sha(args.config)},
        "sources": dflash_source.SOURCES,
        "scripts": {path.name: file_sha(path) for path in scripts}, "fixtures": [output],
    }
    path = args.output / "dflash9b-bf16-block-manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": manifest["status"], "fixture": output}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "research/model_configs/qwen3.5-9b-dflash-config.json")
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
