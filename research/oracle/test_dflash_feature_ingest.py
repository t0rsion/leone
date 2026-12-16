#!/usr/bin/env python3
"""Check staged target-feature KV against pinned DFlash append-and-crop execution."""

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import dflash_cases
import dflash_source
from generate_qwen35_layers import file_sha


KINDS = ("dflash_full", "dflash_mixed", "dflash2")


def tensor(torch, record):
    return torch.tensor(record["values"], dtype=torch.float32).reshape(record["shape"])


def model_from_fixture(torch, environment, fixture):
    config = SimpleNamespace(**fixture["config"])
    model = environment[config.architectures[0]](config)
    weights = {}
    for name in model.state_dict():
        source = name.removesuffix(".weight") if name.endswith("codebook.weight") else name
        weights[name] = tensor(torch, fixture["weights"][source])
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, config


def ingest_features(torch, environment, model, cache, features, start):
    projected = model.hidden_norm(model.fc(features))
    positions = torch.arange(start, start + features.shape[1]).unsqueeze(0)
    cos, sin = model.rotary_emb(projected, positions)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        shape = (1, features.shape[1], model.config.num_key_value_heads, attention.head_dim)
        key = attention.k_norm(attention.k_proj(projected).reshape(shape)).transpose(1, 2)
        value = attention.v_proj(projected).reshape(shape).transpose(1, 2)
        key = key * cos + environment["rotate_half"](key) * sin
        cache.update(key, value, index)


def forward(torch, model, cache, features, noise, start):
    positions = torch.arange(start, start + features.shape[1] + noise.shape[1]).unsqueeze(0)
    hidden = model(position_ids=positions, noise_embedding=noise, target_hidden=features,
                   past_key_values=cache, use_cache=True)
    cache.crop(-noise.shape[1])
    return hidden


def difference(torch, actual, expected):
    tolerance = dflash_cases.TOLERANCE
    torch.testing.assert_close(actual, expected, rtol=tolerance["relative"], atol=tolerance["absolute"])
    return float((actual - expected).abs().max()) if actual.numel() else 0.0


def compare_cache(torch, actual, expected):
    errors = []
    for left, right in zip(actual.layers, expected.layers, strict=True):
        assert left.get_seq_length() == right.get_seq_length()
        errors.extend((difference(torch, left.keys, right.keys),
                       difference(torch, left.values, right.values)))
    return max(errors, default=0.0)


def check_prefix(torch, environment, model, initial, call, features, noise, output_head, accepted):
    lazy, staged = copy.deepcopy(initial), copy.deepcopy(initial)
    start = call["start"]
    expected = forward(torch, model, lazy, features[:, :accepted], noise, start)
    ingest_features(torch, environment, model, staged, features, start)
    staged.crop(-(features.shape[1] - accepted))
    committed = copy.deepcopy(staged)
    actual = forward(torch, model, staged, features[:, :0], noise, start + accepted)
    expected_logits = model.compute_logits(expected, output_head)
    actual_logits = model.compute_logits(actual, output_head)
    record = {
        "start": start, "candidate_rows": features.shape[1], "accepted_rows": accepted,
        "hidden_max_abs_error": difference(torch, actual, expected),
        "logits_max_abs_error": difference(torch, actual_logits, expected_logits),
        "cache_max_abs_error": compare_cache(torch, staged, lazy),
        "noise_crop_max_abs_error": compare_cache(torch, staged, committed),
    }
    if accepted == features.shape[1]:
        difference(torch, expected, tensor(torch, call["hidden"]))
        difference(torch, expected_logits, tensor(torch, call["logits"]))
    return lazy, record


def check_fixture(torch, environment, path):
    fixture = json.loads(path.read_text())
    model, config = model_from_fixture(torch, environment, fixture)
    embedding = tensor(torch, fixture["target_embedding"])
    output_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    output_head.weight.copy_(tensor(torch, fixture["target_output_head"]))
    cache = dflash_cases.make_cache(environment, config)
    records = []
    for call in fixture["calls"]:
        before = dflash_cases.cache_record(cache)
        features = tensor(torch, call["target_features"])
        noise = torch.nn.functional.embedding(torch.tensor([call["token_ids"]]), embedding)
        for accepted in range(features.shape[1] + 1):
            next_cache, record = check_prefix(
                torch, environment, model, cache, call, features, noise, output_head, accepted)
            records.append(record)
        assert dflash_cases.cache_record(cache) == before
        cache = next_cache
    return {"fixture": path.name, "sha256": file_sha(path), "prefixes": records}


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
    with torch.no_grad():
        cases = [check_fixture(torch, environment, args.fixtures / f"{kind}.json") for kind in KINDS]
    result = {
        "schema": "leone.dflash.feature-ingest-oracle.v1", "status": "passed",
        "quality": "unverified", "device": "cpu", "torch": torch.__version__,
        "tolerance": dflash_cases.TOLERANCE,
        "scope": "Staged feature KV, every accepted prefix, and block-noise removal against pinned lazy-cache execution.",
        "scripts": {path.name: file_sha(path) for path in
                    (Path(__file__), Path(dflash_source.__file__), Path(dflash_cases.__file__))},
        "source_manifest_sha256": file_sha(args.fixtures / "dflash-manifest.json"),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "cases": len(cases),
                      "prefixes": sum(len(case["prefixes"]) for case in cases)}))


if __name__ == "__main__":
    main()
