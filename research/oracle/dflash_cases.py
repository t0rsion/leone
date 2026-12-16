"""Collect draft blocks, masks, cache states, logits, and proposal distributions."""

from __future__ import annotations

import math
from types import SimpleNamespace

from qwen35_cases import random_tensor, tensor_record


SEED = 805035
TOLERANCE = {"absolute": 4e-5, "relative": 4e-5}


def config(kind):
    second = kind == "dflash2"
    layers = ["full_attention"] * 2 if kind == "dflash_full" else ["sliding_attention"] * 2
    if kind == "dflash_mixed":
        layers[-1] = "full_attention"
    fields = dict(
        architectures=["DFlash2DraftModel" if second else "DFlashDraftModel"],
        model_type="qwen3", hidden_size=8, intermediate_size=12, vocab_size=19,
        num_hidden_layers=2, num_target_layers=5, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, rms_norm_eps=1e-6, hidden_act="silu",
        attention_bias=False, attention_dropout=0.0, max_position_embeddings=128,
        layer_types=layers, sliding_window=4 if kind != "dflash_full" else None,
        use_sliding_window=kind != "dflash_full", tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        dflash_config={"target_layer_ids": [0, 2, 4], "mask_token_id": 18, "block_size": 4},
    )
    if second:
        fields["is_causal"] = False
        fields["dflash_config"].update(
            conv_kernel_size=2, conv_group_size=2, selector_rank=3, selector_top_k=5)
    return SimpleNamespace(**fields)


def initialize(torch, generator, model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            values = random_tensor(torch, generator, parameter.shape)
            if parameter.ndim == 1:
                values = 1.0 + values * 0.2
            elif name.endswith("base_kernel"):
                values *= 0.2
                values[:, 0] += 1.0
            else:
                values /= math.sqrt(parameter.shape[-1])
            parameter.copy_(values)
    model.eval()


def cache_record(cache):
    return [{"position": layer.get_seq_length(), "keys": tensor_record(layer.keys),
             "values": tensor_record(layer.values)} for layer in cache.layers if layer.is_initialized]


def make_cache(environment, cfg):
    layers = [environment["DynamicSlidingWindowLayer"](cfg.sliding_window)
              if kind == "sliding_attention" else environment["DynamicLayer"]()
              for kind in cfg.layer_types]
    cache = environment["Cache"](layers=layers)
    cache.activate_past_recording()
    return cache


def capture_attention(environment, records):
    original = environment["sdpa_attention_forward"]

    def traced(module, query, key, value, mask, **kwargs):
        visible = mask
        if visible is None:
            visible = environment["_attention_mask"](
                query, key, is_causal=module.is_causal, sliding_window=module.sliding_window)
        records.append({"query": tensor_record(query), "keys": tensor_record(key),
                        "values": tensor_record(value), "mask": tensor_record(visible)})
        return original(module, query, key, value, mask, **kwargs)

    environment["ALL_ATTENTION_FUNCTIONS"] = {"sdpa": traced}


def selector_records(torch, model, hidden, logits, anchor):
    records = []
    for temperature in (0.0, 0.8):
        torch.manual_seed(SEED + 51)
        path, indices, probabilities = model.candidate_selector.select(hidden, logits, anchor, temperature)
        record = {"temperature": temperature, "tokens": path[0].tolist(),
                  "indices": indices[0].tolist()}
        if probabilities is not None:
            dense = torch.zeros_like(logits).scatter(-1, indices, probabilities)
            record["probabilities"] = tensor_record(dense)
        records.append(record)
    return records


def run_call(torch, environment, model, cfg, target_embedding, output_head, cache,
             generator, context_count, block_size, anchor, attention):
    start = cache.get_seq_length()
    states = [random_tensor(torch, generator, (1, context_count, cfg.hidden_size))
              for _ in range(cfg.num_target_layers + 1)]
    context = environment["extract_context_feature"](states, model.target_layer_ids)
    token_ids = torch.tensor([[anchor] + [cfg.dflash_config["mask_token_id"]] * (block_size - 1)])
    noise = target_embedding(token_ids)
    positions = torch.arange(start, start + context_count + block_size).unsqueeze(0)
    initial = cache_record(cache)
    attention.clear()
    projected = []
    hook = model.hidden_norm.register_forward_hook(
        lambda _module, _inputs, output: projected.append(tensor_record(output)))
    hidden = model(position_ids=positions, noise_embedding=noise, target_hidden=context,
                   past_key_values=cache, use_cache=True)
    hook.remove()
    logits = model.compute_logits(hidden, output_head)
    pending = cache_record(cache)
    cache.crop(-block_size)
    record = {
        "start": start, "context_count": context_count, "block_size": block_size,
        "target_hidden_states": [tensor_record(value) for value in states],
        "target_features": tensor_record(context), "token_ids": token_ids[0].tolist(),
        "noise_embedding": tensor_record(noise), "positions": positions[0].tolist(),
        "projected_context": projected[0], "hidden": tensor_record(hidden),
        "logits": tensor_record(logits), "attention": list(attention),
        "initial_cache": initial, "pending_cache": pending, "committed_cache": cache_record(cache),
    }
    if isinstance(model, environment["DFlash2DraftModel"]):
        record["selector"] = selector_records(torch, model, hidden[:, 1:], logits[:, 1:], token_ids[:, 0])
    else:
        record["proposal_tokens"] = logits[:, 1:].argmax(-1)[0].tolist()
        probabilities = environment["_sampling_probs"](logits[:, 1:], 0.8)
        record["proposal_probabilities"] = tensor_record(probabilities)
    return record


def fixture(torch, environment, kind):
    cfg = config(kind)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    model = environment[cfg.architectures[0]](cfg)
    initialize(torch, generator, model)
    embedding = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    output_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    initialize(torch, generator, embedding)
    initialize(torch, generator, output_head)
    attention = []
    capture_attention(environment, attention)
    cache = make_cache(environment, cfg)
    with torch.no_grad():
        calls = [run_call(torch, environment, model, cfg, embedding, output_head, cache,
                          generator, context, block, anchor, attention)
                 for context, block, anchor in ((6, 4, 3), (2, 3, 7), (1, 2, 4))]
    weights = {}
    for name, value in model.state_dict().items():
        if name.endswith("codebook.weight"):
            name = name.removesuffix(".weight")
        weights[name] = tensor_record(value)
    return {"seed": SEED, "weights_kind": "deterministic_untrained_numerical_fixture",
            "config": vars(cfg), "tolerance": TOLERANCE, "weights": weights,
            "target_embedding": tensor_record(embedding.weight),
            "target_output_head": tensor_record(output_head.weight), "calls": calls}
