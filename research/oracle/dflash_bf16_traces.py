"""Capture BF16 projection inputs and pinned attention and rotary outputs."""

from types import SimpleNamespace

from qwen35_cases import random_tensor, tensor_record


def capture_attention(environment, records):
    original = environment["sdpa_attention_forward"]

    def traced(module, query, key, value, mask, **kwargs):
        visible = mask
        if visible is None:
            visible = environment["_attention_mask"](
                query, key, is_causal=module.is_causal, sliding_window=module.sliding_window)
        output, weights = original(module, query, key, value, mask, **kwargs)
        records.append({"query": tensor_record(query), "keys": tensor_record(key),
                        "values": tensor_record(value), "mask": tensor_record(visible),
                        "output": tensor_record(output)})
        return output, weights

    environment["ALL_ATTENTION_FUNCTIONS"] = {"sdpa": traced}


def projection_hook(name, records):
    def traced(_module, inputs, output):
        records.append({"weight": name, "input": tensor_record(inputs[0]),
                        "output": tensor_record(output)})
    return traced


def capture_projections(torch, model, output, records):
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(projection_hook(name + ".weight", records)))
    handles.append(output.register_forward_hook(projection_hook("target_output_head", records)))
    return handles


def attention_component(torch, environment, generator, causal, window):
    query = random_tensor(torch, generator, (1, 4, 3, 8))
    key = random_tensor(torch, generator, (1, 2, 10, 8))
    value = random_tensor(torch, generator, (1, 2, 10, 8))
    mask = environment["_attention_mask"](query, key, is_causal=causal, sliding_window=window)
    module = SimpleNamespace(num_key_value_groups=2, is_causal=causal)
    output, _ = environment["sdpa_attention_forward"](
        module, query, key, value, mask, scaling=8 ** -0.5)
    return {"causal": causal, "window": window, "query_start": 7,
            "query": tensor_record(query), "keys": tensor_record(key),
            "values": tensor_record(value), "mask": tensor_record(mask),
            "output": tensor_record(output)}


def rotary_component(torch, environment, generator, theta, start):
    config = SimpleNamespace(
        rope_parameters={"rope_type": "default", "rope_theta": theta}, head_dim=128,
        hidden_size=512, num_attention_heads=4, max_position_embeddings=262144)
    rotary = environment["Qwen3RotaryEmbedding"](config)
    query = random_tensor(torch, generator, (1, 4, 11, 128))
    key = random_tensor(torch, generator, (1, 2, 11, 128))
    positions = torch.arange(start, start + 11).unsqueeze(0)
    cos, sin = rotary(query, positions)
    rotated_query, rotated_key = environment["apply_rotary_pos_emb"](query, key, cos, sin)
    return {"head_dim": 128, "theta": theta, "start": start, "rows": 11,
            "query": tensor_record(query), "key": tensor_record(key),
            "rotated_query": tensor_record(rotated_query), "rotated_key": tensor_record(rotated_key)}


def components(torch, environment, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "attention": [attention_component(torch, environment, generator, causal, window)
                      for causal in (False, True) for window in (None, 4)],
        "rotary": [rotary_component(torch, environment, generator, theta, start)
                   for theta in (1e6, 1e7) for start in (0, 4097, 262133)],
    }
