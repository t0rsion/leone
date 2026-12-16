"""Generate deterministic inputs and collect complete decoder-layer outputs."""

from __future__ import annotations

import math
from types import SimpleNamespace

SEED = 350038
TOLERANCE = {"absolute": 3e-5, "relative": 3e-5}


def config(kind, target_head=False):
    head = 256 if target_head else 24
    return SimpleNamespace(
        hidden_size=10, intermediate_size=14, hidden_act="silu", rms_norm_eps=1e-6,
        linear_num_key_heads=2, linear_num_value_heads=6,
        linear_key_head_dim=3, linear_value_head_dim=5, linear_conv_kernel_dim=4,
        layer_types=[kind], num_attention_heads=2 if target_head else 4,
        num_key_value_heads=1 if target_head else 2, head_dim=head,
        attention_dropout=0.0, attention_bias=False, _attn_implementation="eager",
        max_position_embeddings=64,
        # The pinned attention implementation ignores this target config field.
        output_gate_type="swish",
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25,
                         "mrope_section": [11, 11, 10] if target_head else [1, 1, 1]},
    )


def tensor_record(tensor):
    value = tensor.detach().cpu().contiguous()
    return {"shape": list(value.shape), "values": value.reshape(-1).tolist()}


def random_tensor(torch, generator, shape):
    return torch.rand(shape, generator=generator, dtype=torch.float32) * 2 - 1


def parameter_values(torch, generator, name, parameter):
    values = random_tensor(torch, generator, parameter.shape)
    if name.endswith("A_log"):
        return values - 1.0
    if name == "linear_attn.norm.weight":
        return 1.0 + values * 0.2
    if parameter.ndim == 1:
        return values * 0.2
    return values / math.sqrt(parameter.shape[-1])


def initialize(torch, generator, layer):
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            parameter.copy_(parameter_values(torch, generator, name, parameter))
    layer.eval()


def install_traces(environment, layer, trace):
    def hook(name):
        def record(_module, inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            trace[name] = tensor_record(output)
            if name == "linear_attn.norm":
                trace["delta_output"] = tensor_record(inputs[0])
        return record

    handles = []
    for name, module in layer.named_modules():
        if name:
            handles.append(module.register_forward_hook(hook(name)))
    return handles


def wrap_trace(environment, name, trace):
    original = environment[name]

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        values = result if isinstance(result, tuple) else (result,)
        for index, value in enumerate(values):
            if value is not None:
                trace[f"{name}:{index}"] = tensor_record(value)
        return result

    environment[name] = wrapped
    return original


def new_cache(torch, generator, environment, cfg, warm):
    recurrent = cfg.layer_types[0] == "linear_attention"
    class_name = "LinearAttentionLayer" if recurrent else "DynamicLayer"
    cache = environment["Cache"](layers=[environment[class_name]()])
    if not warm:
        return cache
    if recurrent:
        channels = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
        channels += cfg.linear_num_value_heads * cfg.linear_value_head_dim
        history = random_tensor(torch, generator, (1, channels, cfg.linear_conv_kernel_dim))
        matrix = random_tensor(torch, generator, (
            1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)) * 0.2
        cache.update_conv_state(history, 0, conv_kernel_size=cfg.linear_conv_kernel_dim)
        cache.update_recurrent_state(matrix, 0)
    else:
        shape = (1, cfg.num_key_value_heads, 2, cfg.head_dim)
        cache.update(random_tensor(torch, generator, shape), random_tensor(torch, generator, shape), 0)
    return cache


def state_record(cache, recurrent):
    layer = cache.layers[0]
    if recurrent:
        tensors = {"history": layer.conv_states[0], "matrix": layer.recurrent_states[0]}
    else:
        tensors = {"keys": layer.keys, "values": layer.values}
    return {name: tensor_record(value) for name, value in tensors.items() if value is not None}


def positions(torch, offset, tokens):
    base = torch.arange(offset, offset + tokens)
    return torch.stack((base, base * 2 + 1, base * 3 + 2)).unsqueeze(1)


def causal_mask(torch, prefix, count):
    query = torch.arange(prefix, prefix + count).unsqueeze(1)
    key = torch.arange(prefix + count).unsqueeze(0)
    return torch.where(key <= query, 0.0, float("-inf")).unsqueeze(0).unsqueeze(0)


def run_call(torch, environment, layer, rotary, cache, hidden, position, trace):
    recurrent = layer.block_type == "linear_attention"
    mask = None if recurrent else causal_mask(torch, cache.layers[0].get_seq_length(), hidden.shape[1])
    embeddings = rotary(hidden, position)
    trace.clear()
    output = layer(hidden, position_embeddings=embeddings, attention_mask=mask,
                   position_ids=position, past_key_values=cache)
    return {"input": tensor_record(hidden), "positions": tensor_record(position),
            "output": tensor_record(output), "trace": dict(trace),
            "state": state_record(cache, recurrent)}


def run_case(torch, environment, layer, rotary, cfg, inputs, warm, decode, trace):
    generator = torch.Generator(device="cpu").manual_seed(SEED + 20)
    cache = new_cache(torch, generator, environment, cfg, warm)
    initial = state_record(cache, cfg.layer_types[0] == "linear_attention")
    offset = 2 if warm else 0
    count = 1 if decode else inputs.shape[1]
    calls = []
    for start in range(0, inputs.shape[1], count):
        hidden = inputs[:, start:start + count, :]
        position = positions(torch, offset + start, hidden.shape[1])
        calls.append(run_call(torch, environment, layer, rotary, cache, hidden, position, trace))
    return {"warm": warm, "decode": decode, "initial_state": initial, "calls": calls}


def layer_fixture(torch, environment, kind, target_head=False):
    cfg = config(kind, target_head)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    layer = environment["Qwen3_5DecoderLayer"](cfg, 0)
    initialize(torch, generator, layer)
    rotary = environment["Qwen3_5TextRotaryEmbedding"](cfg)
    inputs = random_tensor(torch, generator, (1, 4, cfg.hidden_size))
    trace = {}
    handles = install_traces(environment, layer, trace)
    names = ("causal_conv1d_fn", "causal_conv1d_update", "apply_rotary_pos_emb",
             "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "eager_attention_forward")
    originals = {name: wrap_trace(environment, name, trace) for name in names}
    with torch.no_grad():
        cases = [run_case(torch, environment, layer, rotary, cfg, inputs, warm, decode, trace)
                 for warm in (False, True) for decode in (False, True)]
    for handle in handles:
        handle.remove()
    environment.update(originals)
    check_prefill_decode(torch, cases)
    return {"seed": SEED, "config": vars(cfg), "tolerance": TOLERANCE,
            "weights": {name: tensor_record(value) for name, value in layer.state_dict().items()},
            "cases": cases}


def check_prefill_decode(torch, cases):
    """Reject a generated fixture if upstream prefill and decode disagree."""
    for prefill, decode in ((cases[0], cases[1]), (cases[2], cases[3])):
        expected = torch.tensor(prefill["calls"][0]["output"]["values"])
        actual = torch.tensor([value for call in decode["calls"] for value in call["output"]["values"]])
        torch.testing.assert_close(actual, expected, atol=TOLERANCE["absolute"], rtol=TOLERANCE["relative"])
        for name, record in prefill["calls"][-1]["state"].items():
            actual = decode["calls"][-1]["state"][name]["values"]
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(record["values"]),
                                       atol=TOLERANCE["absolute"], rtol=TOLERANCE["relative"])
