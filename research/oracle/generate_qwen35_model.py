#!/usr/bin/env python3
"""Execute a pinned four-layer Qwen3.5 model and write an exact Q8_0 GGUF fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import qwen35_cases
import qwen35_source

ROOT = Path(__file__).resolve().parents[2]
LLAMA_GGUF = ROOT / "external/llama.cpp/gguf-py"
LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
TOKENS = [1, 7, 3, 9]
SEED = 350039


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(path):
    data = path.read_bytes()
    return {"file": path.name, "bytes": len(data), "sha256": sha256(data)}


def configuration():
    return SimpleNamespace(
        hidden_size=32, intermediate_size=64, hidden_act="silu", rms_norm_eps=1e-6,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=LAYER_TYPES, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, attention_dropout=0.0, attention_bias=False,
        _attn_implementation="eager", max_position_embeddings=64,
        output_gate_type="swish",
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]},
    )


def exact_q8_matrix(torch, generator, shape):
    values = torch.randint(-8, 9, shape, generator=generator, dtype=torch.int32)
    values = values.reshape(-1, 32)
    values[:, 0] = 127
    return (values.reshape(shape).float() / 1024).contiguous()


def initialize(torch, generator, layers, embedding, output_norm, output):
    with torch.no_grad():
        for layer in layers:
            for name, parameter in layer.named_parameters():
                if parameter.ndim == 2:
                    parameter.copy_(exact_q8_matrix(torch, generator, parameter.shape))
                elif name.endswith("A_log"):
                    parameter.copy_(torch.randint(-12, -3, parameter.shape, generator=generator).float() / 16)
                elif name.endswith("linear_attn.norm.weight"):
                    parameter.copy_(1 + torch.randint(-8, 9, parameter.shape, generator=generator).float() / 128)
                else:
                    parameter.copy_(torch.randint(-8, 9, parameter.shape, generator=generator).float() / 128)
        embedding.weight.copy_(exact_q8_matrix(torch, generator, embedding.weight.shape))
        output.weight.copy_(exact_q8_matrix(torch, generator, output.weight.shape))
        output_norm.weight.copy_(torch.randint(-8, 9, output_norm.weight.shape, generator=generator).float() / 128)
    for layer in layers:
        layer.eval()
    embedding.eval()
    output_norm.eval()
    output.eval()


def record(tensor):
    value = tensor.detach().cpu().contiguous()
    return {"shape": list(value.shape), "values": value.reshape(-1).tolist()}


def state_record(cache, layer):
    if layer.block_type == "linear_attention":
        values = {"history": cache.conv_states[0], "matrix": cache.recurrent_states[0]}
    else:
        values = {"keys": cache.keys, "values": cache.values}
    return {name: record(value) for name, value in values.items() if value is not None}


def new_cache(environment):
    return environment["Cache"](layers=[
        environment["LinearAttentionLayer"]() if kind == "linear_attention"
        else environment["DynamicLayer"]() for kind in LAYER_TYPES
    ])


def execute_chunk(torch, layers, embedding, output_norm, output, cache, rotary, position, tokens):
    ids = torch.tensor([tokens], dtype=torch.long)
    positions = torch.arange(position, position + len(tokens)).reshape(1, 1, -1).repeat(3, 1, 1)
    hidden = embedding(ids)
    rope = rotary(hidden, positions)
    outputs = []
    for index, layer in enumerate(layers):
        mask = None if layer.block_type == "linear_attention" else qwen35_cases.causal_mask(
            torch, position, len(tokens))
        hidden = layer(hidden, position_embeddings=rope, attention_mask=mask,
                       position_ids=positions, past_key_values=cache)
        outputs.append(record(hidden))
    logits = output(output_norm(hidden))
    return {"tokens": tokens, "positions": record(positions),
            "layer_outputs": outputs, "logits": record(logits),
            "states": [state_record(cache.layers[index], layer)
                       for index, layer in enumerate(layers)]}


def execute(torch, environment, cfg, layers, embedding, output_norm, output, decode):
    cache = new_cache(environment)
    rotary = environment["Qwen3_5TextRotaryEmbedding"](cfg)
    chunks = [[token] for token in TOKENS] if decode else [TOKENS]
    results = []
    with torch.no_grad():
        for start, tokens in enumerate(chunks):
            position = start if decode else 0
            results.append(execute_chunk(torch, layers, embedding, output_norm, output,
                                         cache, rotary, position, tokens))
    return results


def check_runs(torch, prefill, decode):
    tolerance = qwen35_cases.TOLERANCE
    for index, step in enumerate(decode):
        for layer, actual in enumerate(step["layer_outputs"]):
            expected = prefill[0]["layer_outputs"][layer]
            width = actual["shape"][-1]
            target = expected["values"][index * width:(index + 1) * width]
            torch.testing.assert_close(torch.tensor(actual["values"]), torch.tensor(target),
                                       atol=tolerance["absolute"], rtol=tolerance["relative"])
        actual = step["logits"]["values"]
        width = len(actual)
        target = prefill[0]["logits"]["values"][index * width:(index + 1) * width]
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(target),
                                   atol=tolerance["absolute"], rtol=tolerance["relative"])
    for layer, expected in zip(decode[-1]["states"], prefill[0]["states"]):
        for name, value in layer.items():
            torch.testing.assert_close(torch.tensor(value["values"]),
                                       torch.tensor(expected[name]["values"]),
                                       atol=tolerance["absolute"], rtol=tolerance["relative"])


def tiled_rows(array, start, heads, width, key_heads):
    values = array.copy()
    repeat = heads // key_heads
    for grouped in range(heads):
        tiled = (grouped % repeat) * key_heads + grouped // repeat
        values[start + tiled * width:start + (tiled + 1) * width] = array[
            start + grouped * width:start + (grouped + 1) * width]
    return values


def tiled_columns(array, heads, width, key_heads):
    values = array.copy()
    repeat = heads // key_heads
    for grouped in range(heads):
        tiled = (grouped % repeat) * key_heads + grouped // repeat
        values[:, tiled * width:(tiled + 1) * width] = array[
            :, grouped * width:(grouped + 1) * width]
    return values


def matrix(writer, name, values, quantize, dequantize, qtype):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    original = np.asarray(values, dtype=np.float32)
    encoded = quantize(original, qtype)
    decoded = dequantize(encoded, qtype)
    if not np.array_equal(decoded, original):
        raise ValueError(f"{name} did not roundtrip exactly through Q8_0")
    writer.add_tensor(name, encoded, raw_dtype=qtype)


def scalar(writer, name, values):
    writer.add_tensor(name, np.asarray(values, dtype=np.float32))


def model_metadata(writer, cfg):
    writer.add_block_count(len(LAYER_TYPES))
    writer.add_context_length(cfg.max_position_embeddings)
    writer.add_embedding_length(cfg.hidden_size)
    writer.add_feed_forward_length(cfg.intermediate_size)
    writer.add_head_count(cfg.num_attention_heads)
    writer.add_head_count_kv(cfg.num_key_value_heads)
    writer.add_key_length(cfg.head_dim)
    writer.add_value_length(cfg.head_dim)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    writer.add_array("qwen35.attention.recurrent_layers", [True, True, True, False])
    writer.add_full_attention_interval(4)
    writer.add_ssm_group_count(cfg.linear_num_key_heads)
    writer.add_ssm_time_step_rank(cfg.linear_num_value_heads)
    writer.add_ssm_state_size(cfg.linear_key_head_dim)
    writer.add_ssm_inner_size(cfg.linear_num_value_heads * cfg.linear_value_head_dim)
    writer.add_ssm_conv_kernel(cfg.linear_conv_kernel_dim)
    writer.add_rope_dimension_count(8)
    writer.add_rope_dimension_sections([2, 1, 1])
    writer.add_rope_freq_base(cfg.rope_parameters["rope_theta"])
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list([f"synthetic_{index}" for index in range(32)])
    writer.add_token_types([1] * 32)
    writer.add_token_merges(["a b"])


def common_tensors(writer, layer, index, quantize, dequantize, qtype):
    prefix = f"blk.{index}."
    scalar(writer, prefix + "attn_norm.weight", 1 + layer.input_layernorm.weight.detach().numpy())
    scalar(writer, prefix + "post_attention_norm.weight",
           1 + layer.post_attention_layernorm.weight.detach().numpy())
    for source, target in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"),
                           ("down_proj", "ffn_down")):
        matrix(writer, prefix + target + ".weight", getattr(layer.mlp, source).weight,
               quantize, dequantize, qtype)


def recurrent_tensors(writer, layer, index, quantize, dequantize, qtype):
    prefix = f"blk.{index}."
    attn = layer.linear_attn
    key_width = attn.key_dim
    heads, width, key_heads = attn.num_v_heads, attn.head_v_dim, attn.num_k_heads
    qkv = tiled_rows(attn.in_proj_qkv.weight.detach().numpy(), 2 * key_width,
                     heads, width, key_heads)
    matrix(writer, prefix + "attn_qkv.weight", qkv, quantize, dequantize, qtype)
    for source, target, head_width in (("in_proj_z", "attn_gate", width),
                                       ("in_proj_a", "ssm_alpha", 1),
                                       ("in_proj_b", "ssm_beta", 1)):
        values = tiled_rows(getattr(attn, source).weight.detach().numpy(),
                            0, heads, head_width, key_heads)
        matrix(writer, prefix + target + ".weight", values, quantize, dequantize, qtype)
    conv = attn.conv1d.weight.detach().numpy()[:, 0, :]
    scalar(writer, prefix + "ssm_conv1d.weight",
           tiled_rows(conv, 2 * key_width, heads, width, key_heads))
    scalar(writer, prefix + "ssm_a", tiled_rows(-np.exp(attn.A_log.detach().numpy()),
                                                0, heads, 1, key_heads))
    scalar(writer, prefix + "ssm_dt.bias", tiled_rows(attn.dt_bias.detach().numpy(),
                                                      0, heads, 1, key_heads))
    scalar(writer, prefix + "ssm_norm.weight", attn.norm.weight.detach().numpy())
    output = tiled_columns(attn.out_proj.weight.detach().numpy(), heads, width, key_heads)
    matrix(writer, prefix + "ssm_out.weight", output, quantize, dequantize, qtype)


def attention_tensors(writer, layer, index, quantize, dequantize, qtype):
    prefix = f"blk.{index}."
    attn = layer.self_attn
    for source, target in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                           ("v_proj", "attn_v"), ("o_proj", "attn_output")):
        matrix(writer, prefix + target + ".weight", getattr(attn, source).weight,
               quantize, dequantize, qtype)
    scalar(writer, prefix + "attn_q_norm.weight", 1 + attn.q_norm.weight.detach().numpy())
    scalar(writer, prefix + "attn_k_norm.weight", 1 + attn.k_norm.weight.detach().numpy())


def write_gguf(path, cfg, layers, embedding, output_norm, output):
    sys.path.insert(0, str(LLAMA_GGUF))
    from gguf import GGUFWriter, GGMLQuantizationType
    from gguf.quants import quantize, dequantize

    qtype = GGMLQuantizationType.Q8_0
    writer = GGUFWriter(path, "qwen35")
    model_metadata(writer, cfg)
    matrix(writer, "token_embd.weight", embedding.weight, quantize, dequantize, qtype)
    scalar(writer, "output_norm.weight", 1 + output_norm.weight.detach().numpy())
    matrix(writer, "output.weight", output.weight, quantize, dequantize, qtype)
    for index, layer in enumerate(layers):
        common_tensors(writer, layer, index, quantize, dequantize, qtype)
        if layer.block_type == "linear_attention":
            recurrent_tensors(writer, layer, index, quantize, dequantize, qtype)
        else:
            attention_tensors(writer, layer, index, quantize, dequantize, qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def generate(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    environment, sources = qwen35_source.load(torch, args.source_cache)
    cfg = configuration()
    layers = torch.nn.ModuleList([environment["Qwen3_5DecoderLayer"](cfg, index)
                                  for index in range(len(LAYER_TYPES))])
    embedding = torch.nn.Embedding(32, cfg.hidden_size)
    output_norm = environment["Qwen3_5RMSNorm"](cfg.hidden_size, eps=cfg.rms_norm_eps)
    output = torch.nn.Linear(cfg.hidden_size, 32, bias=False)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    initialize(torch, generator, layers, embedding, output_norm, output)
    prefill = execute(torch, environment, cfg, layers, embedding, output_norm, output, False)
    decode = execute(torch, environment, cfg, layers, embedding, output_norm, output, True)
    check_runs(torch, prefill, decode)
    args.output.mkdir(parents=True, exist_ok=True)
    gguf = args.output / "qwen35-four-layer.gguf"
    write_gguf(gguf, cfg, layers, embedding, output_norm, output)
    oracle = {"schema": "leone.qwen35.model-oracle.v1", "status": "executed",
              "scope": "synthetic untrained four-layer text model",
              "tokens": TOKENS, "config": vars(cfg), "tolerance": qwen35_cases.TOLERANCE,
              "global_weights": {"embedding": record(embedding.weight),
                                 "output_norm": record(output_norm.weight),
                                 "output": record(output.weight)},
              "layer_weights": [{name: record(value) for name, value in layer.state_dict().items()}
                                for layer in layers],
              "prefill": prefill, "decode": decode}
    oracle_path = args.output / "qwen35-four-layer-oracle.json"
    oracle_path.write_text(json.dumps(oracle, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    encoded = args.output / "qwen35-four-layer-gguf.hex"
    encoded.write_text(gguf.read_bytes().hex() + "\n")
    manifest = {"schema": "leone.qwen35.model-fixture.v1", "status": "executed",
                "scope": "synthetic untrained four-layer text model; CPU FP32 upstream execution; exact Q8_0 matrix roundtrip",
                "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "sources": sources,
                "scripts": {path.name: sha256(path.read_bytes()) for path in
                            (Path(__file__), Path(qwen35_cases.__file__), Path(qwen35_source.__file__))},
                "gguf_writer_sha256": sha256((LLAMA_GGUF / "gguf/gguf_writer.py").read_bytes()),
                "gguf_quant_sha256": sha256((LLAMA_GGUF / "gguf/quants.py").read_bytes()),
                "fixtures": [checked_file(gguf), checked_file(encoded), checked_file(oracle_path)]}
    (args.output / "qwen35-four-layer-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.keep_gguf:
        gguf.unlink()
    print(json.dumps({"status": "executed", "fixtures": manifest["fixtures"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "fixtures")
    parser.add_argument("--keep-gguf", action="store_true")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
