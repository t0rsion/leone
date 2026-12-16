"""Execute hash-pinned Transformers definitions without installing Transformers."""

from __future__ import annotations

import ast
import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from urllib.request import urlopen

REVISION = "536ecc007387a50e77603bb5d92100e9b07514cc"
BASE = f"https://raw.githubusercontent.com/huggingface/transformers/{REVISION}/src/transformers/"
SOURCES = {
    "model": {
        "url": BASE + "models/qwen3_5/modeling_qwen3_5.py",
        "sha256": "496958ed2dc0bbf3d2ca0c0368cee9129742f08a79104c0951f505ac29d5a4e0",
        "definitions": (
            "Qwen3_5TextRotaryEmbedding", "Qwen3_5RMSNormGated",
            "apply_mask_to_padding_states", "causal_conv1d_update", "causal_conv1d_fn",
            "l2norm", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
            "Qwen3_5GatedDeltaNet", "rotate_half", "apply_rotary_pos_emb", "repeat_kv",
            "eager_attention_forward", "Qwen3_5Attention", "Qwen3_5MLP",
            "Qwen3_5RMSNorm", "Qwen3_5DecoderLayer",
        ),
    },
    "cache": {
        "url": BASE + "cache_utils.py",
        "sha256": "2bef552bc39e8a4dc7ddfcf25740e6a4a7c4b836d92f5e56629a8ebfcd9cb246",
        "definitions": (
            "CacheLayerMixin", "DynamicLayer", "LinearAttentionCacheLayerMixin",
            "LinearAttentionLayer", "LinearAttentionAndFullAttentionLayer", "Cache",
        ),
    },
}
SOURCE_LIMIT = 1 << 20


def verified_source(spec, directory: Path):
    """Fetch at most one MiB and reject a source whose full hash differs."""
    path = directory / (spec["sha256"] + ".py")
    if path.exists():
        with path.open("rb") as stream:
            data = stream.read(SOURCE_LIMIT + 1)
    else:
        with urlopen(spec["url"], timeout=30) as response:
            data = response.read(SOURCE_LIMIT + 1)
    if len(data) > SOURCE_LIMIT:
        raise ValueError("upstream source exceeds the byte limit")
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("upstream source hash differs from the pin")
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data.decode("utf-8")


def selected_module(source, names):
    """Select whole definitions without changing decorators or function bodies."""
    tree = ast.parse(source)
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError("pinned source does not contain every required definition")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    return ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))


def identity_decorator(*_args, **_kwargs):
    return lambda definition: definition


class EagerAttention:
    """Select the pinned eager function and reject another attention backend."""

    @staticmethod
    def get_interface(name, default):
        if name != "eager":
            raise ValueError("fixture attention backend must be eager")
        return default


def namespace(torch):
    """Provide framework imports and disable optional fused kernel dispatch."""
    return {
        "__name__": "leone_pinned_qwen35",
        "torch": torch, "nn": torch.nn, "F": torch.nn.functional,
        "ABC": ABC, "abstractmethod": abstractmethod,
        "ACT2FN": {"silu": torch.nn.functional.silu},
        "GradientCheckpointingLayer": torch.nn.Module,
        "ALL_ATTENTION_FUNCTIONS": EagerAttention(),
        "use_kernel_forward_from_hub": identity_decorator,
        "use_kernel_func_from_hub_with_fallback": identity_decorator,
        "use_kernelized_func": identity_decorator,
        "force_accelerate_hooks": identity_decorator,
        "dynamic_rope_update": lambda function: function,
        "is_torchdynamo_exporting": lambda: False,
        "is_torchdynamo_compiling": torch.compiler.is_compiling,
    }


def load(torch, directory):
    """Execute the selected, unchanged cache and decoder definitions."""
    environment = namespace(torch)
    evidence = {}
    for name in ("cache", "model"):
        spec = SOURCES[name]
        source = verified_source(spec, directory)
        tree = selected_module(source, spec["definitions"])
        exec(compile(tree, spec["url"], "exec"), environment)
        evidence[name] = spec
    return environment, evidence
