"""Execute hash-pinned DFlash and Transformers definitions on CPU."""

from __future__ import annotations

from types import SimpleNamespace

import qwen35_source


TRANSFORMERS = qwen35_source.BASE
SOURCES = {
    "cache": {**qwen35_source.SOURCES["cache"], "definitions": (
        "CacheLayerMixin", "DynamicLayer", "DynamicSlidingWindowLayer",
        "LinearAttentionCacheLayerMixin", "LinearAttentionLayer", "Cache",
    )},
    "qwen3": {
        "url": TRANSFORMERS + "models/qwen3/modeling_qwen3.py",
        "sha256": "ca9535e36ea4e689c76d7d753b91aec9ea00da837fbf223c8ea4c01a3b50cac0",
        "definitions": ("Qwen3RMSNorm", "Qwen3MLP", "Qwen3RotaryEmbedding", "rotate_half"),
    },
    "attention": {
        "url": TRANSFORMERS + "integrations/sdpa_attention.py",
        "sha256": "0523b9e7b375941b91c226aa850ffc18af709d8f697701fd16f2babaec32f23f",
        "definitions": ("repeat_kv", "use_gqa_in_sdpa", "create_position_bias_mask", "sdpa_attention_forward"),
    },
    "dflash": {
        "url": "https://raw.githubusercontent.com/z-lab/dflash/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py",
        "sha256": "f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e",
        "definitions": (
            "build_target_layer_ids", "extract_context_feature", "_sampling_probs", "_sample_probs",
            "_draft_config", "_draft_value", "_attention_mask", "apply_rotary_pos_emb",
            "Qwen3DFlashAttention", "Qwen3DFlashDecoderLayer", "_grouped_dynamic_convolve",
            "GroupedDynamicCausalConv", "CandidateSelector", "DFlashDraftModel", "DFlash2DraftModel",
        ),
    },
}


def load(torch, directory):
    class UntrainedBase(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config

        def post_init(self):
            pass

    environment = qwen35_source.namespace(torch)
    environment.update({
        "Qwen3PreTrainedModel": UntrainedBase,
        "Qwen3Config": SimpleNamespace,
        "PagedAttentionCache": type("UnusedPagedCache", (), {}),
        "_is_torch_xpu_available": False, "_is_torch_npu_available": False,
        "_is_torch_mps_available": False,
        "_is_torch_greater_or_equal_than_2_8": True,
        "_is_torch_greater_or_equal_than_2_13": True,
    })
    for name, spec in SOURCES.items():
        source = qwen35_source.verified_source(spec, directory)
        tree = qwen35_source.selected_module(source, spec["definitions"])
        exec(compile(tree, spec["url"], "exec"), environment)
        if name == "attention":
            environment["ALL_ATTENTION_FUNCTIONS"] = {"sdpa": environment["sdpa_attention_forward"]}
    return environment
