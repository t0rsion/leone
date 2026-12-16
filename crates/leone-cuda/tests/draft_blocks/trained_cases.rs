pub(super) struct ModelCase {
    pub name: &'static str,
    pub target: &'static str,
    pub checkpoint: &'static str,
    pub config: &'static str,
}

pub(super) const NINE_BILLION: ModelCase = ModelCase {
    name: "dflash9b",
    target: "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf",
    checkpoint: "models/Qwen3.5-9B-DFlash-5fc3b3/model.safetensors",
    config: "research/model_configs/qwen3.5-9b-dflash-config.json",
};

pub(super) const EIGHT_BILLION: ModelCase = ModelCase {
    name: "dflash8b",
    target: "models/Qwen3-8B-Q4_K_M.gguf",
    checkpoint: "models/Qwen3-8B-DFlash-9b41424b/model.safetensors",
    config: "research/model_configs/qwen3-8b-dflash-config.json",
};
