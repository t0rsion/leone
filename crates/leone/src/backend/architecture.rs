/// A decoder architecture with an explicit execution contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    /// Qwen3 with per-head query and key RMS normalization.
    Qwen3,
    /// Qwen3.5 with recurrent and full-attention text layers.
    Qwen35,
    /// Llama with direct query and key RoPE.
    Llama,
}

impl ModelArchitecture {
    /// Returns the stable GGUF architecture family name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen35 => "qwen35",
            Self::Llama => "llama",
        }
    }

    /// Returns true when this architecture supports a decode graph.
    pub const fn decode_graph_supported(self) -> bool {
        !matches!(self, Self::Qwen35)
    }
}
