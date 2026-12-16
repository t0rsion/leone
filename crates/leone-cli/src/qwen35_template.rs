use leone::{ModelArchitecture, ModelConfig};
use std::io;

/// The two pinned Qwen3.5 chat-template profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen35Profile {
    NineB,
    TwentySevenB,
}

/// The reasoning effort accepted by the pinned 27B template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningEffort {
    XHigh,
    Medium,
    Low,
}

impl ReasoningEffort {
    pub(crate) fn parse(value: &str) -> Result<Self, io::Error> {
        match value {
            "xhigh" => Ok(Self::XHigh),
            "medium" => Ok(Self::Medium),
            "low" => Ok(Self::Low),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("reasoning effort is invalid: {value}"),
            )),
        }
    }
}

impl Qwen35Profile {
    /// Selects an official text template from checked model dimensions.
    pub(crate) fn from_config(config: &ModelConfig) -> Result<Self, io::Error> {
        match (
            config.architecture,
            config.n_layer,
            config.n_embd,
            config.vocab_size,
        ) {
            (ModelArchitecture::Qwen35, 32, 4096, 248320) => Ok(Self::NineB),
            (ModelArchitecture::Qwen35, 64, 5120, 248320) => Ok(Self::TwentySevenB),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Qwen3.5 chat template is unsupported for architecture {}, {} layers, width {}, and {} tokens",
                    config.architecture.name(), config.n_layer, config.n_embd, config.vocab_size
                ),
            )),
        }
    }

    pub(crate) const fn reasoning_instruction(
        self,
        effort: ReasoningEffort,
    ) -> Option<&'static str> {
        match (self, effort) {
            (Self::TwentySevenB, ReasoningEffort::XHigh) => Some(
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            ),
            (Self::TwentySevenB, ReasoningEffort::Low) => Some(
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            ),
            _ => None,
        }
    }

    pub(crate) const fn preserves_prior_reasoning(self) -> bool {
        matches!(self, Self::TwentySevenB)
    }
}
