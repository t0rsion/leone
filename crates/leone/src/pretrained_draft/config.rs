use super::{product, DraftError};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

/// The trained draft architecture declared by the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftArchitecture {
    DFlash,
    DFlash2(DFlash2Config),
}

/// DFlash2 convolution and candidate-selector dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2Config {
    pub kernel: usize,
    pub group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

/// Dimensions validated independently of target attention dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftDimensions {
    pub hidden: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub layers: usize,
    pub target_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// Visibility for one draft attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftAttention {
    Full { causal: bool },
    Sliding { causal: bool, window: NonZeroUsize },
}

impl DraftAttention {
    /// Returns whether an absolute key position is visible to a query.
    pub fn visible(self, query: usize, key: usize) -> bool {
        match self {
            Self::Full { causal } => !causal || key <= query,
            Self::Sliding { causal, window } => {
                (!causal || key <= query) && query.abs_diff(key) < window.get()
            }
        }
    }

    pub(super) fn retained(self, tokens: usize) -> usize {
        match self {
            Self::Full { .. } => tokens,
            Self::Sliding { window, .. } => tokens.min(window.get() - 1),
        }
    }
}

/// A checked DFlash or DFlash2 configuration with default Qwen3 RoPE.
#[derive(Debug, Clone)]
pub struct DraftConfig {
    pub(super) dimensions: DraftDimensions,
    pub(super) architecture: DraftArchitecture,
    pub(super) attention: Vec<DraftAttention>,
    pub(super) feature_layers: Vec<usize>,
    pub(super) block_size: NonZeroUsize,
    pub(super) mask_token: u32,
    pub(super) epsilon: f32,
    pub(super) theta: f32,
    pub(super) max_context: usize,
}

#[derive(Deserialize)]
struct RawConfig {
    architectures: Vec<String>,
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_target_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    hidden_act: String,
    attention_bias: bool,
    attention_dropout: f32,
    layer_types: Vec<String>,
    #[serde(default)]
    is_causal: Option<bool>,
    sliding_window: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    block_size: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(flatten)]
    scaling: RawScaling,
    dflash_config: RawDraft,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRope {
    rope_type: String,
    rope_theta: f32,
}

#[derive(Deserialize)]
struct RawDraft {
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    #[serde(default, deserialize_with = "present_value")]
    block_size: Option<usize>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
    #[serde(flatten)]
    scaling: RawScaling,
}

#[derive(Deserialize)]
struct RawScaling {
    #[serde(default, deserialize_with = "present_value")]
    input_embedding_scale: Option<f32>,
    #[serde(default, deserialize_with = "present_value")]
    output_multiplier: Option<f32>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

fn present_value<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

fn invalid(message: &str) -> DraftError {
    DraftError::Config(message.to_owned())
}

impl DraftConfig {
    /// Parses a published configuration and rejects unsupported numerical paths.
    pub fn from_json(json: &[u8]) -> Result<Self, DraftError> {
        let raw: RawConfig = serde_json::from_slice(json)?;
        validate_numerics(&raw)?;
        let dimensions = dimensions(&raw)?;
        validate_features(&raw, dimensions)?;
        Self::build(raw, dimensions)
    }

    fn build(raw: RawConfig, dimensions: DraftDimensions) -> Result<Self, DraftError> {
        let architecture = architecture(&raw, dimensions)?;
        let attention = raw
            .layer_types
            .iter()
            .map(|kind| attention(kind, &raw))
            .collect::<Result<_, _>>()?;
        let block_size = NonZeroUsize::new(
            raw.dflash_config
                .block_size
                .or(raw.block_size)
                .unwrap_or(16),
        )
        .ok_or_else(|| invalid("block_size must be positive"))?;
        if block_size.get() > raw.max_position_embeddings {
            return Err(invalid("block_size exceeds the context capacity"));
        }
        Ok(Self {
            dimensions,
            architecture,
            attention,
            block_size,
            theta: theta(&raw)?,
            epsilon: raw.rms_norm_eps,
            max_context: raw.max_position_embeddings,
            mask_token: raw.dflash_config.mask_token_id,
            feature_layers: raw.dflash_config.target_layer_ids,
        })
    }

    pub const fn dimensions(&self) -> DraftDimensions {
        self.dimensions
    }
    pub const fn architecture(&self) -> DraftArchitecture {
        self.architecture
    }
    pub fn attention(&self) -> &[DraftAttention] {
        &self.attention
    }
    pub fn feature_layers(&self) -> &[usize] {
        &self.feature_layers
    }
    pub const fn block_size(&self) -> NonZeroUsize {
        self.block_size
    }
    pub const fn mask_token(&self) -> u32 {
        self.mask_token
    }
    pub const fn maximum_context(&self) -> usize {
        self.max_context
    }
}

fn validate_numerics(raw: &RawConfig) -> Result<(), DraftError> {
    validate_family(raw)?;
    if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
        return Err(invalid("rms_norm_eps must be finite and positive"));
    }
    validate_scaling(raw)
}

fn validate_family(raw: &RawConfig) -> Result<(), DraftError> {
    if raw.model_type != "qwen3"
        || raw.hidden_act != "silu"
        || raw.attention_bias
        || raw.attention_dropout != 0.0
    {
        return Err(invalid(
            "draft requires Qwen3 SiLU without attention bias or dropout",
        ));
    }
    Ok(())
}

fn validate_scaling(raw: &RawConfig) -> Result<(), DraftError> {
    let draft = &raw.dflash_config.scaling;
    if draft
        .input_embedding_scale
        .or(raw.scaling.input_embedding_scale)
        .unwrap_or(1.0)
        != 1.0
        || draft
            .output_multiplier
            .or(raw.scaling.output_multiplier)
            .unwrap_or(1.0)
            != 1.0
        || draft
            .final_logit_softcapping
            .or(raw.scaling.final_logit_softcapping)
            .unwrap_or(0.0)
            != 0.0
    {
        return Err(invalid(
            "embedding scaling and logit scaling are unsupported",
        ));
    }
    Ok(())
}

fn dimensions(raw: &RawConfig) -> Result<DraftDimensions, DraftError> {
    validate_axes(raw)?;
    if raw.layer_types.len() != raw.num_hidden_layers {
        return Err(invalid("layer_types must identify every draft layer"));
    }
    validate_weight_extents(raw)?;
    Ok(DraftDimensions {
        hidden: raw.hidden_size,
        feed_forward: raw.intermediate_size,
        vocabulary: raw.vocab_size,
        layers: raw.num_hidden_layers,
        target_layers: raw.num_target_layers,
        heads: raw.num_attention_heads,
        kv_heads: raw.num_key_value_heads,
        head_dim: raw.head_dim,
    })
}

fn validate_axes(raw: &RawConfig) -> Result<(), DraftError> {
    let values = [
        raw.hidden_size,
        raw.intermediate_size,
        raw.vocab_size,
        raw.num_hidden_layers,
        raw.num_target_layers,
        raw.num_attention_heads,
        raw.num_key_value_heads,
        raw.head_dim,
        raw.max_position_embeddings,
    ];
    if values.contains(&0) || raw.vocab_size > u32::MAX as usize {
        return Err(invalid(
            "dimensions must be positive and vocabulary tokens must fit u32",
        ));
    }
    if !raw
        .num_attention_heads
        .is_multiple_of(raw.num_key_value_heads)
        || !raw.head_dim.is_multiple_of(2)
    {
        return Err(invalid(
            "query heads must group over KV heads and head_dim must be even",
        ));
    }
    Ok(())
}

fn validate_weight_extents(raw: &RawConfig) -> Result<(), DraftError> {
    product(&[raw.num_attention_heads, raw.head_dim, raw.hidden_size])?;
    product(&[raw.intermediate_size, raw.hidden_size])?;
    product(&[raw.vocab_size, raw.hidden_size])?;
    Ok(())
}

fn validate_features(raw: &RawConfig, dimensions: DraftDimensions) -> Result<(), DraftError> {
    let ids = &raw.dflash_config.target_layer_ids;
    if ids.is_empty() || ids.iter().any(|id| *id >= dimensions.target_layers) {
        return Err(invalid(
            "target_layer_ids must identify target decoder outputs",
        ));
    }
    if ids.iter().copied().collect::<BTreeSet<_>>().len() != ids.len() {
        return Err(invalid("target_layer_ids must be distinct"));
    }
    if raw.dflash_config.mask_token_id as usize >= dimensions.vocabulary {
        return Err(invalid("mask_token_id is outside the target vocabulary"));
    }
    product(&[ids.len(), dimensions.hidden, dimensions.hidden])?;
    Ok(())
}

fn architecture(raw: &RawConfig, dims: DraftDimensions) -> Result<DraftArchitecture, DraftError> {
    match raw.architectures.as_slice() {
        [name] if name == "DFlashDraftModel" => Ok(DraftArchitecture::DFlash),
        [name] if name == "DFlash2DraftModel" => {
            dflash2(&raw.dflash_config, dims).map(DraftArchitecture::DFlash2)
        }
        _ => Err(invalid(
            "architecture must be DFlashDraftModel or DFlash2DraftModel",
        )),
    }
}

fn positive(value: Option<usize>) -> Result<usize, DraftError> {
    value
        .filter(|value| *value > 0)
        .ok_or_else(|| invalid("DFlash2 dimensions must be present and positive"))
}

fn dflash2(raw: &RawDraft, dims: DraftDimensions) -> Result<DFlash2Config, DraftError> {
    let result = dflash2_dimensions(raw)?;
    validate_dflash2_dimensions(result, dims)?;
    product(&[2, result.kernel, dims.hidden])?;
    product(&[2, result.kernel, dims.hidden / result.group, dims.hidden])?;
    product(&[result.selector_rank, dims.vocabulary])?;
    Ok(result)
}

fn dflash2_dimensions(raw: &RawDraft) -> Result<DFlash2Config, DraftError> {
    Ok(DFlash2Config {
        kernel: positive(raw.conv_kernel_size)?,
        group: positive(raw.conv_group_size)?,
        selector_rank: positive(raw.selector_rank)?,
        selector_top_k: positive(raw.selector_top_k)?,
    })
}

fn validate_dflash2_dimensions(
    result: DFlash2Config,
    dims: DraftDimensions,
) -> Result<(), DraftError> {
    if !dims.hidden.is_multiple_of(result.group) || result.selector_top_k > dims.vocabulary {
        return Err(invalid(
            "DFlash2 convolution groups or candidate count do not fit the model",
        ));
    }
    Ok(())
}

fn attention(kind: &str, raw: &RawConfig) -> Result<DraftAttention, DraftError> {
    match kind {
        "full_attention" => Ok(DraftAttention::Full {
            causal: raw.is_causal.unwrap_or(false),
        }),
        "sliding_attention" => Ok(DraftAttention::Sliding {
            causal: raw.is_causal.unwrap_or(true),
            window: raw
                .sliding_window
                .and_then(NonZeroUsize::new)
                .filter(|window| window.get() > 1)
                .ok_or_else(|| invalid("sliding_window must exceed one"))?,
        }),
        _ => Err(invalid("draft layer type is unsupported")),
    }
}

fn theta(raw: &RawConfig) -> Result<f32, DraftError> {
    if raw.rope_scaling.is_some() {
        return Err(invalid("scaled RoPE is unsupported"));
    }
    let theta = match &raw.rope_parameters {
        Some(rope) if rope.rope_type == "default" => rope.rope_theta,
        Some(_) => return Err(invalid("draft requires default RoPE")),
        None => raw
            .rope_theta
            .ok_or_else(|| invalid("rope_theta is missing"))?,
    };
    if !theta.is_finite() || theta <= 0.0 {
        return Err(invalid("rope_theta must be finite and positive"));
    }
    Ok(theta)
}
