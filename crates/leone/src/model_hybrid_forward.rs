//! Executes position-major hybrid rows with shared arithmetic for decode and prefill.
#[path = "model_hybrid_forward/rows.rs"]
pub(crate) mod rows;
use crate::backend::{HeadLayout, HeadNormRopeShape, HeadOrder, QueryGateShape};
use crate::{AttentionShape, BackendError, GatedDeltaShape, RecurrentShape, VectorShape};
use leone_gguf::qwen35::{Qwen35Config, Qwen35Dimensions};
#[derive(Debug, Clone, Copy, PartialEq)]
struct HybridPlan {
    hidden: VectorShape,
    feed_forward: usize,
    inner: VectorShape,
    attention: AttentionShape,
    recurrent: RecurrentShape,
    heads: HeadLayout,
    query_gate: QueryGateShape,
    query_rope: HeadNormRopeShape,
    key_rope: HeadNormRopeShape,
    epsilon: f32,
}

impl HybridPlan {
    fn new(config: &Qwen35Config) -> Result<Self, BackendError> {
        let dimensions = config.dimensions();
        let epsilon = checked_f32(dimensions.rms_epsilon, "hybrid RMSNorm epsilon")?;
        let theta = checked_f32(dimensions.rope_theta, "hybrid rotary theta")?;
        let sections = text_sections(config.rotary_sections())?;
        let (recurrent, heads, inner) = recurrent_plan(dimensions)?;
        let (attention, query_gate, query_rope, key_rope) =
            attention_plan(dimensions, theta, sections, epsilon)?;
        Ok(Self {
            hidden: VectorShape::new(1, dimensions.hidden)?,
            feed_forward: dimensions.feed_forward,
            inner,
            attention,
            recurrent,
            heads,
            query_gate,
            query_rope,
            key_rope,
            epsilon,
        })
    }
}

fn recurrent_plan(
    dimensions: Qwen35Dimensions,
) -> Result<(RecurrentShape, HeadLayout, VectorShape), BackendError> {
    let delta = GatedDeltaShape::new(
        dimensions.recurrent_key_heads,
        dimensions.recurrent_value_heads,
        dimensions.recurrent_state_dim,
        dimensions.recurrent_state_dim,
    )?;
    Ok((
        RecurrentShape::new(delta, dimensions.convolution_kernel)?,
        HeadLayout::new(delta, HeadOrder::GgufTiled)?,
        VectorShape::new(
            dimensions.recurrent_value_heads,
            dimensions.recurrent_state_dim,
        )?,
    ))
}

fn attention_plan(
    dimensions: Qwen35Dimensions,
    theta: f32,
    sections: [usize; 3],
    epsilon: f32,
) -> Result<
    (
        AttentionShape,
        QueryGateShape,
        HeadNormRopeShape,
        HeadNormRopeShape,
    ),
    BackendError,
> {
    Ok((
        AttentionShape::new(
            dimensions.attention_heads,
            dimensions.attention_kv_heads,
            dimensions.attention_head_dim,
            dimensions.context_length,
        )?,
        QueryGateShape::new(dimensions.attention_heads, dimensions.attention_head_dim)?,
        HeadNormRopeShape::new(
            dimensions.attention_heads,
            dimensions.attention_head_dim,
            dimensions.rotary_dim,
            theta,
            sections,
            epsilon,
        )?,
        HeadNormRopeShape::new(
            dimensions.attention_kv_heads,
            dimensions.attention_head_dim,
            dimensions.rotary_dim,
            theta,
            sections,
            epsilon,
        )?,
    ))
}

fn checked_f32(value: f64, field: &'static str) -> Result<f32, BackendError> {
    let converted = value as f32;
    if converted.is_finite() && converted > 0.0 {
        Ok(converted)
    } else {
        Err(BackendError::InvalidPositiveFloat {
            field,
            value: converted,
        })
    }
}

fn text_sections(values: &[usize]) -> Result<[usize; 3], BackendError> {
    match values {
        [time, height, width] | [time, height, width, 0] => Ok([*time, *height, *width]),
        _ => Err(BackendError::operation(
            "check hybrid rotary sections",
            "text MRoPE needs three sections and a zero optional fourth section",
        )),
    }
}

#[cfg(test)]
#[path = "model_hybrid_forward_tests.rs"]
pub(crate) mod tests;

/// Bounds the activation storage of a one-row session workspace.
pub(crate) fn planned_hybrid_scratch_device_bytes(
    config: &Qwen35Config,
    vocabulary: usize,
) -> Result<u64, BackendError> {
    rows::activation_bytes(
        HybridPlan::new(config)?,
        vocabulary,
        std::num::NonZeroUsize::MIN,
        crate::backend::LogitRows::All,
    )
}

/// Bounds the activation storage of a row workspace.
pub(crate) fn planned_hybrid_row_activation_bytes(
    config: &Qwen35Config,
    vocabulary: usize,
    rows: std::num::NonZeroUsize,
    logits: crate::backend::LogitRows,
) -> Result<u64, BackendError> {
    self::rows::activation_bytes(HybridPlan::new(config)?, vocabulary, rows, logits)
}
