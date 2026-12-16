//! Defines the FP32 state contracts used by Qwen's gated delta rule.
//!
//! The recurrence and convolution layout follow the upstream
//! [Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
//! Model projections, output normalization, and output gating remain separate.

use super::{divisible, nonzero, BackendError, BufferLayout};

/// The batch-1 dimensions of one gated delta rule update.
///
/// Query and key heads repeat consecutively across value heads. State uses
/// `[value_head][key_dim][value_dim]` order. Every buffer contains FP32 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaShape {
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    query_elements: usize,
    value_elements: usize,
    state_elements: usize,
}

impl GatedDeltaShape {
    /// Checks nonzero dimensions, grouped heads, and FP32 allocation sizes.
    pub fn new(
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
    ) -> Result<Self, BackendError> {
        nonzero("gated delta key heads", key_heads)?;
        nonzero("gated delta value heads", value_heads)?;
        nonzero("gated delta key dimension", key_dim)?;
        nonzero("gated delta value dimension", value_dim)?;
        divisible("gated delta value heads", value_heads, key_heads)?;
        let query_elements = checked_product(key_heads, key_dim)?;
        let value_elements = checked_product(value_heads, value_dim)?;
        let state_elements = checked_product(value_elements, key_dim)?;
        Ok(Self {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            query_elements,
            value_elements,
            state_elements,
        })
    }

    pub const fn key_heads(self) -> usize {
        self.key_heads
    }

    pub const fn value_heads(self) -> usize {
        self.value_heads
    }

    pub const fn key_dim(self) -> usize {
        self.key_dim
    }

    pub const fn value_dim(self) -> usize {
        self.value_dim
    }

    pub const fn query_elements(self) -> usize {
        self.query_elements
    }

    pub const fn value_elements(self) -> usize {
        self.value_elements
    }

    pub const fn state_elements(self) -> usize {
        self.state_elements
    }
}

/// Borrows projected inputs for one gated delta rule update.
///
/// Query and key use `[key_head][key_dim]`; value uses
/// `[value_head][value_dim]`. Each gate has one entry per value head.
/// `log_decay` is nonpositive, and `beta` lies in `[0, 1]`.
pub struct GatedDeltaStep<'a, T> {
    pub query: &'a T,
    pub key: &'a T,
    pub value: &'a T,
    pub log_decay: &'a T,
    pub beta: &'a T,
}

/// The dimensions of a depthwise causal convolution with FP32 state.
///
/// Weights and history use `[channel][kernel_width]` order, oldest value first.
/// History includes the current input after each update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CausalConvShape {
    channels: usize,
    kernel_width: usize,
    state_elements: usize,
}

impl CausalConvShape {
    /// Checks nonzero dimensions and the FP32 allocation size.
    pub fn new(channels: usize, kernel_width: usize) -> Result<Self, BackendError> {
        nonzero("causal convolution channels", channels)?;
        nonzero("causal convolution kernel width", kernel_width)?;
        Ok(Self {
            channels,
            kernel_width,
            state_elements: checked_product(channels, kernel_width)?,
        })
    }

    pub const fn channels(self) -> usize {
        self.channels
    }

    pub const fn kernel_width(self) -> usize {
        self.kernel_width
    }

    pub const fn state_elements(self) -> usize {
        self.state_elements
    }
}

/// The recurrent matrix and convolution history of one gated delta layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentShape {
    delta: GatedDeltaShape,
    convolution: CausalConvShape,
    payload_bytes: usize,
}

impl RecurrentShape {
    /// Derives convolution channels from the packed query, key, and value rows.
    pub fn new(delta: GatedDeltaShape, kernel_width: usize) -> Result<Self, BackendError> {
        let channels = delta
            .query_elements()
            .checked_mul(2)
            .and_then(|count| count.checked_add(delta.value_elements()))
            .ok_or(BackendError::SizeOverflow {
                field: "recurrent convolution channels",
            })?;
        let convolution = CausalConvShape::new(channels, kernel_width)?;
        let matrix_bytes = BufferLayout::f32(delta.state_elements())?.bytes();
        let history_bytes = BufferLayout::f32(convolution.state_elements())?.bytes();
        let payload_bytes =
            matrix_bytes
                .checked_add(history_bytes)
                .ok_or(BackendError::SizeOverflow {
                    field: "recurrent state payload bytes",
                })?;
        Ok(Self {
            delta,
            convolution,
            payload_bytes,
        })
    }

    pub const fn delta(self) -> GatedDeltaShape {
        self.delta
    }

    pub const fn convolution(self) -> CausalConvShape {
        self.convolution
    }

    /// Returns the FP32 matrix and history payload bytes for one position.
    pub const fn payload_bytes(self) -> usize {
        self.payload_bytes
    }
}

fn checked_product(left: usize, right: usize) -> Result<usize, BackendError> {
    let elements = left.checked_mul(right).ok_or(BackendError::SizeOverflow {
        field: "recurrent buffer elements",
    })?;
    BufferLayout::f32(elements)?;
    Ok(elements)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_rejects_zero_dimensions_and_ungrouped_heads() {
        for shape in [(0, 2, 4, 8), (1, 0, 4, 8), (1, 2, 0, 8), (1, 2, 4, 0)] {
            assert!(GatedDeltaShape::new(shape.0, shape.1, shape.2, shape.3).is_err());
        }
        assert!(GatedDeltaShape::new(2, 3, 4, 8).is_err());
        assert!(CausalConvShape::new(3, 0).is_err());
        assert!(CausalConvShape::new(0, 3).is_err());
    }

    #[test]
    fn shape_checks_bytes_before_any_allocation() {
        assert!(GatedDeltaShape::new(1, 1, usize::MAX / 2, 1).is_err());
        assert!(GatedDeltaShape::new(1, 1, 2, usize::MAX).is_err());
        assert!(CausalConvShape::new(usize::MAX, 2).is_err());
    }

    #[test]
    fn grouped_state_dimensions_use_value_heads() {
        let delta = GatedDeltaShape::new(2, 6, 3, 5).unwrap();
        let shape = RecurrentShape::new(delta, 4).unwrap();
        assert_eq!(delta.query_elements(), 6);
        assert_eq!(delta.value_elements(), 30);
        assert_eq!(delta.state_elements(), 90);
        assert_eq!(shape.convolution().channels(), 42);
        assert_eq!(shape.payload_bytes(), (90 + 42 * 4) * 4);
    }
}
