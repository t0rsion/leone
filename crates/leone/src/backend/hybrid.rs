//! Defines FP32 activation operations around quantized hybrid projections.
//!
//! Operations check shape and storage before dispatch. Numerical failures may
//! be reported by the next backend synchronization. A failed token's private
//! outputs are discarded. Numerical failures leave their contents unspecified.
//! Synchronization reports and clears a pending
//! numerical error; later operations cannot clear it before that boundary.
//! These operations never permute packed model-weight bytes.

use super::{
    nonzero, validate_positive, BackendError, BufferLayout, GatedDeltaShape, Position, VectorShape,
};

/// The physical order of projected recurrent value heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadOrder {
    Grouped,
    GgufTiled,
}

/// Binds checked recurrent dimensions to their physical projection order.
///
/// Recurrent matrices always use grouped heads. Convolution history retains
/// the projection order. Query and key head order is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadLayout {
    delta: GatedDeltaShape,
    order: HeadOrder,
    packed_qkv_elements: usize,
}

impl HeadLayout {
    pub fn new(delta: GatedDeltaShape, order: HeadOrder) -> Result<Self, BackendError> {
        let packed_qkv_elements = packed_qkv_elements(delta)?;
        Ok(Self {
            delta,
            order,
            packed_qkv_elements,
        })
    }
    pub const fn delta(self) -> GatedDeltaShape {
        self.delta
    }
    pub const fn order(self) -> HeadOrder {
        self.order
    }

    /// Returns the physical index of one canonical grouped value head.
    pub fn stored_head(self, grouped: usize) -> Result<usize, BackendError> {
        if grouped >= self.delta.value_heads() {
            return Err(BackendError::operation(
                "map recurrent head",
                "grouped head index exceeds value head count",
            ));
        }
        let ratio = self.delta.value_heads() / self.delta.key_heads();
        Ok(match self.order {
            HeadOrder::Grouped => grouped,
            HeadOrder::GgufTiled => (grouped % ratio) * self.delta.key_heads() + grouped / ratio,
        })
    }

    pub const fn packed_qkv_elements(self) -> usize {
        self.packed_qkv_elements
    }
}

fn packed_qkv_elements(delta: GatedDeltaShape) -> Result<usize, BackendError> {
    let count = delta
        .query_elements()
        .checked_mul(2)
        .and_then(|count| count.checked_add(delta.value_elements()))
        .ok_or(BackendError::SizeOverflow {
            field: "packed recurrent QKV elements",
        })?;
    BufferLayout::f32(count)?;
    Ok(count)
}

/// Selects the direction of an FP32 value-head permutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadDirection {
    StoredToGrouped,
    GroupedToStored,
}

/// Checks one interleaved `[head][query_then_gate][head_dim]` projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryGateShape {
    heads: usize,
    head_dim: usize,
    elements: usize,
    packed_elements: usize,
}

impl QueryGateShape {
    pub fn new(heads: usize, head_dim: usize) -> Result<Self, BackendError> {
        let elements = VectorShape::new(heads, head_dim)?.elements()?;
        let packed_elements = elements.checked_mul(2).ok_or(BackendError::SizeOverflow {
            field: "query gate elements",
        })?;
        BufferLayout::f32(packed_elements)?;
        Ok(Self {
            heads,
            head_dim,
            elements,
            packed_elements,
        })
    }
    pub const fn heads(self) -> usize {
        self.heads
    }
    pub const fn head_dim(self) -> usize {
        self.head_dim
    }
    pub const fn elements(self) -> usize {
        self.elements
    }
    pub const fn packed_elements(self) -> usize {
        self.packed_elements
    }
}

/// Selects a text position or explicit temporal, height, and width coordinates.
///
/// Text positions broadcast one host or device scalar across all axes.
/// Explicit axes are host values. Device scalar storage follows `Position`.
pub enum MropePosition<'a, T> {
    Text(Position<'a, T>),
    Axes([usize; 3]),
}

impl<T> Copy for MropePosition<'_, T> {}
impl<T> Clone for MropePosition<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Checks per-head RMSNorm followed by partial interleaved MRoPE.
///
/// Norm weights contain direct scales. Rotary pairs split the first
/// `rotary_dim` elements into halves. The rest of each head is unchanged
/// after normalization. Section frequencies use temporal, height, width order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadNormRopeShape {
    vectors: VectorShape,
    rotary_dim: usize,
    theta: f32,
    sections: [usize; 3],
    epsilon: f32,
}

impl HeadNormRopeShape {
    pub fn new(
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        sections: [usize; 3],
        epsilon: f32,
    ) -> Result<Self, BackendError> {
        let vectors = VectorShape::new(heads, head_dim)?;
        BufferLayout::f32(vectors.elements()?)?;
        validate_rotary(head_dim, rotary_dim, sections)?;
        validate_positive("hybrid rotary theta", theta)?;
        validate_positive("hybrid RMSNorm epsilon", epsilon)?;
        Ok(Self {
            vectors,
            rotary_dim,
            theta,
            sections,
            epsilon,
        })
    }
    pub const fn vectors(self) -> VectorShape {
        self.vectors
    }
    pub const fn heads(self) -> usize {
        self.vectors.rows()
    }
    pub const fn head_dim(self) -> usize {
        self.vectors.columns()
    }
    pub const fn rotary_dim(self) -> usize {
        self.rotary_dim
    }
    pub const fn theta(self) -> f32 {
        self.theta
    }
    pub const fn sections(self) -> [usize; 3] {
        self.sections
    }
    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }
}

fn validate_rotary(
    head_dim: usize,
    rotary_dim: usize,
    sections: [usize; 3],
) -> Result<(), BackendError> {
    nonzero("hybrid rotary dimension", rotary_dim)?;
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(BackendError::operation(
            "hybrid rotary",
            "rotary width must be even and fit the head",
        ));
    }
    let half = rotary_dim / 2;
    let sum = sections
        .iter()
        .try_fold(0_usize, |sum, value| sum.checked_add(*value));
    if sum != Some(half) || sections[1] > (half + 1) / 3 || sections[2] > half / 3 {
        return Err(BackendError::operation(
            "hybrid rotary",
            "T/H/W sections do not fit interleaved frequencies",
        ));
    }
    Ok(())
}

/// Borrows stored-order projections and decay parameters, one scalar per head.
///
/// Inputs are finite. `negative_exp_a` is nonpositive and already contains
/// `-exp(A_log)`. Outputs use grouped heads. Decay may be negative infinity.
pub struct RecurrentGateInputs<'a, T> {
    pub alpha: &'a T,
    pub beta: &'a T,
    pub negative_exp_a: &'a T,
    pub dt_bias: &'a T,
}

pub(super) fn unsupported(operation: &'static str) -> BackendError {
    BackendError::operation(
        operation,
        "the backend does not support hybrid activation operations",
    )
}
