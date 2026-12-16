//! Defines bounded block convolution and sparse conditional selector operations.

use super::{nonzero, BackendError, BufferLayout};

/// Selects the kernel before or after one draft attention or MLP operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftConvPhase {
    Prepare,
    Finish,
}

impl DraftConvPhase {
    pub const fn index(self) -> usize {
        match self {
            Self::Prepare => 0,
            Self::Finish => 1,
        }
    }
}

/// Checks a block-local grouped dynamic convolution.
///
/// FP32 activations use `[rows][hidden]`. Dynamic coefficients use
/// `[rows][2][kernel][hidden/group_size]`. BF16 base weights use
/// `[2][kernel][hidden]`. Rows before the block start contain zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedConvShape {
    rows: usize,
    hidden: usize,
    kernel: usize,
    group_size: usize,
    activations: BufferLayout,
    dynamic: BufferLayout,
    base: BufferLayout,
}

/// Borrows one block's activations and both phases of its convolution weights.
pub struct GroupedConvInputs<'a, T> {
    pub input: &'a T,
    pub dynamic: &'a T,
    pub base: &'a T,
}

impl GroupedConvShape {
    pub fn new(
        rows: usize,
        hidden: usize,
        kernel: usize,
        group_size: usize,
    ) -> Result<Self, BackendError> {
        nonzero("draft convolution rows", rows)?;
        nonzero("draft convolution hidden width", hidden)?;
        nonzero("draft convolution kernel width", kernel)?;
        nonzero("draft convolution group size", group_size)?;
        if !hidden.is_multiple_of(group_size) {
            return Err(invalid("group size must divide the hidden width"));
        }
        let activations = float_layout(&[rows, hidden])?;
        let dynamic = float_layout(&[rows, 2, kernel, hidden / group_size])?;
        let base = bf16_layout(&[2, kernel, hidden])?;
        Ok(Self {
            rows,
            hidden,
            kernel,
            group_size,
            activations,
            dynamic,
            base,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn hidden(self) -> usize {
        self.hidden
    }
    pub const fn kernel(self) -> usize {
        self.kernel
    }
    pub const fn group_size(self) -> usize {
        self.group_size
    }
    pub const fn groups(self) -> usize {
        self.hidden / self.group_size
    }
    pub const fn activation_layout(self) -> BufferLayout {
        self.activations
    }
    pub const fn dynamic_layout(self) -> BufferLayout {
        self.dynamic
    }
    pub const fn base_layout(self) -> BufferLayout {
        self.base
    }
}

/// Checks batched top-k support and rank-factorized selector codebooks.
///
/// Token IDs use U32. Sparse scores and probabilities use `[rows][top_k]`.
/// Codebooks retain BF16 `[vocabulary][rank]` weights. Projected hidden rows
/// use FP32 `[rows][rank]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorShape {
    rows: usize,
    vocabulary: usize,
    rank: usize,
    top_k: usize,
    logits: BufferLayout,
    projected: BufferLayout,
    codebook: BufferLayout,
    ids: BufferLayout,
    sparse: BufferLayout,
}

impl SelectorShape {
    pub fn new(
        rows: usize,
        vocabulary: usize,
        rank: usize,
        top_k: usize,
    ) -> Result<Self, BackendError> {
        validate_selector_dimensions(rows, vocabulary, rank, top_k)?;
        Ok(Self {
            rows,
            vocabulary,
            rank,
            top_k,
            logits: float_layout(&[rows, vocabulary])?,
            projected: float_layout(&[rows, rank])?,
            codebook: bf16_layout(&[vocabulary, rank])?,
            ids: BufferLayout::u32(product(&[rows, top_k])?)?,
            sparse: float_layout(&[rows, top_k])?,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn vocabulary(self) -> usize {
        self.vocabulary
    }
    pub const fn rank(self) -> usize {
        self.rank
    }
    pub const fn top_k(self) -> usize {
        self.top_k
    }
    pub const fn logits_layout(self) -> BufferLayout {
        self.logits
    }
    pub const fn projected_layout(self) -> BufferLayout {
        self.projected
    }
    pub const fn codebook_layout(self) -> BufferLayout {
        self.codebook
    }
    pub const fn ids_layout(self) -> BufferLayout {
        self.ids
    }
    pub const fn sparse_layout(self) -> BufferLayout {
        self.sparse
    }
}

fn validate_selector_dimensions(
    rows: usize,
    vocabulary: usize,
    rank: usize,
    top_k: usize,
) -> Result<(), BackendError> {
    nonzero("selector rows", rows)?;
    nonzero("selector vocabulary", vocabulary)?;
    nonzero("selector rank", rank)?;
    nonzero("selector top-k", top_k)?;
    if top_k > vocabulary || u32::try_from(vocabulary).is_err() {
        return Err(invalid("top-k must fit a U32 vocabulary"));
    }
    Ok(())
}

/// Checks one predecessor-conditioned selector row and its temperature.
///
/// Zero temperature produces a point mass at the first maximal score.
/// Positive temperature normalizes scores over the selected support only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectorStep {
    shape: SelectorShape,
    row: usize,
    temperature: f32,
}

impl SelectorStep {
    pub fn new(shape: SelectorShape, row: usize, temperature: f32) -> Result<Self, BackendError> {
        if row >= shape.rows() {
            return Err(invalid("selector row exceeds the prepared batch"));
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(invalid(
                "selector temperature must be finite and nonnegative",
            ));
        }
        Ok(Self {
            shape,
            row,
            temperature,
        })
    }

    pub const fn shape(self) -> SelectorShape {
        self.shape
    }
    pub const fn row(self) -> usize {
        self.row
    }
    pub const fn temperature(self) -> f32 {
        self.temperature
    }
}

/// Borrows admitted selector inputs, including one actual predecessor token.
///
/// Support IDs and unary scores come from [`super::Backend::selector_top_k`].
/// The predecessor buffer contains one U32 entry. Only the selected row and
/// referenced codebook rows participate in arithmetic validation.
pub struct ConditionalSelectorInputs<'a, T> {
    pub projected_hidden: &'a T,
    pub support_ids: &'a T,
    pub unary_scores: &'a T,
    pub predecessor: &'a T,
    pub predecessor_codebook: &'a T,
    pub successor_codebook: &'a T,
}

/// Borrows sparse FP32 score and probability buffers for every proposal row.
///
/// One call replaces the selected row. Other rows remain unchanged.
/// The sampler retains the law it actually samples. Further normalization of
/// these probabilities changes that law and must also change retained q.
pub struct ConditionalSelectorOutputs<'a, T> {
    pub scores: &'a mut T,
    pub probabilities: &'a mut T,
}

fn product(dimensions: &[usize]) -> Result<usize, BackendError> {
    dimensions
        .iter()
        .try_fold(1_usize, |total, value| total.checked_mul(*value))
        .ok_or(BackendError::SizeOverflow {
            field: "DFlash2 buffer elements",
        })
}

fn float_layout(dimensions: &[usize]) -> Result<BufferLayout, BackendError> {
    BufferLayout::f32(product(dimensions)?)
}

fn bf16_layout(dimensions: &[usize]) -> Result<BufferLayout, BackendError> {
    BufferLayout::bf16(product(dimensions)?)
}

fn invalid(detail: &'static str) -> BackendError {
    BackendError::operation("check DFlash2 operation", detail)
}

pub(super) fn unsupported(operation: &'static str) -> BackendError {
    BackendError::operation(operation, "the backend does not support DFlash2 operations")
}
