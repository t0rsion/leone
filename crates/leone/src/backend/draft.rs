//! Defines bounded draft projections, row copies, attention, and rotary plans.

mod attention;
pub use attention::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DraftKvRange, DraftKvSpan,
    FeatureKvView,
};

use super::{nonzero, validate_positive, BackendError, BufferLayout};

/// A row-major BF16 matrix retained as little-endian source bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseMatrix {
    rows: usize,
    columns: usize,
    layout: BufferLayout,
}

impl DenseMatrix {
    pub fn bf16(rows: usize, columns: usize) -> Result<Self, BackendError> {
        nonzero("dense matrix rows", rows)?;
        nonzero("dense matrix columns", columns)?;
        let layout = BufferLayout::bf16(product(rows, columns)?)?;
        Ok(Self {
            rows,
            columns,
            layout,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn columns(self) -> usize {
        self.columns
    }
    pub const fn layout(self) -> BufferLayout {
        self.layout
    }
}

/// Checks batched FP32 inputs and outputs around one BF16 matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseProjection {
    matrix: DenseMatrix,
    batch_rows: usize,
    input: BufferLayout,
    output: BufferLayout,
}

impl DenseProjection {
    pub fn new(matrix: DenseMatrix, batch_rows: usize) -> Result<Self, BackendError> {
        nonzero("dense projection batch rows", batch_rows)?;
        let input = BufferLayout::f32(product(batch_rows, matrix.columns())?)?;
        let output = BufferLayout::f32(product(batch_rows, matrix.rows())?)?;
        Ok(Self {
            matrix,
            batch_rows,
            input,
            output,
        })
    }

    pub const fn matrix(self) -> DenseMatrix {
        self.matrix
    }
    pub const fn batch_rows(self) -> usize {
        self.batch_rows
    }
    pub const fn input_layout(self) -> BufferLayout {
        self.input
    }
    pub const fn output_layout(self) -> BufferLayout {
        self.output
    }
}

/// Copies nonoverlapping FP32 rows between separate buffers.
///
/// Offsets and strides count elements. Strides are at least the row width.
/// Buffers may be larger than the checked extents. Other elements are unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F32RowCopy {
    rows: usize,
    width: usize,
    source_offset: usize,
    source_stride: usize,
    destination_offset: usize,
    destination_stride: usize,
    source_elements: usize,
    destination_elements: usize,
}

impl F32RowCopy {
    pub fn new(
        rows: usize,
        width: usize,
        source_offset: usize,
        source_stride: usize,
        destination_offset: usize,
        destination_stride: usize,
    ) -> Result<Self, BackendError> {
        nonzero("row copy rows", rows)?;
        nonzero("row copy width", width)?;
        let source_elements = row_extent(rows, width, source_offset, source_stride)?;
        let destination_elements = row_extent(rows, width, destination_offset, destination_stride)?;
        Ok(Self {
            rows,
            width,
            source_offset,
            source_stride,
            destination_offset,
            destination_stride,
            source_elements,
            destination_elements,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn width(self) -> usize {
        self.width
    }
    pub const fn source_offset(self) -> usize {
        self.source_offset
    }
    pub const fn source_stride(self) -> usize {
        self.source_stride
    }
    pub const fn destination_offset(self) -> usize {
        self.destination_offset
    }
    pub const fn destination_stride(self) -> usize {
        self.destination_stride
    }
    pub const fn source_elements(self) -> usize {
        self.source_elements
    }
    pub const fn destination_elements(self) -> usize {
        self.destination_elements
    }
}

fn row_extent(
    rows: usize,
    width: usize,
    offset: usize,
    stride: usize,
) -> Result<usize, BackendError> {
    if stride < width {
        return Err(BackendError::operation(
            "copy FP32 rows",
            "row stride is smaller than its width",
        ));
    }
    let last = product(rows - 1, stride)?;
    let elements = sum(sum(offset, last)?, width)?;
    BufferLayout::f32(elements)?;
    Ok(elements)
}

/// Bounds draft execution and its independent full-width HalfSplit rotary plan.
///
/// Frequencies use FP32 `1 / theta.powf(2 * pair / head_dim)`.
/// Rotary storage contains `head_dim / 2` frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftExecutionSpec {
    head_dim: usize,
    theta: f32,
    max_rows: usize,
    max_position: usize,
    frequencies: BufferLayout,
}

impl DraftExecutionSpec {
    pub fn new(
        head_dim: usize,
        theta: f32,
        max_rows: usize,
        max_position: usize,
    ) -> Result<Self, BackendError> {
        nonzero("draft rotary head dimension", head_dim)?;
        nonzero("draft rotary maximum rows", max_rows)?;
        nonzero("draft rotary maximum position", max_position)?;
        validate_positive("draft rotary theta", theta)?;
        if !head_dim.is_multiple_of(2) || max_rows > max_position {
            return Err(BackendError::operation(
                "prepare draft rotary",
                "head width must be even and row bound must fit position bound",
            ));
        }
        let frequencies = BufferLayout::f32(head_dim / 2)?;
        BufferLayout::f32(product(max_rows, head_dim)?)?;
        Ok(Self {
            head_dim,
            theta,
            max_rows,
            max_position,
            frequencies,
        })
    }

    pub const fn head_dim(self) -> usize {
        self.head_dim
    }
    pub const fn theta(self) -> f32 {
        self.theta
    }
    pub const fn max_rows(self) -> usize {
        self.max_rows
    }
    pub const fn max_position(self) -> usize {
        self.max_position
    }
    pub const fn frequency_layout(self) -> BufferLayout {
        self.frequencies
    }

    /// Computes the f32 inverse rotary frequencies, one per rotary pair.
    ///
    /// Rejects a frequency that is not finite and positive.
    pub fn inverse_frequencies(self) -> Result<Vec<f32>, BackendError> {
        let pairs = self.frequencies.elements();
        let mut values = Vec::new();
        values
            .try_reserve_exact(pairs)
            .map_err(|error| BackendError::operation("prepare draft rotary", error))?;
        for pair in 0..pairs {
            let value = self
                .theta
                .powf(2.0 * pair as f32 / self.head_dim as f32)
                .recip();
            if !value.is_finite() || value <= 0.0 {
                return Err(BackendError::operation(
                    "prepare draft rotary",
                    "frequencies must be finite and positive",
                ));
            }
            values.push(value);
        }
        Ok(values)
    }
}

/// Owns admitted frequencies and an opaque numerical-validation binding.
///
/// Validation uses one U32 entry. Backends may share its physical allocation
/// with their synchronization state. Aliases charge that allocation once.
#[derive(Debug)]
pub struct DraftExecutionPlan<T> {
    spec: DraftExecutionSpec,
    frequencies: T,
    validation: T,
}

impl<T> DraftExecutionPlan<T> {
    /// Binds backend-prepared frequency and validation buffers to their specification.
    ///
    /// The backend rejects a foreign validation binding before arithmetic dispatch.
    /// Callers do not modify the opaque validation contents.
    pub fn from_buffers(spec: DraftExecutionSpec, frequencies: T, validation: T) -> Self {
        Self {
            spec,
            frequencies,
            validation,
        }
    }

    pub const fn spec(&self) -> DraftExecutionSpec {
        self.spec
    }
    pub const fn frequencies(&self) -> &T {
        &self.frequencies
    }
    pub const fn validation(&self) -> &T {
        &self.validation
    }

    pub fn validate_rows(&self, rows: usize) -> Result<(), BackendError> {
        if rows > self.spec.max_rows() {
            return Err(BackendError::operation(
                "draft execution",
                "row count exceeds the prepared bound",
            ));
        }
        Ok(())
    }

    pub fn validate_attention(&self, shape: BlockAttentionShape) -> Result<(), BackendError> {
        self.validate_rows(shape.rows())?;
        if shape.head_dim() != self.spec.head_dim()
            || shape.query_start() + shape.rows() > self.spec.max_position()
        {
            return Err(BackendError::operation(
                "draft block attention",
                "attention shape exceeds the prepared specification",
            ));
        }
        Ok(())
    }
}

/// Checks token-major `[rows][heads][head_dim]` values for one rotary plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftRotaryBatch {
    spec: DraftExecutionSpec,
    rows: usize,
    heads: usize,
    start: usize,
    layout: BufferLayout,
}

impl DraftRotaryBatch {
    pub fn new(
        spec: DraftExecutionSpec,
        rows: usize,
        heads: usize,
        start: usize,
    ) -> Result<Self, BackendError> {
        nonzero("draft rotary rows", rows)?;
        nonzero("draft rotary heads", heads)?;
        if rows > spec.max_rows() || sum(start, rows)? > spec.max_position() {
            return Err(BackendError::operation(
                "apply draft rotary",
                "batch exceeds the rotary plan bounds",
            ));
        }
        let layout = BufferLayout::f32(product(product(rows, heads)?, spec.head_dim())?)?;
        Ok(Self {
            spec,
            rows,
            heads,
            start,
            layout,
        })
    }

    pub const fn spec(self) -> DraftExecutionSpec {
        self.spec
    }
    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn heads(self) -> usize {
        self.heads
    }
    pub const fn start(self) -> usize {
        self.start
    }
    pub const fn layout(self) -> BufferLayout {
        self.layout
    }

    pub fn validate_plan<T>(self, plan: &DraftExecutionPlan<T>) -> Result<(), BackendError> {
        if self.spec != plan.spec() {
            return Err(BackendError::operation(
                "apply draft rotary",
                "batch belongs to a different rotary specification",
            ));
        }
        Ok(())
    }
}

fn product(left: usize, right: usize) -> Result<usize, BackendError> {
    left.checked_mul(right).ok_or(BackendError::SizeOverflow {
        field: "draft buffer elements",
    })
}

fn sum(left: usize, right: usize) -> Result<usize, BackendError> {
    left.checked_add(right).ok_or(BackendError::SizeOverflow {
        field: "draft buffer range",
    })
}

pub(super) fn unsupported(operation: &'static str) -> BackendError {
    BackendError::operation(operation, "the backend does not support draft operations")
}
