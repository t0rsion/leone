//! Defines position-major row batches for the hybrid row engine.
//!
//! A row batch holds one token row for each of N sequences (decode) or T
//! consecutive token rows of one sequence (chunk). For rows of distinct
//! sequences, every row-batched operation gives row r the same bits alone or
//! in a batch. Buffers may hold more rows than a call uses: [`Rows`] and
//! [`RowsMut`] name the active prefix.

use std::num::NonZeroUsize;

use super::{
    AttentionShape, BackendError, BufferLayout, KvReadView, KvWriteSpan, Position, RecurrentShape,
};

/// Borrows the first `rows` rows of a position-major FP32 buffer.
///
/// Row `r` occupies elements `[r * width, (r + 1) * width)`. The buffer may
/// hold more rows. Backends check that the active rows fit the buffer.
pub struct Rows<'a, T> {
    buffer: &'a T,
    rows: NonZeroUsize,
    width: NonZeroUsize,
}

impl<T> Copy for Rows<'_, T> {}

impl<T> Clone for Rows<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> Rows<'a, T> {
    /// Checks nonzero dimensions and the FP32 element count of the active rows.
    pub fn new(buffer: &'a T, rows: usize, width: usize) -> Result<Self, BackendError> {
        let (rows, width) = active_rows(rows, width)?;
        Ok(Self {
            buffer,
            rows,
            width,
        })
    }

    pub fn buffer(&self) -> &'a T {
        self.buffer
    }

    pub const fn rows(&self) -> usize {
        self.rows.get()
    }

    pub const fn width(&self) -> usize {
        self.width.get()
    }

    /// Returns `rows * width`, which construction checked.
    pub const fn elements(&self) -> usize {
        self.rows.get() * self.width.get()
    }
}

/// Mutably borrows the first `rows` rows of a position-major FP32 buffer.
///
/// Layout matches [`Rows`]. Operations write only the active rows.
pub struct RowsMut<'a, T> {
    buffer: &'a mut T,
    rows: NonZeroUsize,
    width: NonZeroUsize,
}

impl<'a, T> RowsMut<'a, T> {
    /// Checks nonzero dimensions and the FP32 element count of the active rows.
    pub fn new(buffer: &'a mut T, rows: usize, width: usize) -> Result<Self, BackendError> {
        let (rows, width) = active_rows(rows, width)?;
        Ok(Self {
            buffer,
            rows,
            width,
        })
    }

    pub fn buffer(&mut self) -> &mut T {
        self.buffer
    }

    /// Returns the buffer for the rest of the borrow.
    pub fn into_buffer(self) -> &'a mut T {
        self.buffer
    }

    /// Borrows the same rows again for a shorter lifetime.
    pub fn reborrow(&mut self) -> RowsMut<'_, T> {
        RowsMut {
            buffer: self.buffer,
            rows: self.rows,
            width: self.width,
        }
    }

    pub const fn rows(&self) -> usize {
        self.rows.get()
    }

    pub const fn width(&self) -> usize {
        self.width.get()
    }

    /// Returns `rows * width`, which construction checked.
    pub const fn elements(&self) -> usize {
        self.rows.get() * self.width.get()
    }
}

fn active_rows(rows: usize, width: usize) -> Result<(NonZeroUsize, NonZeroUsize), BackendError> {
    let rows = NonZeroUsize::new(rows).ok_or(BackendError::Zero {
        field: "active rows",
    })?;
    let width = NonZeroUsize::new(width).ok_or(BackendError::Zero { field: "row width" })?;
    let elements = rows
        .get()
        .checked_mul(width.get())
        .ok_or(BackendError::SizeOverflow {
            field: "active row elements",
        })?;
    BufferLayout::f32(elements)?;
    Ok((rows, width))
}

/// Selects one RoPE position per row.
///
/// `Host` holds one absolute position per row. `Device` names a `u32` buffer
/// whose first `rows` entries are the positions; graph replay may change them.
pub enum RowPositions<'a, T> {
    Host(&'a [usize]),
    Device {
        positions: &'a T,
        rows: NonZeroUsize,
    },
}

impl<T> Copy for RowPositions<'_, T> {}

impl<T> Clone for RowPositions<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> RowPositions<'_, T> {
    pub fn rows(&self) -> usize {
        match self {
            Self::Host(positions) => positions.len(),
            Self::Device { rows, .. } => rows.get(),
        }
    }
}

/// The frozen layout of one sequence's recurrent state slab.
///
/// One FP32 allocation holds every GDN layer. Layer `l`'s matrix starts at
/// element `l * matrix_elements`. Layer `l`'s convolution window starts at
/// element `layers * matrix_elements + l * window_elements`. Byte offsets are
/// four times the element offsets. Matrices use
/// `[value_head][key_dim][value_dim]` order with grouped heads; windows use
/// `[channel][kernel_width]` order, oldest value first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentSlabLayout {
    shape: RecurrentShape,
    layers: NonZeroUsize,
    elements: usize,
}

impl RecurrentSlabLayout {
    /// Checks the layer count and the FP32 size of the whole slab.
    pub fn new(shape: RecurrentShape, layers: usize) -> Result<Self, BackendError> {
        let layers = NonZeroUsize::new(layers).ok_or(BackendError::Zero {
            field: "recurrent slab layers",
        })?;
        let per_layer = shape
            .delta()
            .state_elements()
            .checked_add(shape.convolution().state_elements())
            .ok_or(slab_overflow())?;
        let elements = per_layer.checked_mul(layers.get()).ok_or(slab_overflow())?;
        BufferLayout::f32(elements)?;
        Ok(Self {
            shape,
            layers,
            elements,
        })
    }

    pub const fn shape(self) -> RecurrentShape {
        self.shape
    }

    pub const fn layers(self) -> usize {
        self.layers.get()
    }

    /// Returns the FP32 element count of the whole slab.
    pub const fn elements(self) -> usize {
        self.elements
    }

    /// Returns the FP32 layout of the whole slab.
    pub fn buffer_layout(self) -> Result<BufferLayout, BackendError> {
        BufferLayout::f32(self.elements)
    }

    /// Returns the first element of layer `layer`'s recurrent matrix.
    pub fn matrix_offset(self, layer: usize) -> Result<usize, BackendError> {
        self.check_layer(layer)?;
        Ok(layer * self.shape.delta().state_elements())
    }

    /// Returns the first element of layer `layer`'s convolution window.
    pub fn window_offset(self, layer: usize) -> Result<usize, BackendError> {
        self.check_layer(layer)?;
        let matrices = self.layers.get() * self.shape.delta().state_elements();
        Ok(matrices + layer * self.shape.convolution().state_elements())
    }

    fn check_layer(self, layer: usize) -> Result<(), BackendError> {
        if layer < self.layers.get() {
            Ok(())
        } else {
            Err(BackendError::RowOutOfBounds {
                row: layer,
                rows: self.layers.get(),
            })
        }
    }
}

fn slab_overflow() -> BackendError {
    BackendError::SizeOverflow {
        field: "recurrent slab elements",
    }
}

/// One sequence's recurrent state and its rows in a position-major batch.
///
/// The sequence owns rows `[first_row, first_row + rows)` of the batch, in
/// token order. Sequences in one call own disjoint, ascending row ranges that
/// cover every active row.
pub struct RecurrentRows<'a, T> {
    pub state: &'a mut T,
    pub layer: usize,
    pub first_row: usize,
    pub rows: NonZeroUsize,
}

/// Position-major layer inputs for `recurrent_rows`.
///
/// `qkv` rows hold `2 * key_heads * key_dim + value_heads * value_dim`
/// projected values in stored order. `alpha` and `beta` rows hold one
/// stored-order scalar per value head. The rest are layer weights:
/// `convolution` uses `[channel][kernel_width]`; `negative_exp_a` and
/// `dt_bias` hold one stored-order scalar per value head.
pub struct RecurrentRowInputs<'a, T> {
    pub qkv: Rows<'a, T>,
    pub alpha: Rows<'a, T>,
    pub beta: Rows<'a, T>,
    pub convolution: &'a T,
    pub negative_exp_a: &'a T,
    pub dt_bias: &'a T,
}

/// One decode query row over its own complete KV view.
///
/// The view covers `[0, position]` without gaps: shared spans first, then the
/// row's private suffix.
pub struct DecodeRow<'a, T> {
    pub cache: KvReadView<'a, T>,
    pub position: Position<'a, T>,
}

/// Decode attention for the rows of one position-major query buffer.
///
/// `shared_tokens` counts leading tokens whose spans are the same buffers,
/// with the same logical starts and mapped lengths, in every row. It selects
/// which KV reads a backend may share. It never changes the arithmetic.
pub struct DecodeRows<'a, T> {
    pub query: Rows<'a, T>,
    pub output: RowsMut<'a, T>,
    pub rows: &'a [DecodeRow<'a, T>],
    pub shared_tokens: usize,
    pub shape: AttentionShape,
}

/// One row's KV append target.
pub struct KvAppendRow<'a, T> {
    pub target: KvWriteSpan<'a, T>,
    pub position: Position<'a, T>,
}

/// Appends one projected KV row per sequence.
///
/// Row `r` of `key` and `value` goes to `rows[r]`. Targets belong to distinct
/// sequences and never alias a span that any row reads in the same step.
pub struct KvAppendRows<'a, 'r, T> {
    pub key: Rows<'a, T>,
    pub value: Rows<'a, T>,
    pub rows: &'r mut [KvAppendRow<'a, T>],
    pub shape: AttentionShape,
}

/// Rows that produce logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogitRows {
    /// Every row produces logits (decode and evaluation).
    All,
    /// Only the last row produces logits (prefill).
    Last,
}

/// The shapes a row workspace admits before the first kernel of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowWorkspacePlan {
    pub rows: NonZeroUsize,
    pub logits: LogitRows,
    pub vocabulary: usize,
    pub hidden: usize,
    pub recurrent: RecurrentShape,
    pub attention: AttentionShape,
}

impl RowWorkspacePlan {
    /// Returns the number of logit rows the plan stores.
    pub const fn logit_rows(self) -> usize {
        match self.logits {
            LogitRows::All => self.rows.get(),
            LogitRows::Last => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GatedDeltaShape;

    fn slab() -> RecurrentSlabLayout {
        let delta = GatedDeltaShape::new(2, 4, 3, 5).unwrap();
        RecurrentSlabLayout::new(RecurrentShape::new(delta, 4).unwrap(), 3).unwrap()
    }

    #[test]
    fn slab_offsets_follow_the_frozen_layout() {
        let slab = slab();
        let matrix = 4 * 3 * 5;
        let window = (2 * 2 * 3 + 4 * 5) * 4;
        assert_eq!(slab.matrix_offset(0).unwrap(), 0);
        assert_eq!(slab.matrix_offset(2).unwrap(), 2 * matrix);
        assert_eq!(slab.window_offset(0).unwrap(), 3 * matrix);
        assert_eq!(slab.window_offset(2).unwrap(), 3 * matrix + 2 * window);
        assert_eq!(slab.elements(), 3 * (matrix + window));
        assert!(slab.matrix_offset(3).is_err());
        assert!(slab.window_offset(3).is_err());
    }

    #[test]
    fn row_views_reject_empty_and_overflowing_shapes() {
        let buffer = ();
        assert!(matches!(
            Rows::new(&buffer, 0, 4),
            Err(BackendError::Zero { .. })
        ));
        assert!(matches!(
            Rows::new(&buffer, 4, 0),
            Err(BackendError::Zero { .. })
        ));
        assert!(Rows::new(&buffer, usize::MAX, 2).is_err());
        let rows = Rows::new(&buffer, 3, 4).unwrap();
        assert_eq!(rows.elements(), 12);
    }

    #[test]
    fn logit_rows_follow_the_mode() {
        let delta = GatedDeltaShape::new(2, 4, 3, 5).unwrap();
        let plan = RowWorkspacePlan {
            rows: NonZeroUsize::new(5).unwrap(),
            logits: LogitRows::Last,
            vocabulary: 7,
            hidden: 8,
            recurrent: RecurrentShape::new(delta, 4).unwrap(),
            attention: AttentionShape::new(2, 1, 4, 16).unwrap(),
        };
        assert_eq!(plan.logit_rows(), 1);
        let plan = RowWorkspacePlan {
            logits: LogitRows::All,
            ..plan
        };
        assert_eq!(plan.logit_rows(), 5);
    }
}
