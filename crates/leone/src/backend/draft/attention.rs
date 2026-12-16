use super::{product, sum, BackendError, BufferLayout};
use crate::backend::{divisible, nonzero};
use std::num::NonZeroUsize;

/// Selects full or sliding visibility with an explicit causal flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockAttentionMask {
    Full { causal: bool },
    Sliding { causal: bool, window: NonZeroUsize },
}

impl BlockAttentionMask {
    pub fn visible(self, query: usize, key: usize) -> bool {
        match self {
            Self::Full { causal } => !causal || key <= query,
            Self::Sliding { causal, window } => {
                (!causal || key <= query) && query.abs_diff(key) < window.get()
            }
        }
    }

    pub const fn feature_start(self, query_start: usize) -> usize {
        match self {
            Self::Full { .. } => 0,
            Self::Sliding { window, .. } => query_start.saturating_sub(window.get() - 1),
        }
    }
}

/// Checks one FP32 draft attention block with grouped query heads.
///
/// Query and output use `[rows][query_heads][head_dim]`. Noise KV use
/// `[rows][kv_heads][head_dim]` at the same absolute positions as the queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockAttentionShape {
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    query_start: usize,
    rows: usize,
    mask: BlockAttentionMask,
    query_layout: BufferLayout,
    noise_layout: BufferLayout,
}

impl BlockAttentionShape {
    pub fn new(
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        query_start: usize,
        rows: usize,
        mask: BlockAttentionMask,
    ) -> Result<Self, BackendError> {
        let query_layout = token_layout(rows, query_heads, head_dim)?;
        let noise_layout = token_layout(rows, kv_heads, head_dim)?;
        divisible("draft attention query heads", query_heads, kv_heads)?;
        sum(query_start, rows)?;
        Ok(Self {
            query_heads,
            kv_heads,
            head_dim,
            query_start,
            rows,
            mask,
            query_layout,
            noise_layout,
        })
    }

    pub const fn query_heads(self) -> usize {
        self.query_heads
    }
    pub const fn kv_heads(self) -> usize {
        self.kv_heads
    }
    pub const fn head_dim(self) -> usize {
        self.head_dim
    }
    pub const fn query_start(self) -> usize {
        self.query_start
    }
    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn mask(self) -> BlockAttentionMask {
        self.mask
    }
    pub const fn query_layout(self) -> BufferLayout {
        self.query_layout
    }
    pub const fn noise_layout(self) -> BufferLayout {
        self.noise_layout
    }
    pub const fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
}

fn token_layout(rows: usize, heads: usize, head_dim: usize) -> Result<BufferLayout, BackendError> {
    nonzero("draft attention rows", rows)?;
    nonzero("draft attention heads", heads)?;
    nonzero("draft attention head dimension", head_dim)?;
    BufferLayout::f32(product(product(rows, heads)?, head_dim)?)
}

/// Maps one contiguous absolute KV range to bounded physical token rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftKvRange {
    start: usize,
    rows: usize,
    offset: usize,
    capacity: usize,
    end: usize,
}

impl DraftKvRange {
    pub fn new(
        start: usize,
        rows: usize,
        offset: usize,
        capacity: usize,
    ) -> Result<Self, BackendError> {
        nonzero("draft feature KV rows", rows)?;
        nonzero("draft feature KV capacity", capacity)?;
        if sum(offset, rows)? > capacity {
            return Err(BackendError::operation(
                "draft feature KV range",
                "physical rows exceed the buffer capacity",
            ));
        }
        let end = sum(start, rows)?;
        Ok(Self {
            start,
            rows,
            offset,
            capacity,
            end,
        })
    }

    pub const fn start(self) -> usize {
        self.start
    }
    pub const fn rows(self) -> usize {
        self.rows
    }
    pub const fn offset(self) -> usize {
        self.offset
    }
    pub const fn capacity(self) -> usize {
        self.capacity
    }
    pub const fn end(self) -> usize {
        self.end
    }

    pub fn layout(self, shape: BlockAttentionShape) -> Result<BufferLayout, BackendError> {
        BufferLayout::f32(product(self.capacity, shape.kv_width())?)
    }
}

/// Borrows immutable token-major feature KV over one checked row range.
#[derive(Debug)]
pub struct DraftKvSpan<'a, T> {
    keys: &'a T,
    values: &'a T,
    range: DraftKvRange,
}

impl<T> Copy for DraftKvSpan<'_, T> {}
impl<T> Clone for DraftKvSpan<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> DraftKvSpan<'a, T> {
    pub const fn new(keys: &'a T, values: &'a T, range: DraftKvRange) -> Self {
        Self {
            keys,
            values,
            range,
        }
    }
    pub const fn keys(self) -> &'a T {
        self.keys
    }
    pub const fn values(self) -> &'a T {
        self.values
    }
    pub const fn range(self) -> DraftKvRange {
        self.range
    }
}

/// Borrows at most two physical spans of committed feature KV.
///
/// Spans cover consecutive absolute positions and end at the query start.
/// Sliding views may include extra history that the mask excludes.
#[derive(Debug)]
pub enum FeatureKvView<'a, T> {
    Empty,
    Contiguous(DraftKvSpan<'a, T>),
    Wrapped {
        first: DraftKvSpan<'a, T>,
        second: DraftKvSpan<'a, T>,
    },
}

impl<T> Copy for FeatureKvView<'_, T> {}
impl<T> Clone for FeatureKvView<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> FeatureKvView<'a, T> {
    pub const fn spans(self) -> [Option<DraftKvSpan<'a, T>>; 2] {
        match self {
            Self::Empty => [None, None],
            Self::Contiguous(span) => [Some(span), None],
            Self::Wrapped { first, second } => [Some(first), Some(second)],
        }
    }

    pub fn validate(self, shape: BlockAttentionShape) -> Result<(), BackendError> {
        let (start, end) = match self {
            Self::Empty => (shape.query_start(), shape.query_start()),
            Self::Contiguous(span) => (span.range.start(), span.range.end()),
            Self::Wrapped { first, second } => {
                if first.range.end() != second.range.start() {
                    return Err(BackendError::operation(
                        "draft feature KV view",
                        "feature spans are not consecutive",
                    ));
                }
                (first.range.start(), second.range.end())
            }
        };
        if end != shape.query_start() || start > shape.mask().feature_start(shape.query_start()) {
            return Err(BackendError::operation(
                "draft feature KV view",
                "feature spans do not cover the required history",
            ));
        }
        Ok(())
    }
}

/// Borrows query, committed feature KV, and temporary anchor/mask KV.
pub struct BlockAttentionInputs<'a, T> {
    pub query: &'a T,
    pub features: FeatureKvView<'a, T>,
    pub noise_keys: &'a T,
    pub noise_values: &'a T,
}
