//! Checked launches for row attention, KV append, and flash prefill.
use super::upload_ring::{RingUpload, UploadRing, ALIGNMENT};
use super::*;
use ffi::{AttentionRowsArgs, AttentionRowsSpan, AttentionRowsWork};
use leone::BackendError;

const TILE: usize = 32;
const MIN_SPLIT_TILES: usize = 8;
const CHUNK_TOKENS: usize = TILE * MIN_SPLIT_TILES;
const TARGET_SPLITS: usize = 32;
const MAX_BLOCK_CHUNKS: usize = 16;
const PARTIAL_PLANES: usize = 3;
// A row may have a shared prefix and a private suffix. After blocks cap at
// MAX_BLOCK_CHUNKS, each range needs one split per MAX_BLOCK_CHUNKS chunks.
// SPLIT_PADDING covers power-of-two alignment fragments on both ranges.
const SPLIT_PADDING: usize = 80;
pub(crate) const MAX_ROWS: usize = 8;
pub(crate) const MAX_FLASH_SPANS: usize = 64;

impl sealed::Sealed for AttentionRowsSpan {}
impl DeviceCopy for AttentionRowsSpan {}
impl sealed::Sealed for AttentionRowsWork {}
impl DeviceCopy for AttentionRowsWork {}
impl sealed::Sealed for *const u32 {}
impl DeviceCopy for *const u32 {}

fn mismatch(name: &'static str, expected: usize, actual: usize) -> BackendError {
    BackendError::SizeMismatch {
        name,
        expected,
        actual,
    }
}

fn narrow(value: usize) -> std::result::Result<u32, BackendError> {
    u32::try_from(value).map_err(|_| BackendError::SizeOverflow {
        field: "attention row index",
    })
}

#[derive(Debug)]
pub(crate) struct AttentionRowsPlan {
    capacity_rows: usize,
    max_context: usize,
    span_capacity: usize,
    split_capacity: usize,
    spans: Vec<AttentionRowsSpan>,
    work: Vec<AttentionRowsWork>,
    private_work: Vec<AttentionRowsWork>,
    views: Vec<u32>,
    lengths: [u32; MAX_ROWS],
    split_count: Vec<u32>,
    split_chunks: Vec<u32>,
    view_tokens: Vec<u32>,
    shared_tokens: u32,
}

#[derive(Clone, Copy)]
struct WorkRange {
    first_chunk: usize,
    chunk_count: usize,
    first_row: usize,
    row_count: usize,
    split: u32,
    shared: bool,
}

impl AttentionRowsPlan {
    fn new(capacity: Capacity) -> Result<Self> {
        let sizes = capacity.sizes()?;
        Ok(Self {
            capacity_rows: capacity.rows,
            max_context: capacity.max_context,
            span_capacity: sizes.span_capacity,
            split_capacity: sizes.splits,
            spans: Vec::with_capacity(sizes.spans),
            work: Vec::with_capacity(sizes.work),
            private_work: Vec::with_capacity(sizes.work),
            views: Vec::with_capacity(sizes.spans),
            lengths: [0; MAX_ROWS],
            split_count: Vec::with_capacity(capacity.rows),
            split_chunks: vec![0; sizes.split_chunks],
            view_tokens: Vec::with_capacity(capacity.rows),
            shared_tokens: 0,
        })
    }

    fn reset(&mut self, rows: usize) -> std::result::Result<(), BackendError> {
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err(mismatch("decode rows limit", MAX_ROWS, rows));
        }
        if rows > self.capacity_rows {
            return Err(mismatch("decode row capacity", self.capacity_rows, rows));
        }
        self.spans.clear();
        self.work.clear();
        self.private_work.clear();
        self.lengths.fill(0);
        self.views.clear();
        self.split_count.clear();
        self.split_count.resize(rows, 0);
        self.split_chunks.fill(0);
        self.view_tokens.clear();
        self.view_tokens.resize(rows, 0);
        self.shared_tokens = 0;
        Ok(())
    }

    pub(crate) fn push_span(
        &mut self,
        row: usize,
        span: KvSpanDescriptor,
    ) -> std::result::Result<(), BackendError> {
        let span = AttentionRowsSpan {
            key: span.key.cast(),
            value: span.value.cast(),
            logical_start: narrow(span.logical_start)?,
            mapped_tokens: narrow(span.mapped_tokens)?,
            capacity_tokens: narrow(span.capacity_tokens)?,
        };
        self.validate_span(row, span)?;
        let index = self.lengths[row] as usize;
        let id = self.span_id(row, index, span);
        debug_assert_eq!(self.views.len(), self.view_offset(row) + index);
        self.views.push(id);
        self.lengths[row] += 1;
        self.view_tokens[row] = span.logical_start.checked_add(span.mapped_tokens).ok_or(
            BackendError::SizeOverflow {
                field: "attention row mapped tokens",
            },
        )?;
        Ok(())
    }

    fn span_id(&mut self, row: usize, index: usize, span: AttentionRowsSpan) -> u32 {
        match self.view(0).get(index) {
            Some(&id) if row != 0 && self.spans[id as usize] == span => id,
            _ => {
                self.spans.push(span);
                (self.spans.len() - 1) as u32
            }
        }
    }

    fn validate_span(
        &self,
        row: usize,
        span: AttentionRowsSpan,
    ) -> std::result::Result<(), BackendError> {
        if row >= self.split_count.len() {
            return Err(BackendError::RowOutOfBounds {
                row,
                rows: self.split_count.len(),
            });
        }
        if self.lengths[row] as usize == self.span_capacity {
            return Err(mismatch(
                "decode row span capacity",
                self.span_capacity,
                self.lengths[row] as usize + 1,
            ));
        }
        self.validate_span_tokens(row, span)
    }

    fn validate_span_tokens(
        &self,
        row: usize,
        span: AttentionRowsSpan,
    ) -> std::result::Result<(), BackendError> {
        if span.logical_start != self.view_tokens[row] {
            return Err(mismatch(
                "decode row span start",
                self.view_tokens[row] as usize,
                span.logical_start as usize,
            ));
        }
        if span.mapped_tokens == 0 || span.mapped_tokens > span.capacity_tokens {
            return Err(mismatch(
                "decode row mapped tokens",
                span.capacity_tokens as usize,
                span.mapped_tokens as usize,
            ));
        }
        let end = span.logical_start.checked_add(span.mapped_tokens).ok_or(
            BackendError::SizeOverflow {
                field: "attention row mapped tokens",
            },
        )?;
        if end as usize > self.max_context {
            return Err(mismatch(
                "decode row mapped tokens",
                self.max_context,
                end as usize,
            ));
        }
        Ok(())
    }

    fn shared_count(&self, row: usize, shared: u32) -> std::result::Result<usize, BackendError> {
        if self.lengths[row] == 0 {
            return Err(BackendError::Zero {
                field: "KV read spans",
            });
        }
        let mut end = 0;
        let mut count = 0;
        while end < shared && count < self.lengths[row] as usize {
            let span = self.spans[self.view(row)[count] as usize];
            end = span.logical_start + span.mapped_tokens;
            count += 1;
        }
        if end != shared {
            return Err(mismatch(
                "decode row shared tokens boundary",
                shared as usize,
                end as usize,
            ));
        }
        Ok(count)
    }

    pub(crate) fn finish(
        &mut self,
        shared: usize,
        kv_heads: usize,
    ) -> std::result::Result<(), BackendError> {
        let shared = narrow(shared)?;
        self.validate_shared_prefix(shared)?;
        self.shared_tokens = shared;
        for row in 0..self.split_count.len() {
            self.append_splits(row, shared, kv_heads);
        }
        self.work.append(&mut self.private_work);
        Ok(())
    }

    fn validate_shared_prefix(&self, shared: u32) -> std::result::Result<(), BackendError> {
        let leading = self.shared_count(0, shared)?;
        for row in 0..self.split_count.len() {
            self.validate_shared_row(row, shared, leading)?;
        }
        Ok(())
    }

    fn validate_shared_row(
        &self,
        row: usize,
        shared: u32,
        leading: usize,
    ) -> std::result::Result<(), BackendError> {
        let count = self.shared_count(row, shared)?;
        if count != leading {
            return Err(mismatch("decode row shared span count", leading, count));
        }
        for index in 0..count {
            let expected = self.view(0)[index];
            let actual = self.view(row)[index];
            if expected != actual {
                return Err(mismatch(
                    "decode row shared span indices",
                    expected as usize,
                    actual as usize,
                ));
            }
        }
        Ok(())
    }

    fn view(&self, row: usize) -> &[u32] {
        let start = self.view_offset(row);
        &self.views[start..start + self.lengths[row] as usize]
    }

    fn view_offset(&self, row: usize) -> usize {
        self.lengths[..row]
            .iter()
            .map(|&length| length as usize)
            .sum()
    }

    fn append_splits(&mut self, row: usize, shared_tokens: u32, kv_heads: usize) {
        // Every split is an aligned power-of-two run of chunks, so it is one node of the fixed
        // logical 256-token chunk tree. The shared boundary chunk is a leaf. Combine merges nodes
        // in tree order, so the output bits do not depend on shared_tokens.
        let mapped_chunks = (self.view_tokens[row] as usize).div_ceil(CHUNK_TOKENS);
        let shared = shared_tokens as usize;
        let shared_full_chunks = shared / CHUNK_TOKENS;
        let shared_partial = !shared.is_multiple_of(CHUNK_TOKENS);

        if row == 0 {
            let block = block_chunks(shared_full_chunks);
            self.append_shared_range(0, shared_full_chunks, block, kv_heads);
            if shared_partial {
                self.append_shared_block(shared_full_chunks, 1, kv_heads);
            }
        }

        let private_start = shared.div_ceil(CHUNK_TOKENS);
        if private_start < mapped_chunks {
            let private_chunks = mapped_chunks - private_start;
            let block = block_chunks(private_chunks);
            self.append_private_range(row, private_start, mapped_chunks, block, kv_heads);
        }
    }

    fn append_shared_range(&mut self, start: usize, end: usize, block: usize, kv_heads: usize) {
        for (first, count) in aligned_blocks(start, end, block) {
            self.append_shared_block(first, count, kv_heads);
        }
    }

    fn append_private_range(
        &mut self,
        row: usize,
        start: usize,
        end: usize,
        block: usize,
        kv_heads: usize,
    ) {
        for (first, count) in aligned_blocks(start, end, block) {
            self.append_private_block(row, first, count, kv_heads);
        }
    }

    fn append_shared_block(&mut self, first_chunk: usize, chunk_count: usize, kv_heads: usize) {
        let split = self.split_count[0] as usize;
        for row in 0..self.split_count.len() {
            debug_assert_eq!(self.split_count[row] as usize, split);
            self.set_split_chunk(row, split, chunk_count);
            self.split_count[row] += 1;
        }
        self.append_work(
            WorkRange {
                first_chunk,
                chunk_count,
                first_row: 0,
                row_count: self.split_count.len(),
                split: split as u32,
                shared: true,
            },
            kv_heads,
        );
    }

    fn append_private_block(
        &mut self,
        row: usize,
        first_chunk: usize,
        chunk_count: usize,
        kv_heads: usize,
    ) {
        let split = self.split_count[row] as usize;
        self.set_split_chunk(row, split, chunk_count);
        self.split_count[row] += 1;
        self.append_work(
            WorkRange {
                first_chunk,
                chunk_count,
                first_row: row,
                row_count: 1,
                split: split as u32,
                shared: false,
            },
            kv_heads,
        );
    }

    fn append_work(&mut self, range: WorkRange, kv_heads: usize) {
        let item = |kv_head| AttentionRowsWork {
            first_tile: (range.first_chunk * MIN_SPLIT_TILES) as u32,
            tile_count: (range.chunk_count * MIN_SPLIT_TILES) as u32,
            first_row: range.first_row as u32,
            row_count: range.row_count as u32,
            kv_head: kv_head as u32,
            split: range.split,
        };
        let destination = if range.shared {
            &mut self.work
        } else {
            &mut self.private_work
        };
        destination.extend((0..kv_heads).map(item));
    }

    fn set_split_chunk(&mut self, row: usize, split: usize, chunk_count: usize) {
        debug_assert!(split < self.split_capacity);
        self.split_chunks[row * self.split_capacity + split] = chunk_count as u32;
    }
}

fn block_chunks(chunks: usize) -> usize {
    if chunks == 0 {
        return 1;
    }
    let target = chunks.div_ceil(TARGET_SPLITS).min(MAX_BLOCK_CHUNKS);
    target.next_power_of_two()
}

fn aligned_block(start: usize, remaining: usize, maximum: usize) -> usize {
    let mut block = maximum;
    while block > 1 && (block > remaining || !start.is_multiple_of(block)) {
        block /= 2;
    }
    block
}

fn aligned_blocks(start: usize, end: usize, block: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut first = start;
    std::iter::from_fn(move || {
        if first >= end {
            return None;
        }
        let count = aligned_block(first, end - first, block);
        let item = (first, count);
        first += count;
        Some(item)
    })
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Capacity {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub max_context: usize,
}

struct Sizes {
    span_capacity: usize,
    spans: usize,
    splits: usize,
    split_chunks: usize,
    work: usize,
    partials: usize,
    output: usize,
}

impl Capacity {
    pub(crate) fn for_shape(rows: usize, shape: leone::AttentionShape) -> Self {
        Self {
            rows,
            heads: shape.n_head(),
            head_dim: shape.head_dim(),
            max_context: shape.max_context(),
        }
    }

    pub(crate) fn grow(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            heads: self.heads.max(other.heads),
            head_dim: self.head_dim.max(other.head_dim),
            max_context: self.max_context.max(other.max_context),
        }
    }

    pub(crate) fn contains(self, other: Self) -> bool {
        self.rows >= other.rows
            && self.heads >= other.heads
            && self.head_dim >= other.head_dim
            && self.max_context >= other.max_context
    }

    fn sizes(self) -> Result<Sizes> {
        let span_capacity = self.span_capacity()?;
        let splits = self.split_capacity()?;
        let (spans, split_chunks, partials, work, output) =
            self.table_sizes(span_capacity, splits)?;
        validate_indices(&[
            self.rows,
            self.heads,
            self.head_dim,
            self.max_context,
            span_capacity,
            spans,
            splits,
            split_chunks,
            work,
        ])?;
        Ok(Sizes {
            span_capacity,
            spans,
            splits,
            split_chunks,
            work,
            partials,
            output,
        })
    }

    fn table_sizes(
        self,
        span_capacity: usize,
        splits: usize,
    ) -> Result<(usize, usize, usize, usize, usize)> {
        let spans = product(self.rows, span_capacity)?;
        let split_chunks = product(self.rows, splits)?;
        let partials = product(product(self.rows, self.heads)?, splits)?;
        let partials = product(partials, PARTIAL_PLANES)?;
        let work = product(product(self.rows, self.heads / 4)?, splits)?;
        let output = product(partials, self.head_dim)?;
        Ok((spans, split_chunks, partials, work, output))
    }

    fn span_capacity(self) -> Result<usize> {
        self.max_context.checked_add(1).ok_or(Error::SizeOverflow {
            field: "attention row span capacity",
        })
    }

    fn split_capacity(self) -> Result<usize> {
        self.max_context
            .div_ceil(CHUNK_TOKENS * MAX_BLOCK_CHUNKS)
            .checked_add(SPLIT_PADDING)
            .ok_or(Error::SizeOverflow {
                field: "attention row split capacity",
            })
            .map(|splits| splits.max(1))
    }

    pub(crate) fn bytes(self) -> Result<usize> {
        let sizes = self.sizes()?;
        let tables = sum_strides(&attention_table_strides(&sizes, self.rows)?)?;
        let partials = product(sizes.partials, 8)?;
        let output = product(sizes.output, 4)?;
        tables
            .checked_add(partials)
            .and_then(|sum| sum.checked_add(output))
            .ok_or(Error::SizeOverflow {
                field: "attention row workspace bytes",
            })
    }
}

fn table_stride(count: usize, element: usize) -> Result<usize> {
    product(count, element)?
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or(Error::SizeOverflow {
            field: "attention row table stride",
        })
}

fn attention_table_strides(sizes: &Sizes, rows: usize) -> Result<[usize; 9]> {
    Ok([
        table_stride(sizes.spans, size_of::<AttentionRowsSpan>())?,
        table_stride(sizes.spans, size_of::<u32>())?,
        table_stride(sizes.work, size_of::<AttentionRowsWork>())?,
        table_stride(rows, size_of::<u32>())?,
        table_stride(rows, size_of::<u32>())?,
        table_stride(rows, size_of::<u32>())?,
        table_stride(sizes.split_chunks, size_of::<u32>())?,
        table_stride(rows, size_of::<u32>())?,
        table_stride(rows, size_of::<*const u32>())?,
    ])
}

fn sum_strides(strides: &[usize]) -> Result<usize> {
    strides.iter().try_fold(0usize, |total, stride| {
        total.checked_add(*stride).ok_or(Error::SizeOverflow {
            field: "attention row table stride",
        })
    })
}

fn place_table<T: DeviceCopy>(
    storage: &DeviceBuffer<u8>,
    cursor: &mut usize,
    len: usize,
    stride: usize,
) -> Result<DeviceBuffer<T>> {
    let typed = product(len, size_of::<T>())?;
    let aligned = typed
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or(Error::SizeOverflow {
            field: "attention row table stride",
        })?;
    if aligned != stride {
        return Err(Error::SizeMismatch {
            name: "attention row table stride",
            expected: stride,
            actual: aligned,
        });
    }
    let view = storage.view_bytes(*cursor, len)?;
    *cursor = cursor.checked_add(stride).ok_or(Error::SizeOverflow {
        field: "attention row table stride",
    })?;
    Ok(view)
}

/// Places `capacity_len` elements at `cursor` and advances by the host stride.
///
/// A zero host length keeps the current view and does not advance. The ring
/// also skips a zero-length source, so the next nonempty table stays aligned
/// with the next staged byte.
fn relocate_table<T: DeviceCopy>(
    storage: &DeviceBuffer<u8>,
    cursor: &mut usize,
    host_len: usize,
    capacity_len: usize,
) -> Result<Option<DeviceBuffer<T>>> {
    if host_len == 0 {
        return Ok(None);
    }
    let bytes = product(host_len, size_of::<T>())?;
    let stride = bytes
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or(Error::SizeOverflow {
            field: "attention row table stride",
        })?;
    let view = storage.view_bytes(*cursor, capacity_len.max(host_len))?;
    *cursor = cursor.checked_add(stride).ok_or(Error::SizeOverflow {
        field: "attention row table stride",
    })?;
    Ok(Some(view))
}

fn install_table<T: DeviceCopy>(slot: &mut DeviceBuffer<T>, view: Option<DeviceBuffer<T>>) {
    if let Some(view) = view {
        *slot = view;
    }
}

/// Rewrites pointers that address `[old, old + old_len)`.
///
/// Packing moves the positions table. Pointers into that table must follow it.
/// Pointers into other buffers stay unchanged.
fn retarget_internal_pointers(
    pointers: &mut [*const u32],
    old: *const u32,
    old_len: usize,
    new: *const u32,
) {
    let old_addr = old as usize;
    let end = old_addr.saturating_add(old_len.saturating_mul(size_of::<u32>()));
    for pointer in pointers {
        let addr = *pointer as usize;
        if addr >= old_addr && addr < end {
            *pointer = new.wrapping_byte_add(addr - old_addr);
        }
    }
}

fn validate_indices(values: &[usize]) -> Result<()> {
    for &value in values {
        u32::try_from(value).map_err(|_| Error::SizeOverflow {
            field: "attention row CUDA index",
        })?;
    }
    Ok(())
}

fn product(a: usize, b: usize) -> Result<usize> {
    checked_product(a, b, "attention row workspace")
}

/// Nine row tables in one device allocation, in upload order.
///
/// The allocation is the sum of the capacity strides. Each upload packs the
/// host prefixes at the ring's 16-byte stride so those prefixes coalesce.
/// Every view keeps its capacity length. `check_buffer` can then admit a
/// later step that uploads more rows. A view's unused tail may overlap the
/// next packed table. Kernels read only the uploaded prefix, or, for
/// positions, the retargeted pointers.
#[derive(Debug)]
struct DeviceTables {
    storage: DeviceBuffer<u8>,
    spans: DeviceBuffer<AttentionRowsSpan>,
    views: DeviceBuffer<u32>,
    work: DeviceBuffer<AttentionRowsWork>,
    counts: DeviceBuffer<u32>,
    tokens: DeviceBuffer<u32>,
    span_counts: DeviceBuffer<u32>,
    split_chunks: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    pointers: DeviceBuffer<*const u32>,
}

struct PlacedTables {
    spans: DeviceBuffer<AttentionRowsSpan>,
    views: DeviceBuffer<u32>,
    work: DeviceBuffer<AttentionRowsWork>,
    counts: DeviceBuffer<u32>,
    tokens: DeviceBuffer<u32>,
    span_counts: DeviceBuffer<u32>,
    split_chunks: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
    pointers: DeviceBuffer<*const u32>,
}

fn place_capacity_tables(
    storage: &DeviceBuffer<u8>,
    capacity: Capacity,
    sizes: &Sizes,
    strides: &[usize; 9],
) -> Result<(PlacedTables, usize)> {
    let mut cursor = 0;
    let placed = PlacedTables {
        spans: place_table(storage, &mut cursor, sizes.spans, strides[0])?,
        views: place_table(storage, &mut cursor, sizes.spans, strides[1])?,
        work: place_table(storage, &mut cursor, sizes.work, strides[2])?,
        counts: place_table(storage, &mut cursor, capacity.rows, strides[3])?,
        tokens: place_table(storage, &mut cursor, capacity.rows, strides[4])?,
        span_counts: place_table(storage, &mut cursor, capacity.rows, strides[5])?,
        split_chunks: place_table(storage, &mut cursor, sizes.split_chunks, strides[6])?,
        positions: place_table(storage, &mut cursor, capacity.rows, strides[7])?,
        pointers: place_table(storage, &mut cursor, capacity.rows, strides[8])?,
    };
    Ok((placed, cursor))
}

fn reject_uncovered_arena(storage: &DeviceBuffer<u8>, cursor: usize) -> Result<()> {
    if cursor != storage.len() {
        return Err(Error::SizeMismatch {
            name: "attention row table arena",
            expected: storage.len(),
            actual: cursor,
        });
    }
    Ok(())
}

impl DeviceTables {
    fn new(context: &Context, capacity: Capacity, sizes: &Sizes) -> Result<Self> {
        let strides = attention_table_strides(sizes, capacity.rows)?;
        let storage = context.alloc_class(sum_strides(&strides)?, MemoryClass::BackendScratch)?;
        let (placed, cursor) = place_capacity_tables(&storage, capacity, sizes, &strides)?;
        reject_uncovered_arena(&storage, cursor)?;
        Ok(Self {
            spans: placed.spans,
            views: placed.views,
            work: placed.work,
            counts: placed.counts,
            tokens: placed.tokens,
            span_counts: placed.span_counts,
            split_chunks: placed.split_chunks,
            positions: placed.positions,
            pointers: placed.pointers,
            storage,
        })
    }
}

#[derive(Debug)]
struct Partials {
    maximum: DeviceBuffer<f32>,
    sum: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
}

impl Partials {
    fn new(context: &Context, sizes: &Sizes) -> Result<Self> {
        Ok(Self {
            maximum: context.alloc_class(sizes.partials, MemoryClass::BackendScratch)?,
            sum: context.alloc_class(sizes.partials, MemoryClass::BackendScratch)?,
            output: context.alloc_class(sizes.output, MemoryClass::BackendScratch)?,
        })
    }

    fn check(&self, device: i32, sizes: &Sizes) -> Result<()> {
        check_buffer(&self.maximum, device, sizes.partials)?;
        check_buffer(&self.sum, device, sizes.partials)?;
        check_buffer(&self.output, device, sizes.output)
    }
}

#[derive(Debug)]
pub(crate) struct AttentionRowsWorkspace {
    pub(crate) plan: AttentionRowsPlan,
    capacity: Capacity,
    tables: DeviceTables,
    partials: Partials,
    host_positions: Vec<u32>,
    host_pointers: Vec<*const u32>,
}

impl AttentionRowsWorkspace {
    pub(crate) fn new(context: &Context, capacity: Capacity) -> Result<Self> {
        let sizes = capacity.sizes()?;
        Ok(Self {
            plan: AttentionRowsPlan::new(capacity)?,
            capacity,
            tables: DeviceTables::new(context, capacity, &sizes)?,
            partials: Partials::new(context, &sizes)?,
            host_positions: Vec::with_capacity(capacity.rows),
            host_pointers: Vec::with_capacity(capacity.rows),
        })
    }

    pub(crate) fn reset(&mut self, rows: usize) -> std::result::Result<(), BackendError> {
        self.host_positions.clear();
        self.host_pointers.clear();
        self.plan.reset(rows)
    }

    pub(crate) fn upload_capacity_bytes(&self) -> Result<usize> {
        let sizes = self.capacity.sizes()?;
        sum_strides(&attention_table_strides(&sizes, self.capacity.rows)?)
    }

    pub(crate) fn position(&mut self, position: Position<'_, DeviceBuffer<u32>>) -> Result<()> {
        let row = self.host_positions.len();
        let (value, pointer) = match position {
            Position::Host(value) => {
                let value = u32::try_from(value).map_err(|_| Error::SizeOverflow {
                    field: "attention row position",
                })?;
                (value, self.tables.positions.const_ptr().wrapping_add(row))
            }
            Position::Device(buffer) => {
                check_buffer(buffer, self.tables.positions.device(), 1)?;
                (0, buffer.const_ptr())
            }
        };
        self.host_positions.push(value);
        self.host_pointers.push(pointer);
        Ok(())
    }

    fn host_lengths(&self) -> [usize; 9] {
        let rows = self.plan.split_count.len();
        [
            self.plan.spans.len(),
            self.plan.views.len(),
            self.plan.work.len(),
            rows,
            self.plan.view_tokens.len(),
            rows,
            self.plan.split_chunks.len(),
            self.host_positions.len(),
            self.host_pointers.len(),
        ]
    }

    fn pack_tables(&mut self) -> Result<()> {
        let old = self.tables.positions.const_ptr();
        let old_len = self.tables.positions.len();
        let lengths = self.host_lengths();
        let mut cursor = 0;
        let spans = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[0],
            self.tables.spans.len(),
        )?;
        let views = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[1],
            self.tables.views.len(),
        )?;
        let work = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[2],
            self.tables.work.len(),
        )?;
        let counts = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[3],
            self.tables.counts.len(),
        )?;
        let tokens = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[4],
            self.tables.tokens.len(),
        )?;
        let span_counts = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[5],
            self.tables.span_counts.len(),
        )?;
        let split_chunks = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[6],
            self.tables.split_chunks.len(),
        )?;
        let positions = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[7],
            self.tables.positions.len(),
        )?;
        let pointers = relocate_table(
            &self.tables.storage,
            &mut cursor,
            lengths[8],
            self.tables.pointers.len(),
        )?;
        install_table(&mut self.tables.spans, spans);
        install_table(&mut self.tables.views, views);
        install_table(&mut self.tables.work, work);
        install_table(&mut self.tables.counts, counts);
        install_table(&mut self.tables.tokens, tokens);
        install_table(&mut self.tables.span_counts, span_counts);
        install_table(&mut self.tables.split_chunks, split_chunks);
        install_table(&mut self.tables.positions, positions);
        install_table(&mut self.tables.pointers, pointers);
        retarget_internal_pointers(
            &mut self.host_pointers,
            old,
            old_len,
            self.tables.positions.const_ptr(),
        );
        Ok(())
    }

    fn enqueue_tables(&mut self, stream: &Stream, ring: &mut UploadRing) -> Result<()> {
        let tables = &mut self.tables;
        ring.upload(
            stream,
            &[
                RingUpload::new(&mut tables.spans, &self.plan.spans)?,
                RingUpload::new(&mut tables.views, &self.plan.views)?,
                RingUpload::new(&mut tables.work, &self.plan.work)?,
                RingUpload::new(&mut tables.counts, &self.plan.split_count)?,
                RingUpload::new(&mut tables.tokens, &self.plan.view_tokens)?,
                RingUpload::new(
                    &mut tables.span_counts,
                    &self.plan.lengths[..self.plan.split_count.len()],
                )?,
                RingUpload::new(&mut tables.split_chunks, &self.plan.split_chunks)?,
                RingUpload::new(&mut tables.positions, &self.host_positions)?,
                RingUpload::new(&mut tables.pointers, &self.host_pointers)?,
            ],
        )
    }

    fn upload(&mut self, stream: &Stream, ring: &mut UploadRing) -> Result<()> {
        self.pack_tables()?;
        self.enqueue_tables(stream, ring)
    }

    pub(crate) fn launch(
        &mut self,
        stream: &Stream,
        ring: &mut UploadRing,
        query: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        shape: leone::AttentionShape,
        span_error: &mut DeviceBuffer<u32>,
    ) -> Result<()> {
        check_shape(shape)?;
        let rows = self.plan.split_count.len();
        let capacity = Capacity::for_shape(rows, shape);
        self.check_launch(stream, query, output, span_error, capacity)?;
        self.upload(stream, ring)?;
        let args = AttentionRowsArgs {
            query: query.const_ptr(),
            output: output.mut_ptr(),
            positions: self.tables.pointers.const_ptr(),
            view_tokens: self.tables.tokens.const_ptr(),
            views: self.tables.views.const_ptr(),
            span_counts: self.tables.span_counts.const_ptr(),
            span_error: span_error.mut_ptr(),
            spans: self.tables.spans.const_ptr(),
            work: self.tables.work.const_ptr(),
            work_count: self.plan.work.len() as u32,
            split_count: self.tables.counts.const_ptr(),
            split_chunks: self.tables.split_chunks.const_ptr(),
            partial_max: self.partials.maximum.mut_ptr(),
            partial_sum: self.partials.sum.mut_ptr(),
            partial_output: self.partials.output.mut_ptr(),
            rows: rows as u32,
            heads: shape.n_head() as u32,
            kv_heads: shape.n_head_kv() as u32,
            split_capacity: self.capacity.sizes()?.splits as u32,
            head_dim: shape.head_dim() as u32,
            shared_tokens: self.plan.shared_tokens,
        };
        // SAFETY: All tables and partial buffers cover the checked dimensions on this device.
        // Span buffers and positions were checked before upload. The stream orders copies before use.
        check(
            unsafe { ffi::ie_attention_rows_f16(&args, stream.raw()) },
            "launch attention rows",
        )
    }

    fn check_launch(
        &self,
        stream: &Stream,
        query: &DeviceBuffer<f32>,
        output: &DeviceBuffer<f32>,
        span_error: &DeviceBuffer<u32>,
        capacity: Capacity,
    ) -> Result<()> {
        self.check_capacity(capacity)?;
        let elements = product(product(capacity.rows, capacity.heads)?, capacity.head_dim)?;
        check_buffer(query, stream.device, elements)?;
        check_buffer(output, stream.device, elements)?;
        check_buffer(span_error, stream.device, SPAN_ERROR_WORDS)?;
        let sizes = self.capacity.sizes()?;
        self.check_tables(stream, sizes)?;
        activate_device(stream.device)
    }

    fn check_capacity(&self, capacity: Capacity) -> Result<()> {
        if !self.capacity.contains(capacity) {
            return Err(Error::SizeOverflow {
                field: "attention row capacity",
            });
        }
        exact_len(
            "attention row positions",
            capacity.rows,
            self.host_pointers.len(),
        )
    }

    fn check_tables(&self, stream: &Stream, sizes: Sizes) -> Result<()> {
        self.check_row_tables(stream)?;
        self.partials.check(stream.device, &sizes)?;
        self.check_split_capacity(sizes.splits)
    }

    fn check_row_tables(&self, stream: &Stream) -> Result<()> {
        check_buffer(&self.tables.spans, stream.device, self.plan.spans.len())?;
        check_buffer(&self.tables.views, stream.device, self.plan.views.len())?;
        check_buffer(&self.tables.work, stream.device, self.plan.work.len())?;
        check_buffer(
            &self.tables.counts,
            stream.device,
            self.plan.split_count.len(),
        )?;
        check_buffer(
            &self.tables.tokens,
            stream.device,
            self.plan.view_tokens.len(),
        )?;
        check_buffer(
            &self.tables.span_counts,
            stream.device,
            self.plan.split_count.len(),
        )?;
        check_buffer(
            &self.tables.split_chunks,
            stream.device,
            self.plan.split_chunks.len(),
        )?;
        check_buffer(
            &self.tables.positions,
            stream.device,
            self.host_positions.len(),
        )?;
        check_buffer(
            &self.tables.pointers,
            stream.device,
            self.host_pointers.len(),
        )?;
        Ok(())
    }

    fn check_split_capacity(&self, capacity: usize) -> Result<()> {
        self.plan.split_count.iter().try_for_each(|count| {
            if *count as usize > capacity {
                return Err(Error::SizeOverflow {
                    field: "attention row split capacity",
                });
            }
            Ok(())
        })
    }
}

fn check_shape(shape: leone::AttentionShape) -> Result<()> {
    exact_len("canonical GQA ratio", 4, shape.n_head() / shape.n_head_kv())?;
    if !matches!(shape.head_dim(), 128 | 256) {
        return Err(Error::SizeMismatch {
            name: "canonical head dimension (128 or 256)",
            expected: 256,
            actual: shape.head_dim(),
        });
    }
    Ok(())
}

pub(crate) fn check_buffer<T: DeviceCopy>(
    buffer: &DeviceBuffer<T>,
    device: i32,
    minimum: usize,
) -> Result<()> {
    same_device(buffer.device(), device)?;
    if buffer.len() < minimum {
        return Err(Error::SizeMismatch {
            name: "attention row buffer",
            expected: minimum,
            actual: buffer.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capacity(context: usize) -> Capacity {
        Capacity {
            rows: 8,
            heads: 16,
            head_dim: 256,
            max_context: context,
        }
    }

    fn descriptor(id: usize, start: usize, tokens: usize) -> KvSpanDescriptor {
        KvSpanDescriptor {
            key: ptr::without_provenance(id * 16),
            value: ptr::without_provenance(id * 16 + 8),
            logical_start: start,
            mapped_tokens: tokens,
            capacity_tokens: tokens + 7,
        }
    }

    fn plan(rows: usize, shared: usize) -> AttentionRowsPlan {
        let mut plan = AttentionRowsPlan::new(capacity(10_000)).unwrap();
        plan.reset(rows).unwrap();
        for row in 0..rows {
            plan.push_span(row, descriptor(1, 0, 521)).unwrap();
            plan.push_span(row, descriptor(2, 521, 29)).unwrap();
            plan.push_span(row, descriptor(3 + row, 550, 600 + row * 19))
                .unwrap();
        }
        plan.finish(shared, 4).unwrap();
        plan
    }

    #[test]
    fn constants_match_canonical_header() {
        let header = include_str!("../../cuda/attention_rows.cuh");
        for (name, value) in [
            ("Tile", TILE),
            ("MinSplitTiles", MIN_SPLIT_TILES),
            ("TargetSplits", TARGET_SPLITS),
            ("MaxBlockChunks", MAX_BLOCK_CHUNKS),
            ("MaxRows", MAX_ROWS),
        ] {
            assert!(header.contains(&format!("kAttentionRows{name} = {value};")));
        }
    }

    fn expected_splits(plan: &AttentionRowsPlan, row: usize) -> Vec<(u32, u32)> {
        let mut result = Vec::new();
        let mut first_chunk = 0usize;
        for split in 0..plan.split_count[row] as usize {
            let chunks = plan.split_chunks[row * plan.split_capacity + split] as usize;
            assert!(chunks.is_power_of_two());
            assert!(first_chunk.is_multiple_of(chunks));
            result.push((
                (first_chunk * MIN_SPLIT_TILES) as u32,
                (chunks * MIN_SPLIT_TILES) as u32,
            ));
            first_chunk += chunks;
        }
        result
    }

    #[test]
    fn split_blocks_are_aligned_power_of_two() {
        for tokens in [3, 63, 65, 514] {
            let mut plan = AttentionRowsPlan::new(capacity(tokens)).unwrap();
            plan.reset(1).unwrap();
            plan.push_span(0, descriptor(1, 0, tokens)).unwrap();
            plan.finish(0, 4).unwrap();
            let _ = expected_splits(&plan, 0);
        }
    }

    fn check_coverage(plan: &AttentionRowsPlan, row: usize) {
        let expected = expected_splits(plan, row);
        assert_eq!(plan.split_count[row] as usize, expected.len());
        let mut seen = vec![[0; 4]; expected.len()];
        for item in &plan.work {
            if !(item.first_row..item.first_row + item.row_count).contains(&(row as u32)) {
                continue;
            }
            assert_eq!(
                (item.first_tile, item.tile_count),
                expected[item.split as usize]
            );
            seen[item.split as usize][item.kv_head as usize] += 1;
        }
        assert!(seen.iter().all(|heads| *heads == [1; 4]));
    }

    #[test]
    fn coverage_and_split_ordinals_are_row_independent() {
        for rows in 1..=8 {
            for shared in [0, 521, 550] {
                let plan = plan(rows, shared);
                assert_eq!(plan.spans.len(), 2 + rows);
                for row in 0..rows {
                    check_coverage(&plan, row);
                }
                check_work_order(&plan, shared);
            }
        }
    }

    fn check_work_order(plan: &AttentionRowsPlan, shared: usize) {
        let mut private = false;
        let mut previous_row = 0;
        for item in &plan.work {
            let is_shared =
                plan.split_count.len() > 1 && item.row_count as usize == plan.split_count.len();
            if is_shared {
                assert_eq!(item.first_row, 0);
                assert_eq!(item.row_count as usize, plan.split_count.len());
                assert!((item.first_tile as usize * TILE) < shared || shared == 0);
                assert!(!private);
                continue;
            }
            private = true;
            assert_eq!(item.row_count, 1);
            assert!(item.first_row >= previous_row);
            previous_row = item.first_row;
        }
    }

    #[test]
    fn false_shared_claims_are_typed() {
        let mut plan = plan(2, 0);
        assert!(matches!(
            plan.finish(520, 4),
            Err(BackendError::SizeMismatch {
                name: "decode row shared tokens boundary",
                ..
            })
        ));
        assert!(matches!(
            plan.finish(10_000, 4),
            Err(BackendError::SizeMismatch { .. })
        ));
        plan.reset(2).unwrap();
        plan.push_span(0, descriptor(1, 0, 17)).unwrap();
        plan.push_span(1, descriptor(2, 0, 17)).unwrap();
        assert!(matches!(
            plan.finish(17, 4),
            Err(BackendError::SizeMismatch {
                name: "decode row shared span indices",
                ..
            })
        ));
    }

    #[test]
    fn descriptor_capacity_participates_in_sharing() {
        let mut plan = AttentionRowsPlan::new(capacity(100)).unwrap();
        plan.reset(2).unwrap();
        let a = descriptor(1, 0, 17);
        let mut b = a;
        b.capacity_tokens += 1;
        plan.push_span(0, a).unwrap();
        plan.push_span(1, b).unwrap();
        assert_eq!(plan.spans.len(), 2);
        assert!(plan.finish(17, 4).is_err());
    }

    #[test]
    fn partial_shared_chunk_is_one_global_split() {
        let mut plan = AttentionRowsPlan::new(capacity(100)).unwrap();
        plan.reset(2).unwrap();
        let shared = descriptor(1, 0, 32);
        plan.push_span(0, shared).unwrap();
        plan.push_span(1, shared).unwrap();
        plan.push_span(1, descriptor(2, 32, 32)).unwrap();
        plan.finish(32, 4).unwrap();
        assert_eq!(plan.work[0].row_count, 2);
        assert_eq!(plan.work[0].first_tile, 0);
        assert_eq!(plan.work[0].tile_count, 8);
        assert!(plan.work.iter().all(|item| item.row_count == 2));
        assert!(plan.work.iter().all(|item| item.first_tile == 0));
        assert_eq!(plan.work.len(), 4);
        assert_eq!(plan.split_chunks[0], 1);
        assert_eq!(plan.split_chunks[plan.split_capacity], 1);
    }

    #[test]
    fn views_and_row_limits_are_checked() {
        let mut plan = AttentionRowsPlan::new(capacity(100)).unwrap();
        assert!(plan.reset(0).is_err());
        assert!(plan.reset(9).is_err());
        plan.reset(1).unwrap();
        assert!(plan.finish(0, 4).is_err());
        assert!(plan.push_span(0, descriptor(1, 1, 1)).is_err());
        for start in 0..100 {
            plan.push_span(0, descriptor(start + 1, start, 1)).unwrap();
        }
        assert!(matches!(
            plan.push_span(0, descriptor(101, 100, 1)),
            Err(BackendError::SizeMismatch {
                name: "decode row mapped tokens",
                expected: 100,
                actual: 101
            })
        ));
    }

    fn random(state: &mut u64) -> usize {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*state >> 32) as usize
    }

    #[test]
    fn split_capacity_bounds_random_span_lists() {
        let mut seed = 0x5eeda771;
        for _ in 0..10_000 {
            let count = 1 + random(&mut seed) % 128;
            let mut tokens = 0;
            for _ in 0..count {
                let length = 1 + random(&mut seed) % 131_072;
                tokens += length;
            }
            let cap = capacity(tokens);
            let chunks = tokens.div_ceil(CHUNK_TOKENS).max(1);
            let block = block_chunks(chunks);
            let splits = aligned_blocks(0, chunks, block).count();
            assert!(splits <= cap.sizes().unwrap().splits);
        }
    }

    #[test]
    fn large_spans_use_global_ordinals() {
        let mut plan = AttentionRowsPlan::new(capacity(200_000)).unwrap();
        plan.reset(3).unwrap();
        for row in 0..3 {
            plan.push_span(row, descriptor(1, 0, 131_073)).unwrap();
            plan.push_span(row, descriptor(2 + row, 131_073, 9001))
                .unwrap();
        }
        plan.finish(131_073, 4).unwrap();
        for row in 0..3 {
            check_coverage(&plan, row);
        }
        check_work_order(&plan, 131_073);
    }

    #[test]
    fn launch_shape_requires_both_canonical_dimensions_and_gqa() {
        for dim in [128, 256] {
            assert!(check_shape(leone::AttentionShape::new(16, 4, dim, 1024).unwrap()).is_ok());
        }
        assert!(check_shape(leone::AttentionShape::new(8, 4, 128, 1024).unwrap()).is_err());
        assert!(check_shape(leone::AttentionShape::new(16, 4, 64, 1024).unwrap()).is_err());
    }

    #[test]
    fn workspace_bytes_include_every_device_table() {
        let cap = capacity(1000);
        let sizes = cap.sizes().unwrap();
        let logical_partials = cap.rows * cap.heads * sizes.splits;
        assert_eq!(sizes.partials, logical_partials * PARTIAL_PLANES);
        assert_eq!(sizes.output, sizes.partials * cap.head_dim);
        let aligned = |bytes: usize| bytes.next_multiple_of(16);
        assert_eq!(
            cap.bytes().unwrap(),
            aligned(sizes.spans * 32)
                + aligned(sizes.spans * 4)
                + aligned(sizes.work * 24)
                + aligned(8 * 4)
                + aligned(8 * 4)
                + aligned(8 * 4)
                + aligned(sizes.split_chunks * 4)
                + aligned(8 * 4)
                + aligned(8 * size_of::<*const u32>())
                + sizes.partials * 8
                + sizes.output * 4
        );
        assert!(capacity(usize::MAX).bytes().is_err());
    }
}

/// Launches flash prefill over a retained, validated F16 span table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_prefill(
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    mapped_tokens: usize,
) -> Result<()> {
    check_flash_shape(shape, start_position, tokens, mapped_tokens, spans.len())?;
    let elements = product(tokens, shape.query_elements())?;
    check_buffer(query, stream.device, elements)?;
    check_buffer(output, stream.device, elements)?;
    check_buffer(spans, stream.device, spans.len())?;
    activate_device(stream.device)?;
    let args = ffi::FlashPrefillArgs {
        query: query.const_ptr(),
        spans: spans.const_ptr(),
        output: output.mut_ptr(),
        tokens: tokens as u32,
        start_position: start_position as u32,
        mapped_tokens: mapped_tokens as u32,
        span_count: spans.len() as u32,
        heads: shape.n_head() as u32,
        kv_heads: shape.n_head_kv() as u32,
    };
    // SAFETY: Query, output, table, and indices are checked on this device. The backend
    // validates F16 span capacities and devices and retains their owners through execution.
    check(
        unsafe { ffi::ie_flash_prefill_f16(&args, stream.raw()) },
        "launch flash prefill",
    )
}

fn check_flash_shape(
    shape: AttentionShape,
    start: usize,
    tokens: usize,
    mapped: usize,
    spans: usize,
) -> Result<()> {
    exact_len("flash prefill head dimension", 256, shape.head_dim())?;
    exact_len(
        "flash prefill GQA remainder",
        0,
        shape.n_head() % shape.n_head_kv(),
    )?;
    if tokens == 0 {
        return Err(Error::Zero {
            field: "flash prefill tokens",
        });
    }
    if !(1..=MAX_FLASH_SPANS).contains(&spans) {
        return Err(Error::SizeMismatch {
            name: "flash prefill span count",
            expected: MAX_FLASH_SPANS,
            actual: spans,
        });
    }
    let end = start.checked_add(tokens).ok_or(Error::SizeOverflow {
        field: "flash prefill end",
    })?;
    if end > mapped.min(shape.max_context()) {
        return Err(Error::ContextLength {
            context_length: end,
            max_context: mapped.min(shape.max_context()),
        });
    }
    let blocks = product(tokens.div_ceil(64), shape.n_head())?;
    i32::try_from(blocks).map_err(|_| Error::SizeOverflow {
        field: "flash prefill CUDA blocks",
    })?;
    validate_indices(&[mapped, shape.n_head(), shape.n_head_kv()])
}

/// Visits bounded query subranges after checking their element offsets.
pub(super) fn for_prefill_subchunks(
    tile: usize,
    tokens: usize,
    query_width: usize,
    mut launch: impl FnMut(usize, usize, usize) -> Result<()>,
) -> Result<()> {
    if tile == 0 {
        return Err(Error::Zero {
            field: "prefill attention query tile",
        });
    }
    checked_product(tokens, query_width, "prefill attention query elements")?;
    for first in (0..tokens).step_by(tile) {
        launch(first, tile.min(tokens - first), first * query_width)?;
    }
    Ok(())
}

type PrefillSpanLaunch = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const KvSpanDescriptor,
    usize,
    *mut f32,
    *mut u16,
    *mut f32,
    *mut u16,
    *mut f32,
    *mut u16,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    *mut u8,
    usize,
    *mut c_void,
) -> i32;

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_prefill_spans(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
    storage: leone::BufferStorage,
) -> Result<()> {
    let (launch, operation): (PrefillSpanLaunch, _) = match storage {
        leone::BufferStorage::F16 => (
            ffi::ie_cublaslt_attention_prefill_spans_f16,
            "run span FP16 prefill attention",
        ),
        leone::BufferStorage::F32 => (
            ffi::ie_cublaslt_attention_prefill_spans_f32,
            "run span FP32 prefill attention",
        ),
        leone::BufferStorage::Q8Kv => (
            ffi::ie_cublaslt_attention_prefill_spans_q8,
            "run span q8 prefill attention",
        ),
        _ => unreachable!("span prefill storage is checked before launch"),
    };
    check_prefill_span_attention(
        handle,
        stream,
        query,
        spans,
        output,
        shape,
        start_position,
        tokens,
        scratch,
    )?;
    activate_device(stream.device)?;
    let tile = scratch.attention_query_tile();
    let launch_chunk = |first, count, offset| {
        // SAFETY: The checked full buffers contain every subrange. The retained table
        // covers the context, and each launch uses at most the allocated query tile.
        check_cublas(
            unsafe {
                launch(
                    handle.raw(),
                    query.const_ptr().add(offset),
                    spans.const_ptr(),
                    spans.len(),
                    output.mut_ptr().add(offset),
                    scratch.converted_query.mut_ptr(),
                    scratch.scores.mut_ptr(),
                    scratch.probabilities.mut_ptr(),
                    scratch.head_output.mut_ptr(),
                    scratch.converted_kv.mut_ptr(),
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    start_position + first,
                    count,
                    scratch.cublaslt_workspace.mut_ptr(),
                    scratch.cublaslt_workspace.len(),
                    stream.raw(),
                )
            },
            operation,
        )
    };
    for_prefill_subchunks(tile, tokens, shape.query_elements(), launch_chunk)
}

#[cfg(test)]
mod flash_tests {
    use super::*;

    #[test]
    fn subchunks_cover_the_tail_with_element_offsets() {
        let mut ranges = Vec::new();
        for_prefill_subchunks(128, 300, 4096, |first, count, offset| {
            ranges.push((first, count, offset));
            Ok(())
        })
        .unwrap();
        assert_eq!(
            ranges,
            [(0, 128, 0), (128, 128, 524_288), (256, 44, 1_048_576)]
        );
        for_prefill_subchunks(128, 0, 4096, |_, _, _| panic!("empty query launched")).unwrap();
    }

    #[test]
    fn invalid_subchunk_sizes_fail_before_launch() {
        assert!(matches!(
            for_prefill_subchunks(0, 300, 4096, |_, _, _| panic!("zero tile launched")),
            Err(Error::Zero {
                field: "prefill attention query tile"
            })
        ));
        assert!(matches!(
            for_prefill_subchunks(128, usize::MAX, 2, |_, _, _| panic!("overflow launched")),
            Err(Error::SizeOverflow {
                field: "prefill attention query elements"
            })
        ));
    }

    #[test]
    fn a_failed_subchunk_stops_later_launches() {
        let mut visited = Vec::new();
        let result = for_prefill_subchunks(128, 300, 4096, |first, _, _| {
            visited.push(first);
            if first == 128 {
                return Err(Error::Zero {
                    field: "injected launch failure",
                });
            }
            Ok(())
        });
        assert!(matches!(
            result,
            Err(Error::Zero {
                field: "injected launch failure"
            })
        ));
        assert_eq!(visited, [0, 128]);
    }

    fn plan(chunk: usize, context: usize) -> leone::PrefillPlan {
        leone::PrefillPlan::new(chunk, context, 16, 4, 256, 4096, 4096, 4096).unwrap()
    }

    #[test]
    fn score_budget_bounds_long_context_tiles() {
        for (chunk, context, expected) in [
            (2048, 2048, 1024),
            (2048, 131_072, 128),
            (300, 1_000, 300),
            (17, 131_072, 17),
            (1024, 16_777_216, 1),
        ] {
            let plan = plan(chunk, context);
            let tile = prefill_attention_query_tile(&plan);
            assert_eq!(tile, expected);
            let dimensions = prefill_dimensions(&plan).unwrap();
            assert_eq!(dimensions.attention_elements, 16 * tile * context);
            assert!(dimensions.attention_elements * 6 <= PREFILL_ATTENTION_SCORE_BUDGET);
            assert_eq!(dimensions.query_elements, 16 * tile * 256);
        }
    }

    #[test]
    fn score_budget_rejects_a_single_row_larger_than_budget() {
        let plan = plan(1, 16_777_217);
        assert!(matches!(
            prefill_dimensions(&plan),
            Err(Error::SizeMismatch {
                name: "prefill attention score budget elements",
                ..
            })
        ));
    }

    #[test]
    fn flash_shape_checks_ranges_and_span_limit() {
        let shape = AttentionShape::new(8, 2, 256, 1000).unwrap();
        assert!(check_flash_shape(shape, 700, 300, 1000, 64).is_ok());
        assert!(matches!(
            check_flash_shape(shape, 700, 300, 999, 2),
            Err(Error::ContextLength { .. })
        ));
        assert!(check_flash_shape(shape, 700, 300, 1000, 65).is_err());
        assert!(check_flash_shape(shape, 0, 0, 1000, 1).is_err());
        assert!(check_flash_shape(shape, usize::MAX, 1, 1000, 1).is_err());
        let shape = AttentionShape::new(16, 16, 256, 1).unwrap();
        assert!(check_flash_shape(shape, 0, 1, 1, 1).is_ok());
        let shape = AttentionShape::new(16, 4, 128, 1).unwrap();
        assert!(check_flash_shape(shape, 0, 1, 1, 1).is_err());
    }
}

/// Append tables packed in upload order inside one device allocation.
///
/// Targets, positions, and pointers start on the ring's 16-byte stride.
/// Padding between them is not a kernel input.
#[derive(Debug)]
pub(crate) struct AppendRowsWorkspace {
    storage: DeviceBuffer<u8>,
    targets: DeviceBuffer<KvSpanDescriptor>,
    positions: DeviceBuffer<u32>,
    pointers: DeviceBuffer<*const u32>,
    host_targets: Vec<KvSpanDescriptor>,
    host_positions: Vec<u32>,
    host_pointers: Vec<*const u32>,
    owners: Vec<KvSpanOwners>,
}

pub(crate) struct AppendRowsInput<'a> {
    pub key: &'a DeviceBuffer<f32>,
    pub value: &'a DeviceBuffer<f32>,
    pub shape: leone::AttentionShape,
    pub status: Option<&'a DeviceBuffer<u32>>,
    pub span_error: &'a mut DeviceBuffer<u32>,
}

fn append_table_strides() -> Result<[usize; 3]> {
    Ok([
        table_stride(MAX_ROWS, size_of::<KvSpanDescriptor>())?,
        table_stride(MAX_ROWS, size_of::<u32>())?,
        table_stride(MAX_ROWS, size_of::<*const u32>())?,
    ])
}

impl AppendRowsWorkspace {
    pub(crate) fn new(context: &Context) -> Result<Self> {
        let strides = append_table_strides()?;
        let storage = context.alloc_class(sum_strides(&strides)?, MemoryClass::BackendScratch)?;
        let mut cursor = 0;
        let workspace = Self {
            targets: place_table(&storage, &mut cursor, MAX_ROWS, strides[0])?,
            positions: place_table(&storage, &mut cursor, MAX_ROWS, strides[1])?,
            pointers: place_table(&storage, &mut cursor, MAX_ROWS, strides[2])?,
            storage,
            host_targets: Vec::with_capacity(MAX_ROWS),
            host_positions: Vec::with_capacity(MAX_ROWS),
            host_pointers: Vec::with_capacity(MAX_ROWS),
            owners: Vec::with_capacity(MAX_ROWS),
        };
        if cursor != workspace.storage.len() {
            return Err(Error::SizeMismatch {
                name: "KV append table arena",
                expected: workspace.storage.len(),
                actual: cursor,
            });
        }
        Ok(workspace)
    }

    pub(crate) fn reset(&mut self) {
        self.host_targets.clear();
        self.host_positions.clear();
        self.host_pointers.clear();
        self.owners.clear();
    }

    pub(crate) fn push(
        &mut self,
        target: KvSpanDescriptor,
        owners: KvSpanOwners,
        position: Position<'_, DeviceBuffer<u32>>,
    ) -> Result<()> {
        let row = self.host_targets.len();
        check_append_rows(row + 1)?;
        let (value, pointer) = match position {
            Position::Host(value) => {
                let value = u32::try_from(value).map_err(|_| Error::SizeOverflow {
                    field: "KV append row position",
                })?;
                (value, self.positions.const_ptr().wrapping_add(row))
            }
            Position::Device(buffer) => {
                check_buffer(buffer, self.positions.device(), 1)?;
                (0, buffer.const_ptr())
            }
        };
        self.host_targets.push(target);
        self.host_positions.push(value);
        self.host_pointers.push(pointer);
        self.owners.push(owners);
        Ok(())
    }

    fn pack_tables(&mut self) -> Result<()> {
        let old = self.positions.const_ptr();
        let old_len = self.positions.len();
        let mut cursor = 0;
        let targets = relocate_table(
            &self.storage,
            &mut cursor,
            self.host_targets.len(),
            self.targets.len(),
        )?;
        let positions = relocate_table(
            &self.storage,
            &mut cursor,
            self.host_positions.len(),
            self.positions.len(),
        )?;
        let pointers = relocate_table(
            &self.storage,
            &mut cursor,
            self.host_pointers.len(),
            self.pointers.len(),
        )?;
        install_table(&mut self.targets, targets);
        install_table(&mut self.positions, positions);
        install_table(&mut self.pointers, pointers);
        retarget_internal_pointers(
            &mut self.host_pointers,
            old,
            old_len,
            self.positions.const_ptr(),
        );
        Ok(())
    }

    pub(crate) fn launch(
        &mut self,
        stream: &Stream,
        ring: &mut UploadRing,
        input: AppendRowsInput<'_>,
    ) -> Result<()> {
        self.check_launch(stream, &input)?;
        self.pack_tables()?;
        ring.upload(
            stream,
            &[
                RingUpload::new(&mut self.targets, &self.host_targets)?,
                RingUpload::new(&mut self.positions, &self.host_positions)?,
                RingUpload::new(&mut self.pointers, &self.host_pointers)?,
            ],
        )?;
        let args = ffi::AttentionRowsAppendArgs {
            key: input.key.const_ptr(),
            value: input.value.const_ptr(),
            targets: self.targets.const_ptr(),
            positions: self.pointers.const_ptr(),
            status: input.status.map_or(ptr::null(), DeviceBuffer::const_ptr),
            span_error: input.span_error.mut_ptr(),
            rows: self.host_targets.len(),
            kv_heads: input.shape.n_head_kv(),
            head_dim: input.shape.head_dim(),
        };
        // SAFETY: Tables, inputs, status, and error buffers cover the checked sizes on this device.
        // The backend checks target sizes and devices and supplies their owners through `push`.
        // Position buffers are checked in `push`; the stream orders all table uploads before use.
        check(
            unsafe { ffi::ie_attention_rows_append_f16(&args, stream.raw()) },
            "append KV rows",
        )
    }

    fn check_launch(&self, stream: &Stream, input: &AppendRowsInput<'_>) -> Result<()> {
        let rows = self.host_targets.len();
        check_append_rows(rows)?;
        self.check_tables(stream.device, rows)?;
        check_append_inputs(stream.device, rows, input)?;
        activate_device(stream.device)
    }

    fn check_tables(&self, device: i32, rows: usize) -> Result<()> {
        exact_len("KV append positions", rows, self.host_positions.len())?;
        exact_len(
            "KV append position pointers",
            rows,
            self.host_pointers.len(),
        )?;
        exact_len("KV append owners", rows, self.owners.len())?;
        check_buffer(&self.targets, device, rows)?;
        check_buffer(&self.positions, device, rows)?;
        check_buffer(&self.pointers, device, rows)
    }
}

fn check_append_inputs(device: i32, rows: usize, input: &AppendRowsInput<'_>) -> Result<()> {
    let elements = product(
        rows,
        product(input.shape.n_head_kv(), input.shape.head_dim())?,
    )?;
    validate_element_grid(elements, "KV append row grid")?;
    check_buffer(input.key, device, elements)?;
    check_buffer(input.value, device, elements)?;
    check_buffer(input.span_error, device, SPAN_ERROR_WORDS)?;
    if let Some(status) = input.status {
        check_buffer(status, device, 1)?;
    }
    Ok(())
}

fn check_append_rows(rows: usize) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows) {
        return Err(Error::SizeMismatch {
            name: "KV append rows limit",
            expected: MAX_ROWS,
            actual: rows,
        });
    }
    Ok(())
}

#[cfg(test)]
mod append_tests {
    use super::*;

    #[test]
    fn append_row_count_is_bounded() {
        for rows in 1..=8 {
            check_append_rows(rows).unwrap();
        }
        for rows in [0, 9, usize::MAX] {
            assert!(matches!(
                check_append_rows(rows),
                Err(Error::SizeMismatch { .. })
            ));
        }
    }

    #[test]
    #[ignore = "requires an SM89 CUDA GPU"]
    fn append_nonzero_status_preserves_all_cache_bits() {
        let context = Context::new(0).unwrap();
        let stream = Stream::new(&context).unwrap();
        let mut ring = UploadRing::new(&context);
        let shape = leone::AttentionShape::new(6, 2, 7, 16).unwrap();
        let mut workspace = AppendRowsWorkspace::new(&context).unwrap();
        let source = context.copy_to_device(&[1.5_f32; 112]).unwrap();
        let mut error = context.copy_to_device(&[0_u32; SPAN_ERROR_WORDS]).unwrap();
        let status = context.copy_to_device(&[1_u32]).unwrap();
        let before: Vec<_> = (0..112).map(|index| (index * 577) as u16).collect();
        let targets: Vec<_> = (0..8)
            .map(|_| {
                (
                    context.copy_to_device(&before).unwrap(),
                    context.copy_to_device(&before).unwrap(),
                )
            })
            .collect();
        for (key, value) in &targets {
            workspace
                .push(
                    kv_span_descriptor(key, value, 4, 8, 8),
                    kv_span_owners(key, value),
                    Position::Host(5),
                )
                .unwrap();
        }
        workspace
            .launch(
                &stream,
                &mut ring,
                AppendRowsInput {
                    key: &source,
                    value: &source,
                    shape,
                    status: Some(&status),
                    span_error: &mut error,
                },
            )
            .unwrap();
        stream.synchronize().unwrap();
        for (key, value) in &targets {
            let mut actual = vec![0; before.len()];
            key.copy_to(&mut actual).unwrap();
            assert_eq!(actual, before);
            value.copy_to(&mut actual).unwrap();
            assert_eq!(actual, before);
        }
        let mut actual_error = [0; SPAN_ERROR_WORDS];
        error.copy_to(&mut actual_error).unwrap();
        assert_eq!(actual_error, [0; SPAN_ERROR_WORDS]);
    }
}
