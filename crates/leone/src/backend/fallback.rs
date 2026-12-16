//! Reference bodies for the row-batched backend methods.
//!
//! Each function builds one row-batched method from existing single-row
//! methods, one row at a time, so row r's bits equal a single-row call. A
//! backend that has not implemented a row method still runs correctly through
//! these bodies. They may allocate scratch per call and may synchronize.

use super::{
    at_least_len, exact_len, Backend, BackendError, BufferLayout, BufferStorage, DecodeRow,
    DecodeRows, F32RowCopy, GatedDeltaStep, HeadDirection, HeadLayout, HeadNormRopeShape,
    KvAppendRows, KvReadSpan, MropePosition, Position, RecurrentGateInputs, RecurrentRowInputs,
    RecurrentRows, RecurrentSlabLayout, RowPositions, Rows, RowsMut, VectorShape,
};

pub use crate::digest::LOGIT_DIGEST_DEFINITION;

/// Reads one u32 range from a backend that has no direct range operation.
///
/// The fallback takes one host snapshot, validates the typed range, and leaves
/// the destination unchanged when validation fails.
pub fn read_u32_at<B: Backend + ?Sized>(
    backend: &mut B,
    buffer: &B::Buffer,
    offset: usize,
    host: &mut [u32],
) -> Result<(), BackendError> {
    let end = offset
        .checked_add(host.len())
        .ok_or(BackendError::SizeOverflow {
            field: "u32 read range",
        })?;
    let snapshot = backend.download_buffer(buffer)?;
    if snapshot.layout().storage() != BufferStorage::U32 {
        return Err(BackendError::operation(
            "read u32 at",
            "storage must be U32",
        ));
    }
    at_least_len("u32 read range", end, snapshot.layout().elements())?;
    for (value, bytes) in host
        .iter_mut()
        .zip(snapshot.bytes().chunks_exact(4).skip(offset))
    {
        *value = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    Ok(())
}

/// Computes the `sha256-tree-4k-1` digest of one logit row.
///
/// The digest is [`crate::digest::logit_digest_sha256_tree`] over the row's
/// FP32 bit patterns. `docs/branch-numerics.md` states the definition. Row
/// identity is not hashed.
pub fn logit_digest(logits: &[f32]) -> [u8; 32] {
    crate::digest::logit_digest_sha256_tree(logits)
}

pub(crate) fn logit_digest_words(logits: &[f32], output: &mut [u32]) {
    let digest = crate::digest::logit_digest_sha256_tree(logits);
    for (word, bytes) in output.iter_mut().zip(digest.chunks_exact(4)) {
        *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
}

/// Runs [`Backend::recurrent_rows`] in two passes so no slab changes before validation.
///
/// Pass 1 copies each sequence's convolution window into scratch, then runs
/// convolution, unpacking, and gates for every row of every sequence, and
/// synchronizes. The first error returns with every slab unchanged; the
/// window copy also bounds the layer's matrix, which precedes it. Pass 2
/// runs the single-token convolution and gated delta update for each
/// sequence and row in token order and writes the updated matrix and window
/// back to the slab.
pub fn recurrent_rows<B: Backend + ?Sized>(
    backend: &mut B,
    inputs: RecurrentRowInputs<'_, B::Buffer>,
    sequences: &mut [RecurrentRows<'_, B::Buffer>],
    mut output: RowsMut<'_, B::Buffer>,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    validate_recurrent(backend, &inputs, sequences, &mut output, slab, layout)?;
    let mut scratch = RecurrentScratch::new(backend, slab, layout)?;
    for sequence in sequences.iter() {
        scratch.validate_sequence(backend, &inputs, sequence)?;
    }
    backend.synchronize()?;
    for sequence in sequences {
        scratch.publish_sequence(backend, &inputs, sequence, &mut output)?;
    }
    Ok(())
}

/// Runs [`Backend::head_norm_rope`] once per row at that row's position.
pub fn head_norm_rope_rows<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    weights: &B::Buffer,
    mut output: RowsMut<'_, B::Buffer>,
    shape: HeadNormRopeShape,
    positions: RowPositions<'_, B::Buffer>,
) -> Result<(), BackendError> {
    let width = shape.heads() * shape.head_dim();
    validate_pair(backend, input, &mut output, width)?;
    exact_len("row positions", input.rows(), positions.rows())?;
    let positions = host_positions(backend, positions)?;
    let (mut scratch, mut normalized) = row_scratch(backend, width)?;
    for (row, position) in positions.into_iter().enumerate() {
        copy_row(backend, input, row, &mut scratch)?;
        backend.head_norm_rope(
            &scratch,
            weights,
            &mut normalized,
            shape,
            MropePosition::Text(Position::Host(position)),
        )?;
        backend.write_f32_row(&normalized, output.buffer(), row, width)?;
    }
    Ok(())
}

/// Runs [`Backend::rms_norm`] once per row.
pub fn rms_norm_rows_q8<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    weight: &B::Buffer,
    mut output: RowsMut<'_, B::Buffer>,
    epsilon: f32,
) -> Result<(), BackendError> {
    let width = input.width();
    validate_pair(backend, input, &mut output, width)?;
    let shape = VectorShape::new(1, width)?;
    let (mut scratch, mut normalized) = row_scratch(backend, width)?;
    for row in 0..input.rows() {
        copy_row(backend, input, row, &mut scratch)?;
        backend.rms_norm(&scratch, weight, &mut normalized, shape, epsilon)?;
        backend.write_f32_row(&normalized, output.buffer(), row, width)?;
    }
    Ok(())
}

/// Checks the shared-span claim, then runs [`Backend::attention_decode_spans`] per row.
pub fn attention_decode_rows<B: Backend + ?Sized>(
    backend: &mut B,
    batch: DecodeRows<'_, B::Buffer>,
) -> Result<(), BackendError> {
    let DecodeRows {
        query,
        mut output,
        rows,
        shared_tokens,
        shape,
    } = batch;
    let width = shape.n_head() * shape.head_dim();
    validate_pair(backend, query, &mut output, width)?;
    exact_len("decode rows", query.rows(), rows.len())?;
    validate_shared_prefix(rows, shared_tokens)?;
    let (mut scratch, mut attended) = row_scratch(backend, width)?;
    for (r, row) in rows.iter().enumerate() {
        copy_row(backend, query, r, &mut scratch)?;
        backend.attention_decode_spans(&scratch, row.cache, &mut attended, shape, row.position)?;
        backend.write_f32_row(&attended, output.buffer(), r, width)?;
    }
    Ok(())
}

/// Runs [`Backend::kv_append_span`] once per row.
pub fn kv_append_rows<B: Backend + ?Sized>(
    backend: &mut B,
    batch: KvAppendRows<'_, '_, B::Buffer>,
) -> Result<(), BackendError> {
    let KvAppendRows {
        key,
        value,
        rows,
        shape,
    } = batch;
    let width = shape.n_head_kv() * shape.head_dim();
    validate_rows(backend, key, rows.len(), width)?;
    validate_rows(backend, value, rows.len(), width)?;
    let (mut key_scratch, mut value_scratch) = row_scratch(backend, width)?;
    for (r, row) in rows.iter_mut().enumerate() {
        copy_row(backend, key, r, &mut key_scratch)?;
        copy_row(backend, value, r, &mut value_scratch)?;
        backend.kv_append_span(
            &key_scratch,
            &value_scratch,
            row.target.reborrow(),
            shape,
            row.position,
        )?;
    }
    Ok(())
}

/// Runs [`Backend::argmax`] once per row.
pub fn argmax_rows<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    output: &mut B::Buffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    let end = output_end(input.rows(), output_offset)?;
    validate_rows(backend, input, input.rows(), input.width())?;
    let previous = read_u32_buffer(backend, output, end)?;
    let values = argmax_values(backend, input)?;
    write_u32_offset(backend, output, previous, &values, output_offset)
}

fn argmax_values<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
) -> Result<Vec<u32>, BackendError> {
    let mut values = vec![0; input.rows()];
    let mut scratch = allocate_f32(backend, input.width())?;
    let mut maximum = backend.allocate(BufferLayout::u32(1)?)?;
    for (row, value) in values.iter_mut().enumerate() {
        copy_row(backend, input, row, &mut scratch)?;
        *value = row_argmax(backend, &scratch, &mut maximum)?;
    }
    Ok(values)
}

/// Samples each row with the host distribution and exact cumulative selection.
///
/// This implementation never returns [`super::SampleStatus::Host`].
pub fn sample_rows<B: Backend + ?Sized>(
    backend: &mut B,
    logits: Rows<'_, B::Buffer>,
    rows: &[super::SampleRow<'_>],
    output: &mut B::Buffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    validate_sample_rows(logits, rows, output_offset)?;
    validate_rows(backend, logits, rows.len(), logits.width())?;
    let end = sample_output_end(rows.len(), output_offset)?;
    let previous = read_u32_buffer(backend, output, end)?;
    let words = sample_host_rows(backend, logits, rows)?;
    write_u32_offset(backend, output, previous, &words, output_offset)
}

fn sample_host_rows<B: Backend + ?Sized>(
    backend: &mut B,
    logits: Rows<'_, B::Buffer>,
    rows: &[super::SampleRow<'_>],
) -> Result<Vec<u32>, BackendError> {
    let mut words = Vec::with_capacity(rows.len() * 2);
    let mut scratch = allocate_f32(backend, logits.width())?;
    let mut values = vec![0.0; logits.width()];
    for (index, row) in rows.iter().enumerate() {
        copy_row(backend, logits, index, &mut scratch)?;
        backend.read_f32(&scratch, &mut values)?;
        words.extend(sample_host_row(&values, row)?);
    }
    Ok(words)
}

/// Checks all sampling policies before a backend launches or writes output.
pub fn validate_sample_rows<T>(
    logits: Rows<'_, T>,
    rows: &[super::SampleRow<'_>],
    output_offset: usize,
) -> Result<(), BackendError> {
    exact_len("sample row count", logits.rows(), rows.len())?;
    sample_output_end(rows.len(), output_offset)?;
    if logits.width() > u32::MAX as usize {
        return Err(BackendError::operation(
            "sample rows",
            "vocabulary exceeds u32 token ids",
        ));
    }
    for row in rows {
        if !crate::sampler::device_eligible(row.sampler) {
            return Err(BackendError::operation(
                "sample rows",
                "sampler is not device eligible",
            ));
        }
        row.sampler
            .validate()
            .map_err(|error| BackendError::operation("sample rows", error))?;
    }
    Ok(())
}

fn sample_output_end(rows: usize, output_offset: usize) -> Result<usize, BackendError> {
    let words = rows.checked_mul(2).ok_or(BackendError::SizeOverflow {
        field: "sample output words",
    })?;
    output_offset
        .checked_add(words)
        .ok_or(BackendError::SizeOverflow {
            field: "sample output words",
        })
}

fn sample_host_row(logits: &[f32], row: &super::SampleRow<'_>) -> Result<[u32; 2], BackendError> {
    let result = crate::distribution(logits, row.sampler)
        .and_then(|distribution| crate::sampler::select_with(&distribution, row.uniform));
    match result {
        Ok(token) => Ok([token, super::SampleStatus::Sampled as u32]),
        Err(crate::SamplerError::AllNaN) => Ok([0, super::SampleStatus::NoFiniteLogit as u32]),
        Err(error) => Err(BackendError::operation("sample rows", error)),
    }
}

/// Reads each logit row to the host and writes its [`logit_digest`].
pub fn logit_digest_rows<B: Backend + ?Sized>(
    backend: &mut B,
    logits: Rows<'_, B::Buffer>,
    output: &mut B::Buffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    let count = logits
        .rows()
        .checked_mul(8)
        .ok_or(BackendError::SizeOverflow {
            field: "logit digest words",
        })?;
    let end = output_end(count, output_offset)?;
    validate_rows(backend, logits, logits.rows(), logits.width())?;
    let previous = read_u32_buffer(backend, output, end)?;
    let words = digest_values(backend, logits, count)?;
    write_u32_offset(backend, output, previous, &words, output_offset)
}

fn digest_values<B: Backend + ?Sized>(
    backend: &mut B,
    logits: Rows<'_, B::Buffer>,
    count: usize,
) -> Result<Vec<u32>, BackendError> {
    let mut words = vec![0; count];
    let mut scratch = allocate_f32(backend, logits.width())?;
    let mut values = vec![0.0; logits.width()];
    for (row, digest) in words.chunks_exact_mut(8).enumerate() {
        copy_row(backend, logits, row, &mut scratch)?;
        backend.read_f32(&scratch, &mut values)?;
        logit_digest_words(&values, digest);
    }
    Ok(words)
}

fn allocate_f32<B: Backend + ?Sized>(
    backend: &mut B,
    elements: usize,
) -> Result<B::Buffer, BackendError> {
    backend.allocate(BufferLayout::f32(elements)?)
}

fn copy_row<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    row: usize,
    scratch: &mut B::Buffer,
) -> Result<(), BackendError> {
    backend.copy_f32_row(input.buffer(), row, input.width(), scratch)
}

fn validate_f32<B: Backend + ?Sized>(
    backend: &B,
    buffer: &B::Buffer,
    elements: usize,
) -> Result<(), BackendError> {
    let layout = backend.buffer_layout(buffer);
    if layout.storage() != BufferStorage::F32 {
        return Err(BackendError::operation(
            "validate row buffer",
            "storage must be FP32",
        ));
    }
    at_least_len("row buffer", elements, layout.elements())
}

fn validate_rows<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    rows: usize,
    width: usize,
) -> Result<(), BackendError> {
    exact_len("row count", rows, input.rows())?;
    exact_len("row width", width, input.width())?;
    validate_f32(backend, input.buffer(), input.elements())
}

fn validate_pair<B: Backend + ?Sized>(
    backend: &mut B,
    input: Rows<'_, B::Buffer>,
    output: &mut RowsMut<'_, B::Buffer>,
    width: usize,
) -> Result<(), BackendError> {
    validate_rows(backend, input, output.rows(), width)?;
    exact_len("output row width", width, output.width())?;
    let elements = output.elements();
    validate_f32(backend, output.buffer(), elements)
}

fn read_u32_buffer<B: Backend + ?Sized>(
    backend: &mut B,
    buffer: &B::Buffer,
    minimum: usize,
) -> Result<Vec<u32>, BackendError> {
    let layout = backend.buffer_layout(buffer);
    at_least_len("row u32 buffer", minimum, layout.elements())?;
    let mut values = vec![0; layout.elements()];
    backend.read_u32(buffer, &mut values)?;
    Ok(values)
}

fn output_end(words: usize, output_offset: usize) -> Result<usize, BackendError> {
    output_offset
        .checked_add(words)
        .ok_or(BackendError::SizeOverflow {
            field: "row u32 output",
        })
}

fn write_u32_offset<B: Backend + ?Sized>(
    backend: &mut B,
    output: &mut B::Buffer,
    mut previous: Vec<u32>,
    words: &[u32],
    output_offset: usize,
) -> Result<(), BackendError> {
    let end = output_end(words.len(), output_offset)?;
    at_least_len("row u32 output", end, previous.len())?;
    previous[output_offset..end].copy_from_slice(words);
    backend.write_u32(output, &previous)
}

fn host_positions<B: Backend + ?Sized>(
    backend: &mut B,
    positions: RowPositions<'_, B::Buffer>,
) -> Result<Vec<usize>, BackendError> {
    match positions {
        RowPositions::Host(values) => Ok(values.to_vec()),
        RowPositions::Device { positions, rows } => {
            let values = read_u32_buffer(backend, positions, rows.get())?;
            Ok(values[..rows.get()]
                .iter()
                .map(|&value| value as usize)
                .collect())
        }
    }
}

fn same_span<T>(a: &KvReadSpan<'_, T>, b: &KvReadSpan<'_, T>) -> bool {
    std::ptr::eq(a.key(), b.key())
        && std::ptr::eq(a.value(), b.value())
        && a.logical_start() == b.logical_start()
        && a.token_count() == b.token_count()
        && a.capacity_token_count() == b.capacity_token_count()
}

fn validate_shared_prefix<T>(rows: &[DecodeRow<'_, T>], tokens: usize) -> Result<(), BackendError> {
    if tokens == 0 {
        return Ok(());
    }
    let error = || {
        BackendError::operation(
            "decode row shared prefix",
            "shared spans do not cover the claimed tokens",
        )
    };
    let first = rows.first().ok_or_else(error)?;
    let count = first
        .cache
        .spans()
        .iter()
        .take_while(|span| span.logical_start() < tokens)
        .count();
    let prefix = &first.cache.spans()[..count];
    if prefix.last().is_none_or(|span| span.mapped_end() < tokens) {
        return Err(error());
    }
    for row in rows {
        validate_shared_row(row, prefix, tokens)?;
    }
    Ok(())
}

fn validate_recurrent<B: Backend + ?Sized>(
    backend: &mut B,
    inputs: &RecurrentRowInputs<'_, B::Buffer>,
    sequences: &[RecurrentRows<'_, B::Buffer>],
    output: &mut RowsMut<'_, B::Buffer>,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    if slab.shape().delta() != layout.delta() {
        return Err(BackendError::operation(
            "recurrent rows",
            "slab and head dimensions differ",
        ));
    }
    let total = inputs.qkv.rows();
    validate_rows(backend, inputs.qkv, total, layout.packed_qkv_elements())?;
    validate_rows(backend, inputs.alpha, total, layout.delta().value_heads())?;
    validate_rows(backend, inputs.beta, total, layout.delta().value_heads())?;
    exact_len("recurrent output rows", total, output.rows())?;
    exact_len(
        "recurrent output width",
        layout.delta().value_elements(),
        output.width(),
    )?;
    let elements = output.elements();
    validate_f32(backend, output.buffer(), elements)?;
    validate_sequences(sequences, total, slab)
}

fn validate_sequences<T>(
    sequences: &[RecurrentRows<'_, T>],
    total: usize,
    slab: RecurrentSlabLayout,
) -> Result<(), BackendError> {
    if sequences.is_empty() {
        return Err(BackendError::Zero {
            field: "recurrent sequences",
        });
    }
    let mut next = 0;
    for sequence in sequences {
        exact_len("recurrent first row", next, sequence.first_row)?;
        next = next
            .checked_add(sequence.rows.get())
            .filter(|&end| end <= total)
            .ok_or_else(|| {
                BackendError::operation("recurrent rows", "sequence range exceeds active rows")
            })?;
        slab.matrix_offset(sequence.layer)?;
    }
    exact_len("recurrent covered rows", total, next)
}

fn copy_range<B: Backend + ?Sized>(
    backend: &mut B,
    source: &B::Buffer,
    destination: &mut B::Buffer,
    source_offset: usize,
    destination_offset: usize,
    elements: usize,
) -> Result<(), BackendError> {
    backend.copy_f32_rows(
        source,
        destination,
        F32RowCopy::new(
            1,
            elements,
            source_offset,
            elements,
            destination_offset,
            elements,
        )?,
    )
}

fn row_scratch<B: Backend + ?Sized>(
    backend: &mut B,
    width: usize,
) -> Result<(B::Buffer, B::Buffer), BackendError> {
    Ok((allocate_f32(backend, width)?, allocate_f32(backend, width)?))
}

fn row_argmax<B: Backend + ?Sized>(
    backend: &mut B,
    input: &B::Buffer,
    output: &mut B::Buffer,
) -> Result<u32, BackendError> {
    backend.argmax(input, output)?;
    let mut result = [0];
    backend.read_u32(output, &mut result)?;
    Ok(result[0])
}

fn validate_shared_row<T>(
    row: &DecodeRow<'_, T>,
    prefix: &[KvReadSpan<'_, T>],
    tokens: usize,
) -> Result<(), BackendError> {
    let error = || {
        BackendError::operation(
            "decode row shared prefix",
            "row spans differ from the shared prefix",
        )
    };
    if row.cache.mapped_tokens() < tokens {
        return Err(error());
    }
    let spans = row.cache.spans().get(..prefix.len()).ok_or_else(error)?;
    if !prefix.iter().zip(spans).all(|(a, b)| same_span(a, b)) {
        return Err(error());
    }
    Ok(())
}

struct RecurrentProjections<T> {
    qkv: T,
    convolved: T,
    query: T,
    key: T,
    value: T,
    alpha: T,
    beta: T,
}

impl<T> RecurrentProjections<T> {
    fn new<B: Backend<Buffer = T> + ?Sized>(
        backend: &mut B,
        layout: HeadLayout,
    ) -> Result<Self, BackendError> {
        let delta = layout.delta();
        Ok(Self {
            qkv: allocate_f32(backend, layout.packed_qkv_elements())?,
            convolved: allocate_f32(backend, layout.packed_qkv_elements())?,
            query: allocate_f32(backend, delta.query_elements())?,
            key: allocate_f32(backend, delta.query_elements())?,
            value: allocate_f32(backend, delta.value_elements())?,
            alpha: allocate_f32(backend, delta.value_heads())?,
            beta: allocate_f32(backend, delta.value_heads())?,
        })
    }
}

struct RecurrentScratch<T> {
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
    projections: RecurrentProjections<T>,
    window: T,
    matrix: T,
    log_decay: T,
    grouped_beta: T,
    grouped: T,
    stored: T,
}

impl<T> RecurrentScratch<T> {
    fn new<B: Backend<Buffer = T> + ?Sized>(
        backend: &mut B,
        slab: RecurrentSlabLayout,
        layout: HeadLayout,
    ) -> Result<Self, BackendError> {
        let delta = layout.delta();
        Ok(Self {
            slab,
            layout,
            projections: RecurrentProjections::new(backend, layout)?,
            window: allocate_f32(backend, slab.shape().convolution().state_elements())?,
            matrix: allocate_f32(backend, delta.state_elements())?,
            log_decay: allocate_f32(backend, delta.value_heads())?,
            grouped_beta: allocate_f32(backend, delta.value_heads())?,
            grouped: allocate_f32(backend, delta.value_elements())?,
            stored: allocate_f32(backend, delta.value_elements())?,
        })
    }

    fn load_window<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
        sequence: &RecurrentRows<'_, T>,
    ) -> Result<(), BackendError> {
        copy_range(
            backend,
            sequence.state,
            &mut self.window,
            self.slab.window_offset(sequence.layer)?,
            0,
            self.slab.shape().convolution().state_elements(),
        )
    }

    fn validate_sequence<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
        inputs: &RecurrentRowInputs<'_, T>,
        sequence: &RecurrentRows<'_, T>,
    ) -> Result<(), BackendError> {
        self.load_window(backend, sequence)?;
        for row in sequence.first_row..sequence.first_row + sequence.rows.get() {
            self.prepare(backend, inputs, row)?;
        }
        Ok(())
    }

    fn publish_sequence<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
        inputs: &RecurrentRowInputs<'_, T>,
        sequence: &mut RecurrentRows<'_, T>,
        output: &mut RowsMut<'_, T>,
    ) -> Result<(), BackendError> {
        self.load_state(backend, sequence)?;
        for row in sequence.first_row..sequence.first_row + sequence.rows.get() {
            self.prepare(backend, inputs, row)?;
            self.update(backend)?;
            backend.write_f32_row(
                &self.stored,
                output.buffer(),
                row,
                self.layout.delta().value_elements(),
            )?;
        }
        self.store_state(backend, sequence)
    }

    fn load_state<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
        sequence: &RecurrentRows<'_, T>,
    ) -> Result<(), BackendError> {
        self.load_window(backend, sequence)?;
        copy_range(
            backend,
            sequence.state,
            &mut self.matrix,
            self.slab.matrix_offset(sequence.layer)?,
            0,
            self.layout.delta().state_elements(),
        )
    }

    fn store_state<B: Backend<Buffer = T> + ?Sized>(
        &self,
        backend: &mut B,
        sequence: &mut RecurrentRows<'_, T>,
    ) -> Result<(), BackendError> {
        copy_range(
            backend,
            &self.matrix,
            sequence.state,
            0,
            self.slab.matrix_offset(sequence.layer)?,
            self.layout.delta().state_elements(),
        )?;
        copy_range(
            backend,
            &self.window,
            sequence.state,
            0,
            self.slab.window_offset(sequence.layer)?,
            self.slab.shape().convolution().state_elements(),
        )
    }

    fn prepare<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
        inputs: &RecurrentRowInputs<'_, T>,
        row: usize,
    ) -> Result<(), BackendError> {
        let p = &mut self.projections;
        copy_row(backend, inputs.qkv, row, &mut p.qkv)?;
        backend.causal_conv_silu(
            &p.qkv,
            inputs.convolution,
            &mut self.window,
            &mut p.convolved,
            self.slab.shape().convolution(),
        )?;
        backend.unpack_recurrent_qkv(
            &p.convolved,
            &mut p.query,
            &mut p.key,
            &mut p.value,
            self.layout,
        )?;
        copy_row(backend, inputs.alpha, row, &mut p.alpha)?;
        copy_row(backend, inputs.beta, row, &mut p.beta)?;
        backend.recurrent_gates(
            RecurrentGateInputs {
                alpha: &p.alpha,
                beta: &p.beta,
                negative_exp_a: inputs.negative_exp_a,
                dt_bias: inputs.dt_bias,
            },
            &mut self.log_decay,
            &mut self.grouped_beta,
            self.layout,
        )
    }

    fn update<B: Backend<Buffer = T> + ?Sized>(
        &mut self,
        backend: &mut B,
    ) -> Result<(), BackendError> {
        let p = &self.projections;
        backend.recurrent_gated_delta(
            GatedDeltaStep {
                query: &p.query,
                key: &p.key,
                value: &p.value,
                log_decay: &self.log_decay,
                beta: &self.grouped_beta,
            },
            &mut self.matrix,
            &mut self.grouped,
            self.layout.delta(),
        )?;
        backend.reorder_recurrent_values(
            &self.grouped,
            &mut self.stored,
            self.layout,
            HeadDirection::GroupedToStored,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::logit_digest;

    #[test]
    fn digest_matches_python_hashlib_vectors() {
        let ramp = |count: usize| -> Vec<u32> {
            (0..count)
                .map(|i| (i as f32 * 0.25 - 100.0).to_bits())
                .collect()
        };
        let cases = [
            (
                vec![0x00000000],
                "c091e437cddb11612d8c9d088679fe80374855553807029daf24750369e69588",
            ),
            (
                vec![0x80000000],
                "6b9957ca261ee10c5ff7e94d8bc1d281ca6e4fcaba1522a933b0bd99ef7140f5",
            ),
            (
                vec![0x3f800000, 0xc0200000, 0x3e000000],
                "d3228c906f1ff9cc6be117828b33ffeb0cc5ecf356c0378f07dfaec6137e1f39",
            ),
            (
                vec![0x7fc00000, 0x7f800000, 0xff800000, 0x00000001],
                "7e5ac53fa1b4b41500906f0c09ac56a4bfef6223ea7e17d51986537556d4ada2",
            ),
            (
                ramp(1000),
                "5ad9f30d2d8efc36abc792f697ac21151b9fbba67699dd38a86260762aa0054c",
            ),
            (
                ramp(1024),
                "e37fad893ed2a189ddc9acd1acab24a40a5b26e803060a16cf29d929030aecd5",
            ),
            (
                ramp(1025),
                "efbaf1cc1d2f04e495edaf7888930f4ba6e2d1393084824e24a683575383a64f",
            ),
            (
                ramp(3000),
                "f3ddf540af64b25f3edc9e1e42b4bc5cbc41fd2ba6fdebc981a57ef5c25989ba",
            ),
        ];
        for (bits, expected) in cases {
            let values: Vec<_> = bits.into_iter().map(f32::from_bits).collect();
            let actual: String = logit_digest(&values)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            assert_eq!(actual, expected);
        }
    }
}
