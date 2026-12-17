//! Dispatches the row-batched methods of the hybrid row engine.
use super::hybrid::{self, bindings, check_buffers, dispatch, layout_args};
use super::*;
use leone::backend::{fallback, DecodeRow, DecodeRows};

const RECURRENT_ROWS_MAX_WIDTH: usize = 4;
const RECURRENT_ROWS_MAX_KEY_DIM: usize = 128;
const RECURRENT_SCAN_COLUMNS: usize = 32;

/// Returns the FP32 workspace elements `recurrent_rows` needs for `rows` rows.
///
/// The regions match `rows.metal`: convolved rows (`rows * channels`), decay
/// and beta (`rows * value_heads` each), and query and key scales
/// (`rows * key_heads` each).
pub(super) fn recurrent_workspace_elements(
    rows: usize,
    shape: leone::RecurrentShape,
) -> Result<usize, BackendError> {
    let delta = shape.delta();
    let per_row = shape
        .convolution()
        .channels()
        .checked_add(2 * delta.value_heads() + 2 * delta.key_heads())
        .ok_or(BackendError::SizeOverflow {
            field: "recurrent row workspace",
        })?;
    batch_elements(rows, per_row, "recurrent row workspace")
}

/// Returns true when the native kernels cover `slab` and `layout`.
///
/// Wider convolutions or key heads use the named fallback
/// [`fallback::recurrent_rows`].
fn native_recurrent_shape(slab: RecurrentSlabLayout) -> bool {
    slab.shape().convolution().kernel_width() <= RECURRENT_ROWS_MAX_WIDTH
        && slab.shape().delta().key_dim() <= RECURRENT_ROWS_MAX_KEY_DIM
}

/// Returns the FP32 elements of the row workspace that `plan` admits.
///
/// Recurrent rows and attention rows run one at a time, so they share it.
pub(super) fn row_workspace_elements(plan: RowWorkspacePlan) -> Result<usize, BackendError> {
    Ok(
        recurrent_workspace_elements(plan.rows.get(), plan.recurrent)?.max(
            attention_workspace_elements(plan.rows.get(), plan.attention)?,
        ),
    )
}

pub(super) fn ensure_row_workspace(
    backend: &mut MetalBackend,
    elements: usize,
) -> Result<(), BackendError> {
    let current = backend
        .row_workspace
        .as_ref()
        .map_or(0, |buffer| buffer.layout.elements());
    if current >= elements {
        return Ok(());
    }
    backend.row_workspace = None;
    let buffer =
        backend.allocate_classified(BufferLayout::f32(elements)?, MemoryClass::BackendScratch)?;
    backend.row_workspace = Some(buffer);
    Ok(())
}

pub(super) fn recurrent_rows(
    backend: &mut MetalBackend,
    inputs: RecurrentRowInputs<'_, MetalBuffer>,
    sequences: &mut [RecurrentRows<'_, MetalBuffer>],
    output: RowsMut<'_, MetalBuffer>,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    if !native_recurrent_shape(slab) {
        return fallback::recurrent_rows(backend, inputs, sequences, output, slab, layout);
    }
    let mut output = output;
    validate_recurrent(backend, &inputs, sequences, &mut output, slab, layout)?;
    let rows = inputs.qkv.rows();
    ensure_row_workspace(backend, recurrent_workspace_elements(rows, slab.shape())?)?;
    let args = recurrent_args(rows, slab, layout)?;
    let workspace = backend
        .row_workspace
        .take()
        .ok_or_else(|| BackendError::operation("recurrent rows", "workspace is missing"))?;
    let call = RecurrentCall {
        inputs: &inputs,
        slab,
        workspace: &workspace,
        args,
    };
    let result = call.dispatch(backend, sequences, &mut output);
    backend.row_workspace = Some(workspace);
    result
}

fn recurrent_args(
    rows: usize,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<DispatchArgs, BackendError> {
    let threads = rows * layout.delta().value_heads();
    let mut args = layout_args(OP_RECURRENT_GATE_ROWS, layout, threads)?;
    args.rows = as_u32("recurrent rows", rows)?;
    let width = slab.shape().convolution().kernel_width();
    args.recurrent_width = as_u32("recurrent convolution width", width)?;
    Ok(args)
}

struct RecurrentCall<'a> {
    inputs: &'a RecurrentRowInputs<'a, MetalBuffer>,
    slab: RecurrentSlabLayout,
    workspace: &'a MetalBuffer,
    args: DispatchArgs,
}

impl RecurrentCall<'_> {
    // Gates validate every row before any convolution window or matrix changes.
    fn dispatch(
        &self,
        backend: &mut MetalBackend,
        sequences: &mut [RecurrentRows<'_, MetalBuffer>],
        output: &mut RowsMut<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        let args = self.args;
        self.gates(backend, args)?;
        for sequence in sequences.iter_mut() {
            self.convolve(backend, args, sequence)?;
        }
        self.norms(backend, args)?;
        for sequence in sequences.iter_mut() {
            self.scan(backend, args, sequence, output)?;
        }
        Ok(())
    }

    fn gates(&self, backend: &mut MetalBackend, args: DispatchArgs) -> Result<(), BackendError> {
        let buffers = bindings(&[
            (1, self.inputs.alpha.buffer()),
            (3, self.inputs.beta.buffer()),
            (9, self.inputs.negative_exp_a),
            (10, self.inputs.dt_bias),
            (11, self.workspace),
        ]);
        dispatch(backend, args, buffers, None)
    }

    fn convolve(
        &self,
        backend: &mut MetalBackend,
        args: DispatchArgs,
        sequence: &RecurrentRows<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        let channels = self.slab.shape().convolution().channels();
        let args = sequence_args(OP_RECURRENT_CONV_ROWS, args, sequence, self.slab, channels)?;
        let buffers = bindings(&[
            (1, self.inputs.qkv.buffer()),
            (3, self.inputs.convolution),
            (4, &*sequence.state),
            (11, self.workspace),
        ]);
        dispatch(backend, args, buffers, None)
    }

    fn norms(&self, backend: &mut MetalBackend, args: DispatchArgs) -> Result<(), BackendError> {
        let mut norm = args;
        norm.op = OP_RECURRENT_NORM_ROWS;
        let threads = 2 * self.inputs.qkv.rows() * self.slab.shape().delta().key_heads();
        norm.threads = as_u32("recurrent norm threads", threads)?;
        dispatch(backend, norm, bindings(&[(11, self.workspace)]), None)
    }

    fn scan(
        &self,
        backend: &mut MetalBackend,
        args: DispatchArgs,
        sequence: &RecurrentRows<'_, MetalBuffer>,
        output: &mut RowsMut<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        let delta = self.slab.shape().delta();
        // Full-width key heads keep each state column in registers.
        let op = if delta.key_dim() == RECURRENT_ROWS_MAX_KEY_DIM {
            OP_RECURRENT_SCAN_REGISTERS
        } else {
            OP_RECURRENT_SCAN_ROWS
        };
        let groups = delta.value_heads() * delta.value_dim().div_ceil(RECURRENT_SCAN_COLUMNS);
        let threads = batch_elements(groups, RECURRENT_SCAN_COLUMNS, "recurrent scan threads")?;
        let args = sequence_args(op, args, sequence, self.slab, threads)?;
        let buffers = bindings(&[
            (2, &*output.buffer()),
            (4, &*sequence.state),
            (11, self.workspace),
        ]);
        dispatch(backend, args, buffers, None)
    }
}

fn sequence_args(
    op: u32,
    base: DispatchArgs,
    sequence: &RecurrentRows<'_, MetalBuffer>,
    slab: RecurrentSlabLayout,
    threads: usize,
) -> Result<DispatchArgs, BackendError> {
    let mut args = base;
    args.op = op;
    args.threads = as_u32("recurrent row threads", threads)?;
    args.tokens = as_u32("recurrent sequence rows", sequence.rows.get())?;
    args.recurrent_first_row = as_u32("recurrent first row", sequence.first_row)?;
    args.recurrent_matrix_offset = as_u32(
        "recurrent matrix offset",
        slab.matrix_offset(sequence.layer)?,
    )?;
    args.recurrent_window_offset = as_u32(
        "recurrent window offset",
        slab.window_offset(sequence.layer)?,
    )?;
    Ok(args)
}

fn validate_recurrent(
    backend: &MetalBackend,
    inputs: &RecurrentRowInputs<'_, MetalBuffer>,
    sequences: &[RecurrentRows<'_, MetalBuffer>],
    output: &mut RowsMut<'_, MetalBuffer>,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    let delta = layout.delta();
    if slab.shape().delta() != delta {
        return Err(BackendError::operation(
            "recurrent rows",
            "slab and head dimensions differ",
        ));
    }
    let rows = inputs.qkv.rows();
    exact_rows(
        "recurrent QKV width",
        layout.packed_qkv_elements(),
        inputs.qkv.width(),
    )?;
    for (name, view) in [
        ("recurrent alpha", inputs.alpha),
        ("recurrent beta", inputs.beta),
    ] {
        exact_rows(name, rows, view.rows())?;
        exact_rows(name, delta.value_heads(), view.width())?;
    }
    exact_rows("recurrent output rows", rows, output.rows())?;
    exact_rows(
        "recurrent output width",
        delta.value_elements(),
        output.width(),
    )?;
    let output_elements = output.elements();
    check_row_capacity(
        backend,
        &[
            (inputs.qkv.buffer(), inputs.qkv.elements(), "recurrent QKV"),
            (
                inputs.alpha.buffer(),
                inputs.alpha.elements(),
                "recurrent alpha",
            ),
            (
                inputs.beta.buffer(),
                inputs.beta.elements(),
                "recurrent beta",
            ),
            (&*output.buffer(), output_elements, "recurrent output"),
        ],
    )?;
    check_buffers(
        backend,
        &[
            (
                inputs.convolution,
                slab.shape().convolution().state_elements(),
                "recurrent convolution",
            ),
            (
                inputs.negative_exp_a,
                delta.value_heads(),
                "recurrent negative exponential",
            ),
            (inputs.dt_bias, delta.value_heads(), "recurrent time bias"),
        ],
    )?;
    validate_sequences(backend, sequences, rows, slab)
}

fn validate_sequences(
    backend: &MetalBackend,
    sequences: &[RecurrentRows<'_, MetalBuffer>],
    rows: usize,
    slab: RecurrentSlabLayout,
) -> Result<(), BackendError> {
    if sequences.is_empty() {
        return Err(BackendError::Zero {
            field: "recurrent sequences",
        });
    }
    let mut next = 0;
    for sequence in sequences {
        exact_rows("recurrent first row", next, sequence.first_row)?;
        next = next
            .checked_add(sequence.rows.get())
            .filter(|&end| end <= rows)
            .ok_or_else(|| {
                BackendError::operation("recurrent rows", "sequence range exceeds active rows")
            })?;
        slab.matrix_offset(sequence.layer)?;
        check_buffers(
            backend,
            &[(&*sequence.state, slab.elements(), "recurrent slab")],
        )?;
    }
    exact_rows("recurrent covered rows", rows, next)
}

/// Checks FP32 row buffers that hold at least the active rows.
///
/// Row views borrow the leading rows of workspaces sized for more rows.
fn check_row_capacity(
    backend: &MetalBackend,
    buffers: &[(&MetalBuffer, usize, &'static str)],
) -> Result<(), BackendError> {
    for (buffer, elements, name) in buffers {
        backend.check_typed_buffer(buffer, BufferStorage::F32, name)?;
        if buffer.layout.elements() < *elements {
            return Err(BackendError::SizeMismatch {
                name,
                expected: *elements,
                actual: buffer.layout.elements(),
            });
        }
        as_u32(name, buffer.layout.elements())?;
    }
    Ok(())
}

fn exact_rows(field: &'static str, expected: usize, actual: usize) -> Result<(), BackendError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BackendError::operation(
            field,
            format!("expected {expected}, found {actual}"),
        ))
    }
}

/// Keys per partition partial; matches `ATTENTION_ROWS_PARTITION` in `rows.metal`.
const ATTENTION_ROWS_PARTITION: usize = 512;
/// FP32 partial elements one sub-run uses at most once it holds more than 8 rows.
const ATTENTION_ROWS_PARTIAL_LIMIT: usize = 1 << 24;
const ATTENTION_ROWS_TOKENS: usize = 8;
const ATTENTION_ROWS_MAX_DIM: usize = 256;
const ATTENTION_ROWS_MAX_GROUP: usize = 8;
const ATTENTION_ROWS_MAX_SPANS: usize = 4;

/// Returns true when the shape fits the native attention kernel.
///
/// Other shapes keep the existing span attention kernels.
pub(super) fn native_attention_shape(shape: AttentionShape) -> bool {
    shape.head_dim().is_multiple_of(32)
        && shape.head_dim() <= ATTENTION_ROWS_MAX_DIM
        && shape.n_head() / shape.n_head_kv() <= ATTENTION_ROWS_MAX_GROUP
}

/// Reserves bounded attention partials unless the row workspace already holds them.
///
/// KV allocations own the span scratch lease. Span attention must not grow the
/// backend's persistent row workspace.
pub(super) fn prepare_span_attention(
    backend: &mut MetalBackend,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    if !native_attention_shape(shape) || span_attention_workspace(backend, shape)?.is_some() {
        return Ok(());
    }
    let elements = attention_workspace_elements(shape.max_context(), shape)?;
    let scratch = Rc::clone(&backend.span_scratch);
    let mut scratch = scratch.borrow_mut();
    scratch.attention = None;
    scratch.attention = Some(
        backend.allocate_classified(BufferLayout::f32(elements)?, MemoryClass::BackendScratch)?,
    );
    Ok(())
}

fn span_attention_workspace(
    backend: &MetalBackend,
    shape: AttentionShape,
) -> Result<Option<MetalBuffer>, BackendError> {
    let minimum = attention_partial_elements(shape, shape.max_context())?;
    let scratch = backend.span_scratch.borrow();
    Ok(backend
        .row_workspace
        .iter()
        .chain(scratch.attention.iter())
        .find(|buffer| buffer.layout.elements() >= minimum)
        .map(MetalBuffer::shared_handle))
}

fn prepare_attention_cache(
    backend: &mut MetalBackend,
    cache: KvReadView<'_, MetalBuffer>,
    shape: AttentionShape,
) -> Result<MetalBuffer, BackendError> {
    backend.check_span_cache(&cache, shape)?;
    // Explicit preparation reserves the scratch before execution. Direct
    // callers may omit preparation; their KV owners retain the same lease.
    prepare_span_attention(backend, shape)?;
    span_attention_workspace(backend, shape)?
        .ok_or_else(|| BackendError::operation("attention rows", "workspace is not prepared"))
}

/// Returns the position of a row the native kernel serves.
///
/// A device position returns `None` and runs [`Backend::attention_decode_spans`]
/// alone. Host-position rows keep the partitioned kernel across span layouts.
fn native_position(row: &DecodeRow<'_, MetalBuffer>) -> Option<usize> {
    match row.position {
        Position::Host(position) => Some(position),
        Position::Device(_) => None,
    }
}

pub(super) fn attention_decode_rows(
    backend: &mut MetalBackend,
    batch: DecodeRows<'_, MetalBuffer>,
) -> Result<(), BackendError> {
    if !native_attention_shape(batch.shape) {
        return fallback::attention_decode_rows(backend, batch);
    }
    let DecodeRows {
        query,
        mut output,
        rows,
        shared_tokens,
        shape,
    } = batch;
    validate_attention_rows(backend, query, &mut output, rows.len(), shape)?;
    let batch = AttentionBatch {
        query,
        rows,
        positions: attention_positions(backend, rows, shape)?,
        shape,
    };
    check_shared_prefix(rows, shared_tokens)?;
    let mut scratch = None;
    let mut first = 0;
    while first < rows.len() {
        first += attention_step(backend, &batch, &mut output, first, &mut scratch)?;
    }
    backend.record_attention_rows(batch.positions.iter().flatten().count());
    Ok(())
}

/// Attends consecutive prefill rows with the partitioned rows kernel.
///
/// The caller selects a supported shape and validates the causal range.
/// Span gathering changes storage only; every run uses the same arithmetic.
pub(super) fn attention_prefill_spans(
    backend: &mut MetalBackend,
    query: &MetalBuffer,
    cache: KvReadView<'_, MetalBuffer>,
    output: &mut MetalBuffer,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<(), BackendError> {
    let width = shape.query_elements()?;
    let query = Rows::new(query, tokens, width)?;
    let mut output = RowsMut::new(output, tokens, width)?;
    validate_attention_rows(backend, query, &mut output, query.rows(), shape)?;
    let run = AttentionRun {
        cache,
        first: 0,
        count: query.rows(),
        position: start_position,
    };
    dispatch_attention_run(backend, query, &mut output, run, shape)
}

fn dispatch_gathered_attention_run(
    backend: &mut MetalBackend,
    query: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    run: AttentionRun<'_>,
    shape: AttentionShape,
    workspace: &MetalBuffer,
) -> Result<(), BackendError> {
    let end = run.position + run.count;
    let gathered = backend.prepare_span_gather(&run.cache, shape, end, shape.max_context())?;
    backend.copy_span_gather(&run.cache, gathered, end)?;
    let scratch = Rc::clone(&backend.span_scratch);
    let scratch = scratch.borrow();
    let key = scratch
        .gather_key
        .as_ref()
        .ok_or_else(|| BackendError::operation("attention rows", "key scratch missing"))?;
    let value = scratch
        .gather_value
        .as_ref()
        .ok_or_else(|| BackendError::operation("attention rows", "value scratch missing"))?;
    let spans = [KvReadSpan::new(key, value, 0, end, gathered.max_context())?];
    let run = AttentionRun {
        cache: KvReadView::new(&spans)?,
        ..run
    };
    dispatch_prepared_attention_run(backend, query, output, run, shape, workspace)
}

fn validate_attention_rows(
    backend: &MetalBackend,
    query: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    rows: usize,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    let width = shape.query_elements()?;
    exact_rows("decode rows", query.rows(), rows)?;
    exact_rows("decode query width", width, query.width())?;
    exact_rows("decode output rows", query.rows(), output.rows())?;
    exact_rows("decode output width", width, output.width())?;
    let output_elements = output.elements();
    check_row_capacity(
        backend,
        &[
            (query.buffer(), query.elements(), "decode query rows"),
            (&*output.buffer(), output_elements, "decode output rows"),
        ],
    )
}

/// The validated rows of one `attention_decode_rows` call.
///
/// `positions[r]` is `None` when row r runs [`Backend::attention_decode_spans`] alone.
struct AttentionBatch<'a> {
    query: Rows<'a, MetalBuffer>,
    rows: &'a [DecodeRow<'a, MetalBuffer>],
    positions: Vec<Option<usize>>,
    shape: AttentionShape,
}

/// Attends the run or fallback row that starts at `first` and returns its row count.
fn attention_step(
    backend: &mut MetalBackend,
    batch: &AttentionBatch<'_>,
    output: &mut RowsMut<'_, MetalBuffer>,
    first: usize,
    scratch: &mut Option<(MetalBuffer, MetalBuffer)>,
) -> Result<usize, BackendError> {
    let Some(position) = batch.positions[first] else {
        attention_fallback_row(backend, batch, output, first, scratch)?;
        return Ok(1);
    };
    let count = attention_run(batch.rows, &batch.positions, first);
    let run = AttentionRun {
        cache: batch.rows[first].cache,
        first,
        count,
        position,
    };
    dispatch_attention_run(backend, batch.query, output, run, batch.shape)?;
    Ok(count)
}

/// Returns each row's native position, checking every row before any dispatch.
fn attention_positions(
    backend: &MetalBackend,
    rows: &[DecodeRow<'_, MetalBuffer>],
    shape: AttentionShape,
) -> Result<Vec<Option<usize>>, BackendError> {
    rows.iter()
        .map(|row| {
            backend.check_span_cache(&row.cache, shape)?;
            let position = native_position(row);
            if let Some(position) = position {
                // The shape capacity bound precedes the mapped-token bound on every backend.
                check_context_position(position, shape.max_context())?;
                check_context_position(position, row.cache.mapped_tokens())?;
            }
            Ok(position)
        })
        .collect()
}

fn attention_fallback_row(
    backend: &mut MetalBackend,
    batch: &AttentionBatch<'_>,
    output: &mut RowsMut<'_, MetalBuffer>,
    index: usize,
    scratch: &mut Option<(MetalBuffer, MetalBuffer)>,
) -> Result<(), BackendError> {
    let width = batch.query.width();
    let (input, attended) = match scratch {
        Some(pair) => pair,
        None => {
            let layout = BufferLayout::f32(width)?;
            scratch.insert((backend.allocate(layout)?, backend.allocate(layout)?))
        }
    };
    let row = &batch.rows[index];
    backend.copy_f32_row(batch.query.buffer(), index, width, input)?;
    backend.attention_decode_spans(input, row.cache, attended, batch.shape, row.position)?;
    backend.write_f32_row(attended, output.buffer(), index, width)
}

/// Returns the length of the run that starts at `first`.
///
/// A run holds consecutive rows over the same spans at consecutive
/// positions. Runs select dispatch grouping only; each row's arithmetic is
/// the same in any run.
fn attention_run(
    rows: &[DecodeRow<'_, MetalBuffer>],
    positions: &[Option<usize>],
    first: usize,
) -> usize {
    let mut count = 1;
    while first + count < rows.len()
        && positions[first + count].is_some()
        && positions[first + count] == positions[first].map(|position| position + count)
        && same_spans(rows[first].cache.spans(), rows[first + count].cache.spans())
    {
        count += 1;
    }
    count
}

fn same_spans(a: &[KvReadSpan<'_, MetalBuffer>], b: &[KvReadSpan<'_, MetalBuffer>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_span(a, b))
}

fn same_span(a: &KvReadSpan<'_, MetalBuffer>, b: &KvReadSpan<'_, MetalBuffer>) -> bool {
    std::ptr::eq(a.key(), b.key())
        && std::ptr::eq(a.value(), b.value())
        && a.logical_start() == b.logical_start()
        && a.token_count() == b.token_count()
        && a.capacity_token_count() == b.capacity_token_count()
}

/// Checks that every row maps the first `tokens` positions through the same spans.
fn check_shared_prefix(
    rows: &[DecodeRow<'_, MetalBuffer>],
    tokens: usize,
) -> Result<(), BackendError> {
    if tokens == 0 {
        return Ok(());
    }
    let prefix = shared_prefix(rows, tokens)?;
    let shares = |row: &DecodeRow<'_, MetalBuffer>| {
        let spans = row.cache.spans();
        row.cache.mapped_tokens() >= tokens
            && spans.len() >= prefix.len()
            && same_spans(prefix, &spans[..prefix.len()])
    };
    if !rows.iter().all(shares) {
        return Err(BackendError::operation(
            "decode row shared prefix",
            "row spans differ from the shared prefix",
        ));
    }
    Ok(())
}

/// Returns the first row's spans that cover the first `tokens` positions.
fn shared_prefix<'a>(
    rows: &[DecodeRow<'a, MetalBuffer>],
    tokens: usize,
) -> Result<&'a [KvReadSpan<'a, MetalBuffer>], BackendError> {
    let spans = rows.first().map_or(&[][..], |row| row.cache.spans());
    match spans.iter().position(|span| span.mapped_end() >= tokens) {
        Some(last) => Ok(&spans[..=last]),
        None => Err(BackendError::operation(
            "decode row shared prefix",
            "shared spans do not cover the claimed tokens",
        )),
    }
}

struct AttentionRun<'a> {
    cache: KvReadView<'a, MetalBuffer>,
    first: usize,
    count: usize,
    position: usize,
}

/// Returns the FP32 partial elements of one row whose keys end before `end`.
fn attention_partial_elements(shape: AttentionShape, end: usize) -> Result<usize, BackendError> {
    end.div_ceil(ATTENTION_ROWS_PARTITION)
        .checked_mul(shape.head_dim() + 2)
        .and_then(|elements| elements.checked_mul(shape.n_head()))
        .ok_or(BackendError::SizeOverflow {
            field: "attention row partials",
        })
}

/// Returns the rows of one sub-run: a multiple of 8, at least 8, whose
/// partials fit [`ATTENTION_ROWS_PARTIAL_LIMIT`] when 8 rows do.
fn attention_sub_rows(per_row: usize) -> usize {
    (ATTENTION_ROWS_PARTIAL_LIMIT / per_row / ATTENTION_ROWS_TOKENS).max(1) * ATTENTION_ROWS_TOKENS
}

/// Returns the FP32 workspace elements `attention_decode_rows` needs for `rows` rows.
///
/// Shapes that use the named fallback need none.
pub(super) fn attention_workspace_elements(
    rows: usize,
    shape: AttentionShape,
) -> Result<usize, BackendError> {
    if !native_attention_shape(shape) {
        return Ok(0);
    }
    let per_row = attention_partial_elements(shape, shape.max_context())?;
    let all_rows = batch_elements(rows, per_row, "attention row workspace")?;
    let eight_rows = batch_elements(ATTENTION_ROWS_TOKENS, per_row, "attention row workspace")?;
    // A sub-run above 8 rows keeps rows * p <= LIMIT. Otherwise, it holds
    // at most 8 rows of at most p_max, the per-row size at max_context.
    Ok(all_rows.min(ATTENTION_ROWS_PARTIAL_LIMIT.max(eight_rows)))
}

/// Attends one run using prepared row scratch or the KV-owned scratch lease.
///
/// Gather changes storage only. Sub-runs bound scratch; each row keeps its
/// absolute partitions, key tiles, and ascending combine order.
fn dispatch_attention_run(
    backend: &mut MetalBackend,
    query: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    run: AttentionRun<'_>,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    let cache = run.cache;
    backend.with_span_scratch(|backend| {
        let workspace = prepare_attention_cache(backend, cache, shape)?;
        if cache.spans().len() > ATTENTION_ROWS_MAX_SPANS {
            dispatch_gathered_attention_run(backend, query, output, run, shape, &workspace)
        } else {
            dispatch_prepared_attention_run(backend, query, output, run, shape, &workspace)
        }
    })?;
    backend.span_scratch_lease().retain(cache);
    Ok(())
}

fn dispatch_prepared_attention_run(
    backend: &MetalBackend,
    query: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    run: AttentionRun<'_>,
    shape: AttentionShape,
    workspace: &MetalBuffer,
) -> Result<(), BackendError> {
    let mut args = attention_args(run.cache, shape)?;
    let per_row = attention_partial_elements(shape, run.position + run.count)?;
    let capacity = workspace.layout.elements() / per_row;
    if capacity == 0 {
        return Err(BackendError::operation(
            "attention rows",
            "workspace is too small",
        ));
    }
    let capacity = if capacity >= ATTENTION_ROWS_TOKENS {
        capacity / ATTENTION_ROWS_TOKENS * ATTENTION_ROWS_TOKENS
    } else {
        capacity
    };
    let sub_rows = attention_sub_rows(per_row).min(capacity);
    for offset in (0..run.count).step_by(sub_rows) {
        let count = sub_rows.min(run.count - offset);
        let partitions = (run.position + offset + count).div_ceil(ATTENTION_ROWS_PARTITION);
        [args.row, args.tokens, args.start_position, args.tile_count] = u32_fields([
            ("attention first row", run.first + offset),
            ("attention run rows", count),
            ("attention run position", run.position + offset),
            ("attention partitions", partitions),
        ])?;
        dispatch_attention_partials(backend, query, output, run.cache, workspace, args)?;
    }
    Ok(())
}

/// Returns the shape and span fields of an attention rows dispatch.
fn attention_args(
    cache: KvReadView<'_, MetalBuffer>,
    shape: AttentionShape,
) -> Result<DispatchArgs, BackendError> {
    let mut args = DispatchArgs::default();
    [
        args.n_head,
        args.n_head_kv,
        args.head_dim,
        args.attention_span_count,
    ] = u32_fields([
        ("attention query heads", shape.n_head()),
        ("attention KV heads", shape.n_head_kv()),
        ("attention head width", shape.head_dim()),
        ("attention spans", cache.spans().len()),
    ])?;
    for (index, span) in cache.spans().iter().enumerate() {
        let descriptor = u32_fields([
            ("attention span start", span.logical_start()),
            ("attention span tokens", span.token_count()),
            ("attention span capacity", span.capacity_token_count()),
        ])?;
        args.attention_spans[index * 3..index * 3 + 3].copy_from_slice(&descriptor);
    }
    Ok(args)
}

fn dispatch_attention_partials(
    backend: &MetalBackend,
    query: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    cache: KvReadView<'_, MetalBuffer>,
    workspace: &MetalBuffer,
    mut args: DispatchArgs,
) -> Result<(), BackendError> {
    let [partial_threads, combine_threads] = attention_threads(args)?;
    args.op = OP_ATTENTION_ROWS;
    args.threads = partial_threads;
    let mut buffers = bindings(&[(1, query.buffer()), (11, workspace)]);
    for (index, span) in cache.spans().iter().enumerate() {
        buffers[3 + index] = Some(span.key());
        buffers[7 + index] = Some(span.value());
    }
    backend.dispatch(args, buffers)?;
    args.op = OP_ATTENTION_ROWS_COMBINE;
    args.threads = combine_threads;
    backend.dispatch(args, bindings(&[(2, &*output.buffer()), (11, workspace)]))
}

fn u32_fields<const N: usize>(
    fields: [(&'static str, usize); N],
) -> Result<[u32; N], BackendError> {
    let mut values = [0; N];
    for (value, (name, field)) in values.iter_mut().zip(fields) {
        *value = as_u32(name, field)?;
    }
    Ok(values)
}

/// Returns the partial and combine thread counts for one sub-run.
///
/// Partials use one 256-lane threadgroup per (KV head, 8-row block,
/// partition); the combine uses one simdgroup per (row, query head).
fn attention_threads(args: DispatchArgs) -> Result<[u32; 2], BackendError> {
    let overflow = BackendError::SizeOverflow {
        field: "attention row threads",
    };
    let rows = args.tokens as usize;
    let partials = (args.n_head_kv as usize)
        .checked_mul(rows.div_ceil(ATTENTION_ROWS_TOKENS))
        .and_then(|groups| groups.checked_mul(args.tile_count as usize))
        .and_then(|groups| groups.checked_mul(REDUCTION_LANES));
    let combine = rows
        .checked_mul(args.n_head as usize)
        .and_then(|pairs| pairs.checked_mul(32));
    let (Some(partials), Some(combine)) = (partials, combine) else {
        return Err(overflow);
    };
    u32_fields([
        ("attention row threads", partials),
        ("attention combine threads", combine),
    ])
}

/// Applies `leone_head_norm_rope` to each row at that row's position.
///
/// Prepared host positions within the research batch capacity use the upload ring.
/// Other host lists dispatch once per consecutive run. Device positions
/// dispatch once. Each head vector's arithmetic equals
/// [`Backend::head_norm_rope`] on its row alone.
pub(super) fn head_norm_rope_rows(
    backend: &mut MetalBackend,
    input: Rows<'_, MetalBuffer>,
    weights: &MetalBuffer,
    mut output: RowsMut<'_, MetalBuffer>,
    shape: HeadNormRopeShape,
    positions: RowPositions<'_, MetalBuffer>,
) -> Result<(), BackendError> {
    let width = shape.vectors().elements()?;
    validate_head_norm_rows(backend, input, &mut output, width, positions.rows())?;
    check_buffers(
        backend,
        &[(weights, shape.head_dim(), "hybrid head norm weights")],
    )?;
    let args = head_norm_row_args(input.rows(), shape)?;
    let buffers = bindings(&[(1, input.buffer()), (2, &*output.buffer()), (3, weights)]);
    match positions {
        RowPositions::Host(list) => head_norm_host_positions(backend, args, buffers, list, width),
        RowPositions::Device { positions, rows } => {
            check_row_positions(backend, positions, rows.get())?;
            head_norm_device_positions(backend, args, buffers, positions, input.elements())
        }
    }
}

fn head_norm_host_positions(
    backend: &mut MetalBackend,
    args: DispatchArgs,
    buffers: [Option<&MetalBuffer>; 12],
    list: &[usize],
    width: usize,
) -> Result<(), BackendError> {
    if list.len() > RESEARCH_BATCH_SIZE {
        return head_norm_host_runs(backend, args, buffers, list, width);
    }
    let Some(ring) = backend.position_ring.as_mut() else {
        return head_norm_host_runs(backend, args, buffers, list, width);
    };
    let positions = ring.stage(list)?;
    head_norm_device_positions(backend, args, buffers, &positions, list.len() * width)
}

fn head_norm_device_positions<'a>(
    backend: &mut MetalBackend,
    mut args: DispatchArgs,
    mut buffers: [Option<&'a MetalBuffer>; 12],
    positions: &'a MetalBuffer,
    elements: usize,
) -> Result<(), BackendError> {
    args.hybrid_device_position = 3;
    buffers[0] = Some(positions);
    dispatch(backend, args, buffers, Some(elements))
}

fn head_norm_row_args(rows: usize, shape: HeadNormRopeShape) -> Result<DispatchArgs, BackendError> {
    let vectors = VectorShape::new(
        batch_elements(rows, shape.heads(), "head norm row vectors")?,
        shape.head_dim(),
    )?;
    let mut args = hybrid::head_norm_args(vectors, shape)?;
    args.batch_rows = as_u32("head norm row heads", shape.heads())?;
    Ok(args)
}

fn validate_head_norm_rows(
    backend: &MetalBackend,
    input: Rows<'_, MetalBuffer>,
    output: &mut RowsMut<'_, MetalBuffer>,
    width: usize,
    positions: usize,
) -> Result<(), BackendError> {
    exact_rows("head norm output rows", input.rows(), output.rows())?;
    exact_rows("head norm input width", width, input.width())?;
    exact_rows("head norm output width", width, output.width())?;
    exact_rows("head norm row positions", input.rows(), positions)?;
    let output_elements = output.elements();
    check_row_capacity(
        backend,
        &[
            (input.buffer(), input.elements(), "head norm input rows"),
            (&*output.buffer(), output_elements, "head norm output rows"),
        ],
    )
}

fn check_row_positions(
    backend: &MetalBackend,
    positions: &MetalBuffer,
    rows: usize,
) -> Result<(), BackendError> {
    backend.check_owner(positions, "head norm row positions")?;
    MetalBackend::check_storage(positions, BufferStorage::U32, "head norm row positions")?;
    if positions.layout.elements() < rows {
        return Err(BackendError::SizeMismatch {
            name: "head norm row positions",
            expected: rows,
            actual: positions.layout.elements(),
        });
    }
    Ok(())
}

/// Dispatches each run of consecutive host positions with its first position.
fn head_norm_host_runs(
    backend: &mut MetalBackend,
    mut args: DispatchArgs,
    buffers: [Option<&MetalBuffer>; 12],
    positions: &[usize],
    width: usize,
) -> Result<(), BackendError> {
    let heads = args.batch_rows as usize;
    args.hybrid_device_position = 2;
    let mut first = 0;
    while first < positions.len() {
        let count = consecutive_positions(positions, first);
        as_u32("head norm position", positions[first] + count - 1)?;
        [args.row, args.start_position, args.threads] = u32_fields([
            ("head norm first vector", first * heads),
            ("head norm position", positions[first]),
            ("head norm threads", count * heads * REDUCTION_LANES),
        ])?;
        dispatch(backend, args, buffers, Some(count * width))?;
        first += count;
    }
    Ok(())
}

/// Returns the length of the run of consecutive positions that starts at `first`.
fn consecutive_positions(positions: &[usize], first: usize) -> usize {
    positions[first..]
        .iter()
        .enumerate()
        .take_while(|&(offset, &position)| Some(position) == positions[first].checked_add(offset))
        .count()
}

/// Applies `leone_rms_norm` with one threadgroup per row.
///
/// Each row's bits equal [`Backend::rms_norm`] on that row alone. The backend
/// stages no quantized activations, so prepared GEMM rows read FP32 input.
pub(super) fn rms_norm_rows(
    backend: &MetalBackend,
    input: Rows<'_, MetalBuffer>,
    weight: &MetalBuffer,
    mut output: RowsMut<'_, MetalBuffer>,
    epsilon: f32,
) -> Result<(), BackendError> {
    validate_positive("epsilon", epsilon)?;
    exact_rows("RMSNorm output rows", input.rows(), output.rows())?;
    exact_rows("RMSNorm output width", input.width(), output.width())?;
    let output_elements = output.elements();
    check_row_capacity(
        backend,
        &[
            (input.buffer(), input.elements(), "RMSNorm input rows"),
            (&*output.buffer(), output_elements, "RMSNorm output rows"),
        ],
    )?;
    check_buffers(backend, &[(weight, input.width(), "RMSNorm weight")])?;
    let shape = VectorShape::new(input.rows(), input.width())?;
    let args = MetalBackend::rms_norm_args(shape, input.elements(), epsilon)?;
    backend.dispatch(
        args,
        bindings(&[(1, input.buffer()), (2, &*output.buffer()), (10, weight)]),
    )
}

/// Writes [`Backend::argmax`] of each row with one threadgroup per row.
pub(super) fn argmax_rows(
    backend: &MetalBackend,
    input: Rows<'_, MetalBuffer>,
    output: &mut MetalBuffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    check_row_capacity(
        backend,
        &[(input.buffer(), input.elements(), "argmax input rows")],
    )?;
    let end = output_offset
        .checked_add(input.rows())
        .ok_or(BackendError::SizeOverflow {
            field: "argmax row output",
        })?;
    backend.check_extent(output, BufferStorage::U32, end, "argmax row output")?;
    let threads = batch_elements(input.rows(), REDUCTION_LANES, "argmax row threads")?;
    let mut args = MetalBackend::args(OP_ARGMAX_ROWS, threads)?;
    args.columns = as_u32("argmax row width", input.width())?;
    args.row = as_u32("argmax output offset", output_offset)?;
    backend.dispatch(args, bindings(&[(1, input.buffer()), (8, &*output)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_workspace_covers_every_partition_and_run_count() {
        for (heads, kv_heads, dim, context) in [
            (1, 1, 32, 1),
            (8, 2, 128, 1537),
            (16, 4, 256, 8200),
            (16, 4, 256, 262145),
        ] {
            let shape = AttentionShape::new(heads, kv_heads, dim, context).unwrap();
            for rows in [1, 7, 8, 9, 64, 300, 1024] {
                let prepared = attention_workspace_elements(rows, shape).unwrap();
                // p(end) is constant within each partition. Include the final end too.
                for end in (1..=context)
                    .step_by(ATTENTION_ROWS_PARTITION)
                    .chain(std::iter::once(context))
                {
                    let per_row = attention_partial_elements(shape, end).unwrap();
                    for count in 1..=rows {
                        let required = count.min(attention_sub_rows(per_row)) * per_row;
                        assert!(
                            required <= prepared,
                            "shape={shape:?}, rows={rows}, end={end}, count={count}: {required} > {prepared}"
                        );
                    }
                }
            }
        }
    }
}
