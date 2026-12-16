//! Runs decode and chunk rows through the same layer arithmetic.
#[path = "mixers.rs"]
mod mixers;
#[path = "projections.rs"]
mod projections;
#[path = "workspace.rs"]
mod workspace;
use super::HybridPlan;
use crate::backend::{F32RowCopy, LogitRows, RowWorkspacePlan, Rows, RowsMut};
use crate::hybrid_sequence::{HybridCheckpoint, HybridSequence, HybridStateError};
use crate::kv::KvAppendRange;
use crate::model::{hybrid::HybridLayer, ModelWeights};
use crate::{Backend, BackendError, BufferLayout, KvReadSpan, MemoryClass, VectorShape};
use std::num::NonZeroUsize;
pub(super) use workspace::activation_bytes;
pub(crate) use workspace::{RowSelection, RowWorkspace, RowWorkspaceSnapshot};

/// Prepares every row before device writes and restores all rows on rejection.
pub(crate) fn prepare_kv_rows<B: Backend>(
    backend: &mut B,
    rows: &mut [(&mut HybridSequence<B>, NonZeroUsize)],
) -> Result<(), (usize, HybridStateError)> {
    let mut rollbacks = Vec::new();
    rollbacks.try_reserve_exact(rows.len()).map_err(|error| {
        (
            0,
            BackendError::operation("allocate hybrid KV rollback rows", error).into(),
        )
    })?;
    for row in 0..rows.len() {
        let (sequence, count) = &mut rows[row];
        match sequence.prepare_append_transactional(backend, count.get()) {
            Ok((_range, rollback)) => rollbacks.push(rollback),
            Err(source) => {
                for ((sequence, _), rollback) in rows.iter_mut().zip(rollbacks) {
                    sequence.kv_mut().restore_append_position(rollback);
                }
                return Err((row, source));
            }
        }
    }
    Ok(())
}

/// Rows of one forward pass, in position-major order.
pub(crate) enum RowPlan<'p, 's, B: Backend> {
    Decode {
        sequences: &'p mut [&'s mut HybridSequence<B>],
    },
    Prefill {
        sequence: &'s mut HybridSequence<B>,
    },
    Chunk {
        sequence: &'s mut HybridSequence<B>,
    },
}

impl<B: Backend> RowPlan<'_, '_, B> {
    fn sequences(&self) -> Vec<&HybridSequence<B>> {
        match self {
            Self::Decode { sequences } => sequences.iter().map(|s| &**s).collect(),
            Self::Chunk { sequence } | Self::Prefill { sequence } => vec![sequence],
        }
    }

    fn sequences_mut(&mut self) -> Vec<&mut HybridSequence<B>> {
        match self {
            Self::Decode { sequences } => sequences.iter_mut().map(|s| &mut **s).collect(),
            Self::Chunk { sequence } | Self::Prefill { sequence } => vec![sequence],
        }
    }

    fn sequence_rows(&self, rows: usize) -> usize {
        match self {
            Self::Decode { .. } => 1,
            Self::Chunk { .. } | Self::Prefill { .. } => rows,
        }
    }
}

/// Mapped end of the longest leading run of identical decode-row read spans.
///
/// Spans match when they share key and value buffers by pointer and have the
/// same logical start, mapped length, and capacity. One row, or no common
/// leading span, returns 0.
pub(crate) fn shared_decode_tokens<B: Backend>(sequences: &[&HybridSequence<B>]) -> usize {
    if sequences.len() < 2 {
        return 0;
    }
    span_shared_tokens(sequences)
}

fn span_shared_tokens<B: Backend>(sequences: &[&HybridSequence<B>]) -> usize {
    let mut rows = Vec::with_capacity(sequences.len());
    for sequence in sequences {
        let Ok(spans) = sequence.attention().read_spans(0) else {
            return 0;
        };
        rows.push(spans);
    }
    leading_shared_mapped_end(&rows)
}

fn leading_shared_mapped_end<T>(rows: &[Vec<KvReadSpan<'_, T>>]) -> usize {
    let Some(first) = rows.first() else {
        return 0;
    };
    let mut shared = 0;
    for (index, span) in first.iter().enumerate() {
        if !row_span_matches(rows, index, span) {
            break;
        }
        shared = span.mapped_end();
    }
    shared
}

fn row_span_matches<T>(
    rows: &[Vec<KvReadSpan<'_, T>>],
    index: usize,
    span: &KvReadSpan<'_, T>,
) -> bool {
    rows.iter().all(|row| {
        row.get(index)
            .is_some_and(|other| same_read_span(span, other))
    })
}

fn same_read_span<T>(left: &KvReadSpan<'_, T>, right: &KvReadSpan<'_, T>) -> bool {
    read_span_key(left) == read_span_key(right)
}

fn read_span_key<T>(span: &KvReadSpan<'_, T>) -> (*const T, *const T, usize, usize, usize) {
    (
        span.key() as *const T,
        span.value() as *const T,
        span.logical_start(),
        span.token_count(),
        span.capacity_token_count(),
    )
}

fn bind_shared_tokens<B: Backend>(plan: &RowPlan<'_, '_, B>, work: &mut RowWorkspace<B>) {
    work.set_shared_tokens(plan_shared_tokens(plan));
    #[cfg(test)]
    LAST_SHARED_TOKENS.with(|cell| cell.set(work.shared_tokens()));
}

fn plan_shared_tokens<B: Backend>(plan: &RowPlan<'_, '_, B>) -> usize {
    #[cfg(test)]
    if let Some(tokens) = SHARED_TOKENS_OVERRIDE.with(std::cell::Cell::get) {
        return tokens;
    }
    match plan {
        RowPlan::Decode { sequences } => {
            let views: Vec<_> = sequences.iter().map(|sequence| &**sequence).collect();
            shared_decode_tokens(&views)
        }
        RowPlan::Chunk { .. } | RowPlan::Prefill { .. } => 0,
    }
}

#[cfg(test)]
thread_local! {
    static LAST_SHARED_TOKENS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SHARED_TOKENS_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Shared prefix length passed to the last decode step on this thread.
#[cfg(test)]
pub(crate) fn last_decode_shared_tokens() -> usize {
    LAST_SHARED_TOKENS.with(std::cell::Cell::get)
}

/// Overrides the decode-step shared prefix until the guard drops.
#[cfg(test)]
#[must_use]
pub(crate) struct ForcedSharedTokens {
    previous: Option<usize>,
}

#[cfg(test)]
impl ForcedSharedTokens {
    pub(crate) fn new(tokens: usize) -> Self {
        let previous = SHARED_TOKENS_OVERRIDE.with(|cell| cell.replace(Some(tokens)));
        Self { previous }
    }
}

#[cfg(test)]
impl Drop for ForcedSharedTokens {
    fn drop(&mut self) {
        SHARED_TOKENS_OVERRIDE.with(|cell| cell.set(self.previous));
    }
}

/// Receives hidden rows after selected decoder layers.
pub(crate) trait HybridFeatureCapture<B: Backend> {
    fn selected_layers(&self) -> &[usize];
    fn capture(
        &mut self,
        backend: &mut B,
        layer: usize,
        hidden_rows: &B::Buffer,
    ) -> Result<(), BackendError>;
}

/// Evaluates rows and commits their KV positions, poisoning all participants on a write failure.
pub(crate) fn forward_rows<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    plan: RowPlan<'_, '_, B>,
    workspace: &mut RowWorkspace<B>,
    tokens: &[u32],
) -> Result<(), HybridStateError> {
    forward_rows_capture(backend, weights, plan, workspace, tokens, None)
}

pub(crate) fn forward_rows_capture<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    mut plan: RowPlan<'_, '_, B>,
    workspace: &mut RowWorkspace<B>,
    tokens: &[u32],
    capture: Option<&mut dyn HybridFeatureCapture<B>>,
) -> Result<(), HybridStateError> {
    validate(weights, &plan, workspace, tokens)?;
    validate_capture(capture.as_deref(), weights.hybrid_layers().unwrap().1.len())?;
    backend.prepare_row_workspace(workspace.plan)?;
    let rows = plan.sequence_rows(tokens.len());
    let result = execute(
        backend, weights, &mut plan, workspace, tokens, rows, capture,
    );
    if result.is_err() {
        for sequence in plan.sequences_mut() {
            sequence.poison();
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn execute<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    plan: &mut RowPlan<'_, '_, B>,
    work: &mut RowWorkspace<B>,
    tokens: &[u32],
    sequence_rows: usize,
    mut capture: Option<&mut dyn HybridFeatureCapture<B>>,
) -> Result<(), HybridStateError> {
    let ranges = prepare_rows(backend, plan, work, sequence_rows)?;
    bind_shared_tokens(plan, work);
    embed(backend, weights, work, tokens)?;
    let (config, layers) = weights.hybrid_layers().unwrap();
    for (index, (layer, slot)) in layers.iter().zip(config.slots()).enumerate() {
        run_layer(backend, layer, *slot, plan, &ranges, work, tokens.len())?;
        capture_layer(backend, &mut capture, index, &work.a.hidden)?;
    }
    run_output(backend, weights, work, tokens.len())?;
    for (sequence, range) in plan.sequences_mut().into_iter().zip(ranges) {
        sequence.commit_append(backend, range)?;
    }
    Ok(())
}

fn validate<B: Backend>(
    weights: &ModelWeights<B>,
    plan: &RowPlan<'_, '_, B>,
    work: &RowWorkspace<B>,
    tokens: &[u32],
) -> Result<(), HybridStateError> {
    check_rows(plan, work.plan, tokens)?;
    validate_prefill(plan, work)?;
    let (config, layers) = weights
        .hybrid_layers()
        .ok_or(HybridStateError::StateLayout)?;
    if layers.len() != config.slots().len()
        || weights.token_embedding.shape.rows() != work.plan.vocabulary
        || HybridPlan::new(config.descriptor())? != work.shape
    {
        return Err(HybridStateError::StateLayout);
    }
    validate_layers(layers, config.slots())?;
    validate_sequences(config, plan, tokens.len())?;
    check_tokens(tokens, work.plan.vocabulary)
}

fn validate_layers<B: Backend>(
    layers: &[HybridLayer<B>],
    slots: &[crate::model::HybridLayerSlot],
) -> Result<(), HybridStateError> {
    use crate::model::{hybrid::HybridMixer, HybridLayerSlot};
    for (layer, slot) in layers.iter().zip(slots) {
        let matches = match (&layer.mixer, *slot) {
            (
                HybridMixer::Recurrent { state_index, .. },
                HybridLayerSlot::Recurrent { state_index: index },
            ) => *state_index == index,
            (
                HybridMixer::FullAttention { kv_index, .. },
                HybridLayerSlot::FullAttention { kv_index: index },
            ) => *kv_index == index,
            _ => false,
        };
        if !matches {
            return Err(HybridStateError::StateLayout);
        }
    }
    Ok(())
}

fn check_rows<B: Backend>(
    plan: &RowPlan<'_, '_, B>,
    workspace: RowWorkspacePlan,
    tokens: &[u32],
) -> Result<(), BackendError> {
    let expected = match plan {
        RowPlan::Decode { sequences } => sequences.len(),
        RowPlan::Chunk { .. } | RowPlan::Prefill { .. } => tokens.len(),
    };
    if tokens.is_empty() || tokens.len() != expected {
        return Err(BackendError::SizeMismatch {
            name: "forward row tokens",
            expected,
            actual: tokens.len(),
        });
    }
    let capacity = match plan {
        RowPlan::Decode { .. } => workspace.rows.get().min(8),
        RowPlan::Chunk { .. } | RowPlan::Prefill { .. } => workspace.rows.get(),
    };
    if tokens.len() > capacity {
        return Err(BackendError::RowOutOfBounds {
            row: tokens.len() - 1,
            rows: capacity,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_layer<B: Backend>(
    backend: &mut B,
    layer: &HybridLayer<B>,
    slot: crate::model::HybridLayerSlot,
    plan: &mut RowPlan<'_, '_, B>,
    ranges: &[KvAppendRange],
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    normalize(
        backend,
        &work.a.hidden,
        &layer.input_norm,
        &mut work.a.norm,
        work.plan,
        work.shape.epsilon,
        work.projections.prefill,
    )?;
    mixers::run(backend, &layer.mixer, slot, plan, ranges, work, rows)?;
    normalize(
        backend,
        &work.a.post_attention,
        &layer.post_norm,
        &mut work.a.norm,
        work.plan,
        work.shape.epsilon,
        work.projections.prefill,
    )?;
    run_ffn(backend, layer, work, rows)?;
    std::mem::swap(&mut work.a.hidden, &mut work.a.next_hidden);
    Ok(())
}

fn run_ffn<B: Backend>(
    backend: &mut B,
    layer: &HybridLayer<B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), BackendError> {
    let p = &mut work.projections;
    p.pair(
        backend,
        &layer.ffn_gate,
        &layer.ffn_up,
        &work.a.norm,
        &mut work.a.ffn_gate,
        &mut work.a.ffn_up,
        rows,
    )?;
    p.swiglu(
        backend,
        &work.a.ffn_gate,
        &work.a.ffn_up,
        &mut work.a.ffn,
        rows,
        work.shape.feed_forward,
    )?;
    p.residual(
        backend,
        &layer.ffn_down,
        &work.a.ffn,
        &work.a.post_attention,
        &mut work.a.next_hidden,
        &mut work.a.norm,
        rows,
        true,
    )
}

fn run_output<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), BackendError> {
    normalize(
        backend,
        &work.a.hidden,
        &weights.output_norm,
        &mut work.a.norm,
        work.plan,
        work.shape.epsilon,
        work.projections.prefill,
    )?;
    let (count, first) = match work.plan.logits {
        LogitRows::All => (rows, 0),
        LogitRows::Last => (1, rows - 1),
    };
    work.projections.project_from(
        backend,
        projections::output_weight(weights),
        &work.a.norm,
        &mut work.logits,
        count,
        first,
    )
}

fn validate_capture<B: Backend>(
    capture: Option<&dyn HybridFeatureCapture<B>>,
    layers: usize,
) -> Result<(), HybridStateError> {
    if let Some(capture) = capture {
        for (index, &layer) in capture.selected_layers().iter().enumerate() {
            if layer >= layers || capture.selected_layers()[..index].contains(&layer) {
                return Err(HybridStateError::StateLayout);
            }
        }
    }
    Ok(())
}

fn capture_layer<B: Backend>(
    backend: &mut B,
    capture: &mut Option<&mut dyn HybridFeatureCapture<B>>,
    layer: usize,
    hidden: &B::Buffer,
) -> Result<(), BackendError> {
    if let Some(capture) = capture {
        if capture.selected_layers().contains(&layer) {
            capture.capture(backend, layer, hidden)?;
        }
    }
    Ok(())
}

/// Verifies a chunk, restoring and replaying a partially accepted prefix.
///
/// The callback receives all host logits in position-major order.
pub(crate) fn verify_rows<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    sequence: &mut HybridSequence<B>,
    work: &mut RowWorkspace<B>,
    tokens: &[u32],
    accept: impl FnOnce(&[f32]) -> usize,
) -> Result<usize, HybridStateError> {
    verify_rows_capture(backend, weights, sequence, work, tokens, accept, None)
}

pub(crate) fn verify_rows_capture<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    sequence: &mut HybridSequence<B>,
    work: &mut RowWorkspace<B>,
    tokens: &[u32],
    accept: impl FnOnce(&[f32]) -> usize,
    capture: Option<&mut dyn HybridFeatureCapture<B>>,
) -> Result<usize, HybridStateError> {
    if work.plan.logits != LogitRows::All {
        return Err(HybridStateError::StateLayout);
    }
    validate(weights, &RowPlan::Chunk { sequence }, work, tokens)?;
    let checkpoint = sequence.checkpoint(backend)?;
    forward_rows_capture(
        backend,
        weights,
        RowPlan::Chunk { sequence },
        work,
        tokens,
        capture,
    )?;
    let accepted = accept_verified(backend, sequence, work, tokens.len(), accept)?;
    restore_after_accept(backend, sequence, &checkpoint, accepted, tokens.len())?;
    replay_accepted(backend, weights, sequence, work, tokens, accepted)?;
    Ok(accepted)
}

fn allocate<B: Backend>(
    backend: &mut B,
    rows: usize,
    width: usize,
) -> Result<B::Buffer, BackendError> {
    let elements = rows.checked_mul(width).ok_or(BackendError::SizeOverflow {
        field: "hybrid row activation elements",
    })?;
    backend.allocate_classified(BufferLayout::f32(elements)?, MemoryClass::Activation)
}

#[allow(clippy::too_many_arguments)]
fn copy_rows<B: Backend>(
    backend: &mut B,
    source: &B::Buffer,
    destination: &mut B::Buffer,
    rows: usize,
    width: usize,
    source_row: usize,
    destination_row: usize,
) -> Result<(), BackendError> {
    backend.copy_f32_rows(
        source,
        destination,
        F32RowCopy::new(
            rows,
            width,
            source_row * width,
            width,
            destination_row * width,
            width,
        )?,
    )
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "readback_tests.rs"]
mod readback_tests;

fn embed<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    work: &mut RowWorkspace<B>,
    tokens: &[u32],
) -> Result<(), BackendError> {
    work.reset_inactive(backend, tokens.len())?;
    work.token_host.fill(0);
    work.token_host[..tokens.len()].copy_from_slice(tokens);
    backend.write_u32(&mut work.token, &work.token_host)?;
    backend.embed_gather_batch(
        &weights.token_embedding.buffer,
        &work.token,
        &mut work.a.hidden,
        weights.token_embedding.shape,
        work.plan.rows.get(),
    )?;
    Ok(())
}

fn validate_sequences<B: Backend>(
    config: &crate::model::HybridModelConfig,
    plan: &RowPlan<'_, '_, B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let mut dtype = None;
    for sequence in plan.sequences() {
        sequence.check_append(plan.sequence_rows(rows))?;
        if dtype.is_some_and(|expected| expected != sequence.attention().dtype) {
            return Err(HybridStateError::StateLayout);
        }
        dtype = Some(sequence.attention().dtype);
        if !sequence.matches_layout(
            config.slots(),
            config.attention_shape()?,
            config.recurrent_shape()?,
            sequence.attention().dtype,
        ) {
            return Err(HybridStateError::StateLayout);
        }
    }
    Ok(())
}

fn replay_accepted<B: Backend>(
    backend: &mut B,
    weights: &ModelWeights<B>,
    sequence: &mut HybridSequence<B>,
    work: &mut RowWorkspace<B>,
    tokens: &[u32],
    accepted: usize,
) -> Result<(), HybridStateError> {
    if accepted > tokens.len() {
        return Err(HybridStateError::AcceptedPrefix {
            accepted,
            evaluated: tokens.len(),
        });
    }
    if accepted > 0 && accepted < tokens.len() {
        forward_rows(
            backend,
            weights,
            RowPlan::Chunk { sequence },
            work,
            &tokens[..accepted],
        )?;
    }
    Ok(())
}

fn restore_after_accept<B: Backend>(
    backend: &mut B,
    sequence: &mut HybridSequence<B>,
    checkpoint: &HybridCheckpoint<B>,
    accepted: usize,
    evaluated: usize,
) -> Result<(), HybridStateError> {
    if accepted > evaluated {
        sequence.restore(backend, checkpoint)?;
        return Err(HybridStateError::AcceptedPrefix {
            accepted,
            evaluated,
        });
    }
    if accepted != evaluated {
        sequence.restore(backend, checkpoint)?;
    }
    Ok(())
}

fn check_tokens(tokens: &[u32], vocabulary: usize) -> Result<(), HybridStateError> {
    if let Some(&token) = tokens.iter().find(|&&t| t as usize >= vocabulary) {
        return Err(BackendError::RowOutOfBounds {
            row: token as usize,
            rows: vocabulary,
        }
        .into());
    }
    Ok(())
}

fn accept_verified<B: Backend>(
    backend: &mut B,
    sequence: &mut HybridSequence<B>,
    work: &RowWorkspace<B>,
    rows: usize,
    accept: impl FnOnce(&[f32]) -> usize,
) -> Result<usize, HybridStateError> {
    let result = read_verified(backend, sequence.staging(), work);
    let (logits, _reservation) = match result {
        Ok(values) => values,
        Err(error) => {
            sequence.poison();
            return Err(error.into());
        }
    };
    Ok(accept(&logits[..rows * work.plan.vocabulary]))
}

fn read_verified<B: Backend>(
    backend: &mut B,
    staging: &crate::HostStaging,
    work: &RowWorkspace<B>,
) -> Result<(Vec<f32>, crate::MemoryReservation), BackendError> {
    let elements = work.plan.logit_rows() * work.plan.vocabulary;
    let reservation = staging.reserve(BufferLayout::f32(elements)?.bytes() as u64)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|error| BackendError::operation("read verified logits", error))?;
    values.resize(elements, 0.0);
    backend.synchronize()?;
    backend.read_f32(&work.logits, &mut values)?;
    Ok((values, reservation))
}

fn normalize<B: Backend>(
    backend: &mut B,
    input: &B::Buffer,
    weight: &B::Buffer,
    output: &mut B::Buffer,
    plan: RowWorkspacePlan,
    epsilon: f32,
    prefill: bool,
) -> Result<(), BackendError> {
    if prefill {
        backend.prefill_rms_norm(
            input,
            weight,
            output,
            VectorShape::new(plan.rows.get(), plan.hidden)?,
            epsilon,
        )
    } else {
        backend.rms_norm_rows_q8(
            Rows::new(input, plan.rows.get(), plan.hidden)?,
            weight,
            RowsMut::new(output, plan.rows.get(), plan.hidden)?,
            epsilon,
        )
    }
}

fn validate_prefill<B: Backend>(
    plan: &RowPlan<'_, '_, B>,
    work: &RowWorkspace<B>,
) -> Result<(), HybridStateError> {
    if matches!(plan, RowPlan::Prefill { .. }) && work.prefill_workspace().is_none() {
        return Err(HybridStateError::StateLayout);
    }
    Ok(())
}

fn prepare_rows<B: Backend>(
    backend: &mut B,
    plan: &mut RowPlan<'_, '_, B>,
    work: &mut RowWorkspace<B>,
    sequence_rows: usize,
) -> Result<Vec<KvAppendRange>, HybridStateError> {
    work.projections.prefill = matches!(plan, RowPlan::Prefill { .. });
    if work.projections.prefill {
        work.select_prefill(backend)?;
    }
    let mut ranges = Vec::new();
    for sequence in plan.sequences_mut() {
        ranges.push(sequence.prepare_append(backend, sequence_rows)?);
    }
    Ok(ranges)
}
